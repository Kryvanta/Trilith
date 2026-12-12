/* Trilith: user-mode NAT network backend for Android (virtio-net <-> POSIX sockets).
 * Subnet 10.0.2.0/24: gateway 10.0.2.2, DNS 10.0.2.3, guest 10.0.2.15.
 * SPDX-License-Identifier: AGPL-3.0-or-later */
#include "net_slirp.h"
#include "dns_proxy.h"

#include <android/multinetwork.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define QUEUE_CAP 512
#define MAX_FRAME 2048
#define MAX_UDP 128
#define MAX_TCP 128
#define TCP_MSS 1440
#define TCP_TX_CAP 65536
#define TCP_RX_CAP 65536

static const uint8_t GW_MAC[6] = {0x52, 0x55, 0x0a, 0x00, 0x02, 0x02};
static const uint32_t IP_GW = 0x0a000202u;    /* 10.0.2.2 */
static const uint32_t IP_DNS = 0x0a000203u;   /* 10.0.2.3 */
static const uint32_t IP_SHARE = 0x0a000204u; /* 10.0.2.4 */
static const uint32_t IP_GUEST = 0x0a00020fu; /* 10.0.2.15 */
static const uint32_t IP_MASK = 0xffffff00u;
static char share_socket[256];

uint64_t hv_net_tx_frames, hv_net_rx_frames;
static atomic_ullong dns_answered;

typedef struct {
    uint32_t len;
    uint8_t *data;
} Frame;

typedef struct {
    Frame f[QUEUE_CAP];
    uint32_t head, tail;
    pthread_mutex_t mu;
} Queue;

typedef struct {
    int used;
    int fd;
    uint32_t guest_ip, dst_ip;
    uint16_t guest_port, dst_port;
    int is_dns;
    uint16_t dns_id;
    uint8_t guest_mac[6];
    int64_t last_ms;
} UdpSlot;

enum { TCP_NONE = 0, TCP_SYN_SENT, TCP_ESTABLISHED, TCP_FIN_WAIT };

typedef struct {
    int state;
    int fd;
    uint32_t guest_ip, dst_ip;
    uint16_t guest_port, dst_port;
    uint8_t guest_mac[6];
    uint32_t g_nxt;     /* next seq expected from guest */
    uint32_t h_iss;     /* initial host seq */
    uint32_t h_una;     /* oldest unacked host seq */
    uint32_t h_nxt;     /* next host seq to allocate */
    uint32_t g_wnd;     /* guest advertised window */
    uint8_t g_wscale;   /* negotiated scale for windows after the SYN */
    uint8_t g_has_wscale;
    uint8_t tx_buf[TCP_TX_CAP];
    uint32_t tx_len;
    uint8_t rx_buf[TCP_RX_CAP]; /* circular buffer indexed by (seq % TCP_RX_CAP) */
    uint32_t rx_len;            /* bytes in rx_buf from h_una */
    int64_t last_rx_tx_ms;      /* last time host data segment was sent */
    int64_t last_ms;
    int host_eof;
    int fin_sent;
    int guest_fin_acked;
} TcpSlot;

static HvMachine *machine;
static HvVirtioNet *net;
static Queue to_guest, to_host;
static int wake_pipe[2] = {-1, -1};
static pthread_t net_tid;
static int thread_started, queues_init;
static atomic_int stopping;
static uint8_t guest_mac_known[6] = {0x52, 0x54, 0x00, 0x12, 0x34, 0x56};
static UdpSlot udp_slots[MAX_UDP];
static TcpSlot tcp_slots[MAX_TCP];
static int dhcp_logged;

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] << 8 | p[1]); }
static uint32_t rd32(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static void wr16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v >> 8); p[1] = (uint8_t)v; }
static void wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v;
}

static uint16_t csum_add(uint32_t sum, const uint8_t *p, size_t n) {
    uint64_t acc = sum;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, sizeof w);
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        w = __builtin_bswap64(w);
#endif
        acc += (w >> 48) + ((w >> 32) & 0xffffu) + ((w >> 16) & 0xffffu) + (w & 0xffffu);
    }
    for (; i + 1 < n; i += 2) acc += (uint32_t)(p[i] << 8 | p[i + 1]);
    if (n & 1) acc += (uint32_t)(p[n - 1] << 8);
    while (acc >> 16) acc = (acc & 0xffffu) + (acc >> 16);
    return (uint16_t)~acc;
}

static uint16_t l4_csum(uint32_t src, uint32_t dst, uint8_t proto, const uint8_t *l4, size_t len) {
    uint32_t sum = (src >> 16) + (src & 0xffffu) + (dst >> 16) + (dst & 0xffffu) + proto + (uint32_t)len;
    return csum_add(sum, l4, len);
}

static int queue_push(Queue *q, const uint8_t *data, uint32_t len) {
    if (!len || len > MAX_FRAME) return 0;
    pthread_mutex_lock(&q->mu);
    int ok = q->tail - q->head < QUEUE_CAP;
    if (ok) {
        Frame *f = &q->f[q->tail % QUEUE_CAP];
        f->data = malloc(len);
        if (f->data) {
            memcpy(f->data, data, len);
            f->len = len;
            q->tail++;
        } else ok = 0;
    }
    pthread_mutex_unlock(&q->mu);
    return ok;
}

static void send_to_guest(const uint8_t *frame, uint32_t len) {
    if (queue_push(&to_guest, frame, len) && machine) hv_machine_wake(machine);
}

static void build_eth_ip(uint8_t *buf, const uint8_t *dst_mac, uint32_t src_ip, uint32_t dst_ip, uint8_t proto, uint16_t payload_len) {
    memcpy(buf, dst_mac, 6);
    memcpy(buf + 6, GW_MAC, 6);
    wr16(buf + 12, 0x0800);
    uint8_t *ip = buf + 14;
    memset(ip, 0, 20);
    ip[0] = 0x45;
    wr16(ip + 2, (uint16_t)(20 + payload_len));
    wr16(ip + 4, 1);
    ip[6] = 0x40;
    ip[8] = 64;
    ip[9] = proto;
    wr32(ip + 12, src_ip);
    wr32(ip + 16, dst_ip);
    wr16(ip + 10, csum_add(0, ip, 20));
}

static void send_udp_guest(const uint8_t *dst_mac, uint32_t src_ip, uint16_t src_port, uint32_t dst_ip, uint16_t dst_port,
                           const uint8_t *payload, size_t plen) {
    if (14 + 20 + 8 + plen > MAX_FRAME) return;
    uint8_t pkt[MAX_FRAME];
    build_eth_ip(pkt, dst_mac, src_ip, dst_ip, 17, (uint16_t)(8 + plen));
    uint8_t *udp = pkt + 34;
    wr16(udp, src_port);
    wr16(udp + 2, dst_port);
    wr16(udp + 4, (uint16_t)(8 + plen));
    wr16(udp + 6, 0);
    if (plen) memcpy(udp + 8, payload, plen);
    wr16(udp + 6, l4_csum(src_ip, dst_ip, 17, udp, 8 + plen));
    send_to_guest(pkt, (uint32_t)(14 + 20 + 8 + plen));
}

/* ARP / ICMP / DHCP */
static void handle_arp(const uint8_t *f, uint32_t len) {
    if (len < 42) return;
    const uint8_t *arp = f + 14;
    if (rd16(arp) != 1 || rd16(arp + 2) != 0x0800 || arp[4] != 6 || arp[5] != 4) return;
    if (rd16(arp + 6) != 1) return; /* only ARP request */
    uint32_t tpa = rd32(arp + 24);
    if (tpa != IP_GW && tpa != IP_DNS && !(share_socket[0] && tpa == IP_SHARE)) return;
    uint8_t rep[42];
    memcpy(rep, f + 6, 6);
    memcpy(rep + 6, GW_MAC, 6);
    wr16(rep + 12, 0x0806);
    uint8_t *r = rep + 14;
    wr16(r, 1); wr16(r + 2, 0x0800); r[4] = 6; r[5] = 4; wr16(r + 6, 2);
    memcpy(r + 8, GW_MAC, 6);
    wr32(r + 14, tpa);
    memcpy(r + 18, arp + 8, 6);
    memcpy(r + 24, arp + 14, 4);
    send_to_guest(rep, 42);
}

static void handle_icmp(const uint8_t *src_mac, uint32_t src_ip, uint32_t dst_ip, const uint8_t *icmp, uint32_t ilen) {
    if (ilen < 8 || icmp[0] != 8 || icmp[1] != 0) return; /* echo request */
    if (dst_ip != IP_GW && dst_ip != IP_DNS && !(share_socket[0] && dst_ip == IP_SHARE)) return;
    if (14 + 20 + ilen > MAX_FRAME) return;
    uint8_t pkt[MAX_FRAME];
    build_eth_ip(pkt, src_mac, dst_ip, src_ip, 1, (uint16_t)ilen);
    uint8_t *r = pkt + 34;
    memcpy(r, icmp, ilen);
    r[0] = 0; r[2] = 0; r[3] = 0;
    wr16(r + 2, csum_add(0, r, ilen));
    send_to_guest(pkt, 14 + 20 + ilen);
}

static void handle_dhcp(const uint8_t *src_mac, const uint8_t *d, uint32_t dlen) {
    if (dlen < 240 || d[0] != 1) return;
    if (rd32(d + 236) != 0x63825363u) return; /* DHCP magic cookie */
    uint8_t msg_type = 0;
    for (uint32_t i = 240; i < dlen;) {
        uint8_t opt = d[i++];
        if (opt == 255) break;
        if (opt == 0) continue;
        if (i >= dlen) break;
        uint8_t olen = d[i++];
        if (i + olen > dlen) break;
        if (opt == 53 && olen >= 1) msg_type = d[i];
        i += olen;
    }
    if (msg_type != 1 && msg_type != 3) return;
    uint8_t reply[300];
    memset(reply, 0, sizeof reply);
    reply[0] = 2; reply[1] = 1; reply[2] = 6;
    memcpy(reply + 4, d + 4, 4); /* xid */
    wr32(reply + 16, IP_GUEST);   /* yiaddr */
    wr32(reply + 20, IP_GW);      /* siaddr */
    memcpy(reply + 28, d + 28, 16);
    wr32(reply + 236, 0x63825363u);
    uint32_t o = 240;
    reply[o++] = 53; reply[o++] = 1; reply[o++] = (msg_type == 1) ? 2 : 5; /* Offer or Ack */
    reply[o++] = 54; reply[o++] = 4; wr32(reply + o, IP_GW); o += 4;
    reply[o++] = 51; reply[o++] = 4; wr32(reply + o, 86400u); o += 4;
    reply[o++] = 1;  reply[o++] = 4; wr32(reply + o, IP_MASK); o += 4;
    reply[o++] = 3;  reply[o++] = 4; wr32(reply + o, IP_GW); o += 4;
    reply[o++] = 6;  reply[o++] = 4; wr32(reply + o, IP_DNS); o += 4;
    reply[o++] = 255;
    if (msg_type == 3 && !dhcp_logged) {
        dhcp_logged = 1;
        fprintf(stderr, "trilith: net: DHCP ACK 10.0.2.15 (gw 10.0.2.2, dns 10.0.2.3)\n");
    }
    send_udp_guest(src_mac, IP_GW, 67, IP_GUEST, 68, reply, o);
}

/* UDP NAT */
static void udp_close(UdpSlot *u) {
    if (u->used && u->fd >= 0) {
        if (u->is_dns) android_res_cancel(u->fd);
        else close(u->fd);
    }
    memset(u, 0, sizeof *u);
    u->fd = -1;
}

static void handle_udp(const uint8_t *src_mac, uint32_t src_ip, uint32_t dst_ip, const uint8_t *udp, uint32_t ulen) {
    if (ulen < 8) return;
    uint16_t sport = rd16(udp), dport = rd16(udp + 2);
    uint16_t tot = rd16(udp + 4);
    if (tot < 8 || tot > ulen) return;
    const uint8_t *payload = udp + 8;
    uint32_t plen = tot - 8;
    if (sport == 68 && dport == 67) {
        handle_dhcp(src_mac, payload, plen);
        return;
    }
    if (dst_ip == 0xffffffffu || (dst_ip & 0xf0000000u) == 0xe0000000u || dst_ip == 0x0a0002ffu || (dst_ip & 0xff000000u) == 0x7f000000u) return;
    int is_dns = dst_ip == IP_DNS && dport == 53;
    if (is_dns && (plen < 12 || (payload[2] & 0x80))) return;
    uint16_t dns_id = is_dns ? rd16(payload) : 0;
    UdpSlot *slot = NULL, *free_slot = NULL, *oldest = &udp_slots[0];
    for (int i = 0; i < MAX_UDP; i++) {
        UdpSlot *u = &udp_slots[i];
        if (!u->used) {
            if (!free_slot) free_slot = u;
            continue;
        }
        if (u->guest_ip == src_ip && u->guest_port == sport && u->dst_ip == dst_ip && u->dst_port == dport && (!is_dns || u->dns_id == dns_id)) {
            slot = u;
            break;
        }
        if (u->last_ms < oldest->last_ms) oldest = u;
    }
    if (is_dns && slot) return; /* this guest transaction is still pending */
    if (!slot) {
        slot = free_slot ? free_slot : oldest;
        int fd = is_dns ? android_res_nsend(NETWORK_UNSPECIFIED, payload, plen, 0)
                        : socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0) return;
        if (slot->used) udp_close(slot);
        slot->used = 1;
        slot->fd = fd;
        slot->guest_ip = src_ip;
        slot->dst_ip = dst_ip;
        slot->guest_port = sport;
        slot->dst_port = dport;
        slot->is_dns = is_dns;
        slot->dns_id = dns_id;
        memcpy(slot->guest_mac, src_mac, 6);
    }
    slot->last_ms = now_ms();
    if (is_dns) return;
    struct sockaddr_in sa = {.sin_family = AF_INET, .sin_port = htons(dport), .sin_addr.s_addr = htonl(dst_ip)};
    (void)sendto(slot->fd, payload, plen, 0, (struct sockaddr *)&sa, sizeof sa);
}

/* TCP NAT */
static void send_tcp_seg(const TcpSlot *t, uint8_t flags, uint32_t seq, uint32_t ack, uint16_t wnd,
                         const uint8_t *payload, size_t plen, int with_mss) {
    uint32_t opt_len = with_mss ? (t->g_has_wscale ? 8u : 4u) : 0u;
    if (14 + 20 + 20 + opt_len + plen > MAX_FRAME) return;
    uint8_t pkt[MAX_FRAME];
    build_eth_ip(pkt, t->guest_mac, t->dst_ip, t->guest_ip, 6, (uint16_t)(20 + opt_len + plen));
    uint8_t *tcp = pkt + 34;
    memset(tcp, 0, 20 + opt_len);
    wr16(tcp, t->dst_port);
    wr16(tcp + 2, t->guest_port);
    wr32(tcp + 4, seq);
    wr32(tcp + 8, ack);
    tcp[12] = (uint8_t)(((20 + opt_len) / 4) << 4);
    tcp[13] = flags;
    wr16(tcp + 14, wnd);
    if (with_mss) {
        tcp[20] = 2; tcp[21] = 4; wr16(tcp + 22, TCP_MSS);
        if (t->g_has_wscale) {
            tcp[24] = 1; tcp[25] = 3; tcp[26] = 3; tcp[27] = 0; /* NOP, window scale 0 */
        }
    }
    if (plen) memcpy(tcp + 20 + opt_len, payload, plen);
    wr16(tcp + 16, l4_csum(t->dst_ip, t->guest_ip, 6, tcp, 20 + opt_len + plen));
    send_to_guest(pkt, (uint32_t)(14 + 20 + 20 + opt_len + plen));
}

static void tcp_close(TcpSlot *t) {
    if (t->state != TCP_NONE && t->fd >= 0) close(t->fd);
    memset(t, 0, sizeof *t);
    t->fd = -1;
}

static void tcp_flush_host(TcpSlot *t) {
    if (t->fd < 0 || t->state == TCP_SYN_SENT || !t->tx_len) return;
    while (t->tx_len > 0) {
        ssize_t n = send(t->fd, t->tx_buf, t->tx_len, MSG_NOSIGNAL);
        if (n > 0) {
            memmove(t->tx_buf, t->tx_buf + n, t->tx_len - (size_t)n);
            t->tx_len -= (uint32_t)n;
        } else {
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                send_tcp_seg(t, 0x14 /* RST|ACK */, t->h_nxt, t->g_nxt, 0, NULL, 0, 0);
                tcp_close(t);
                return;
            }
            break;
        }
    }
}

static void tcp_push_guest_data(TcpSlot *t, int64_t now) {
    if (t->state == TCP_SYN_SENT || t->state == TCP_NONE) return;
    uint32_t sent_bytes = t->h_nxt - t->h_una;
    while (sent_bytes < t->rx_len) {
        uint32_t avail_wnd = t->g_wnd > sent_bytes ? t->g_wnd - sent_bytes : 0;
        if (avail_wnd == 0) break;
        uint32_t chunk = t->rx_len - sent_bytes;
        if (chunk > TCP_MSS) chunk = TCP_MSS;
        if (chunk > avail_wnd) chunk = avail_wnd;
        uint8_t seg[TCP_MSS];
        uint32_t pos = (t->h_una + sent_bytes) % TCP_RX_CAP;
        uint32_t first = TCP_RX_CAP - pos;
        if (first >= chunk) memcpy(seg, t->rx_buf + pos, chunk);
        else {
            memcpy(seg, t->rx_buf + pos, first);
            memcpy(seg + first, t->rx_buf, chunk - first);
        }
        uint16_t rwnd = (uint16_t)(TCP_TX_CAP - t->tx_len > 65535 ? 65535 : TCP_TX_CAP - t->tx_len);
        send_tcp_seg(t, 0x18 /* PSH|ACK */, t->h_nxt, t->g_nxt, rwnd, seg, chunk, 0);
        t->h_nxt += chunk;
        sent_bytes += chunk;
        t->last_rx_tx_ms = now;
    }
    if (t->host_eof && !t->fin_sent && t->rx_len == 0 && t->h_nxt == t->h_una) {
        uint16_t rwnd = (uint16_t)(TCP_TX_CAP - t->tx_len > 65535 ? 65535 : TCP_TX_CAP - t->tx_len);
        send_tcp_seg(t, 0x11 /* FIN|ACK */, t->h_nxt, t->g_nxt, rwnd, NULL, 0, 0);
        t->h_nxt++;
        t->fin_sent = 1;
        t->last_rx_tx_ms = now;
    }
}

static void handle_tcp(const uint8_t *src_mac, uint32_t src_ip, uint32_t dst_ip, const uint8_t *tcp, uint32_t tlen) {
    if (tlen < 20) return;
    uint16_t sport = rd16(tcp), dport = rd16(tcp + 2);
    uint32_t seq = rd32(tcp + 4), ack = rd32(tcp + 8);
    uint32_t doff = (uint32_t)((tcp[12] >> 4) * 4);
    if (doff < 20 || doff > tlen) return;
    uint8_t flags = tcp[13];
    uint16_t wnd = rd16(tcp + 14);
    const uint8_t *payload = tcp + doff;
    uint32_t plen = tlen - doff;

    TcpSlot *slot = NULL, *free_slot = NULL;
    for (int i = 0; i < MAX_TCP; i++) {
        TcpSlot *t = &tcp_slots[i];
        if (t->state == TCP_NONE) {
            if (!free_slot) free_slot = t;
            continue;
        }
        if (t->guest_ip == src_ip && t->guest_port == sport && t->dst_ip == dst_ip && t->dst_port == dport) {
            slot = t;
            break;
        }
    }
    int64_t now = now_ms();
    if ((flags & 0x04 /* RST */) || (dst_ip & 0xff000000u) == 0x7f000000u) {
        if (slot) tcp_close(slot);
        if ((dst_ip & 0xff000000u) == 0x7f000000u && (flags & 0x02) && !(flags & 0x10)) {
            TcpSlot tmp = {.guest_ip = src_ip, .dst_ip = dst_ip, .guest_port = sport, .dst_port = dport};
            memcpy(tmp.guest_mac, src_mac, 6);
            send_tcp_seg(&tmp, 0x14 /* RST|ACK */, 0, seq + 1, 0, NULL, 0, 0);
        }
        return;
    }
    if ((flags & 0x02 /* SYN */) && !(flags & 0x10 /* ACK */)) {
        if (slot) tcp_close(slot);
        if (!free_slot) return;
        int fd = -1, cr = -1;
        if (dst_ip == IP_SHARE && dport == 80 && share_socket[0] && strlen(share_socket) < sizeof(((struct sockaddr_un *)0)->sun_path)) {
            fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
            if (fd < 0) return;
            struct sockaddr_un su = {.sun_family = AF_UNIX};
            strcpy(su.sun_path, share_socket);
            cr = connect(fd, (struct sockaddr *)&su, sizeof su);
        } else {
            fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
            if (fd < 0) return;
            struct sockaddr_in sa = {.sin_family = AF_INET, .sin_port = htons(dport), .sin_addr.s_addr = htonl(dst_ip)};
            cr = connect(fd, (struct sockaddr *)&sa, sizeof sa);
        }
        if (cr < 0 && errno != EINPROGRESS) {
            close(fd);
            TcpSlot tmp = {.guest_ip = src_ip, .dst_ip = dst_ip, .guest_port = sport, .dst_port = dport};
            memcpy(tmp.guest_mac, src_mac, 6);
            send_tcp_seg(&tmp, 0x14 /* RST|ACK */, 0, seq + 1, 0, NULL, 0, 0);
            return;
        }
        slot = free_slot;
        memset(slot, 0, sizeof *slot);
        slot->fd = fd;
        slot->guest_ip = src_ip; slot->dst_ip = dst_ip;
        slot->guest_port = sport; slot->dst_port = dport;
        memcpy(slot->guest_mac, src_mac, 6);
        slot->g_nxt = seq + 1;
        slot->h_iss = (uint32_t)(now * 1000 + sport);
        slot->h_una = slot->h_iss;
        slot->h_nxt = slot->h_iss + 1;
        slot->g_wnd = wnd ? wnd : 65535;
        /* Window scaling is negotiated in the SYN, but applies only to later windows.
           macOS advertises a small unscaled window when opening Safari connections. */
        for (uint32_t i = 20; i < doff;) {
            uint8_t kind = tcp[i++];
            if (kind == 0) break;
            if (kind == 1) continue;
            if (i >= doff || tcp[i] < 2 || tcp[i] - 1u > doff - i) break;
            uint8_t opt_len = tcp[i++];
            if (kind == 3 && opt_len == 3) {
                slot->g_has_wscale = 1;
                slot->g_wscale = tcp[i] > 14 ? 14 : tcp[i];
            }
            i += opt_len - 2;
        }
        slot->last_ms = now;
        slot->last_rx_tx_ms = now;
        if (cr == 0) {
            slot->state = TCP_ESTABLISHED;
            send_tcp_seg(slot, 0x12 /* SYN|ACK */, slot->h_iss, slot->g_nxt, 65535, NULL, 0, 1);
        } else {
            slot->state = TCP_SYN_SENT;
        }
        return;
    }
    if (!slot) return;
    slot->last_ms = now;
    slot->g_wnd = (uint32_t)wnd << slot->g_wscale;
    if (flags & 0x10 /* ACK */) {
        int32_t diff = (int32_t)(ack - slot->h_una);
        int32_t max_ack = (int32_t)(slot->h_nxt - slot->h_una);
        if (diff > 0 && diff <= max_ack) {
            uint32_t adv = (uint32_t)diff;
            uint32_t syn_fin = (slot->h_una == slot->h_iss ? 1u : 0u);
            uint32_t data_acked = adv > syn_fin ? adv - syn_fin : 0;
            if (data_acked > slot->rx_len) data_acked = slot->rx_len;
            slot->rx_len -= data_acked;
            slot->h_una = ack;
        }
    }
    if (slot->state == TCP_SYN_SENT) return;
    if (plen > 0) {
        if (seq == slot->g_nxt) {
            uint32_t room = TCP_TX_CAP - slot->tx_len;
            uint32_t take = plen < room ? plen : room;
            if (take > 0) {
                memcpy(slot->tx_buf + slot->tx_len, payload, take);
                slot->tx_len += take;
                slot->g_nxt += take;
            }
            tcp_flush_host(slot);
            if (slot->state == TCP_NONE) return;
        }
        uint16_t rwnd = (uint16_t)(TCP_TX_CAP - slot->tx_len > 65535 ? 65535 : TCP_TX_CAP - slot->tx_len);
        send_tcp_seg(slot, 0x10, slot->h_nxt, slot->g_nxt, rwnd, NULL, 0, 0);
    }
    if ((flags & 0x01 /* FIN */) && seq + plen == slot->g_nxt) {
        slot->g_nxt++;
        uint16_t rwnd = (uint16_t)(TCP_TX_CAP - slot->tx_len > 65535 ? 65535 : TCP_TX_CAP - slot->tx_len);
        send_tcp_seg(slot, 0x10, slot->h_nxt, slot->g_nxt, rwnd, NULL, 0, 0);
        if (slot->fd >= 0) shutdown(slot->fd, SHUT_WR);
        slot->state = TCP_FIN_WAIT;
    }
    if (slot->fin_sent && slot->state == TCP_FIN_WAIT && slot->h_una == slot->h_nxt) {
        tcp_close(slot);
        return;
    }
    tcp_push_guest_data(slot, now);
}

static void process_tx_frame(const uint8_t *f, uint32_t len) {
    if (len < 14) return;
    memcpy(guest_mac_known, f + 6, 6);
    uint16_t et = rd16(f + 12);
    if (et == 0x0806) {
        handle_arp(f, len);
        return;
    }
    if (et != 0x0800 || len < 34) return;
    const uint8_t *ip = f + 14;
    if ((ip[0] >> 4) != 4) return;
    uint32_t ihl = (uint32_t)(ip[0] & 0x0f) * 4;
    uint32_t iptot = rd16(ip + 2);
    if (ihl < 20 || 14 + iptot > len || iptot < ihl) return;
    uint32_t src_ip = rd32(ip + 12), dst_ip = rd32(ip + 16);
    uint8_t proto = ip[9];
    const uint8_t *l4 = ip + ihl;
    uint32_t l4len = iptot - ihl;
    if (proto == 1) handle_icmp(f + 6, src_ip, dst_ip, l4, l4len);
    else if (proto == 17) handle_udp(f + 6, src_ip, dst_ip, l4, l4len);
    else if (proto == 6) handle_tcp(f + 6, src_ip, dst_ip, l4, l4len);
}

static void *net_worker(void *unused) {
    (void)unused;
    struct pollfd pfds[1 + MAX_UDP + MAX_TCP];
    int pmap_kind[1 + MAX_UDP + MAX_TCP];
    int pmap_idx[1 + MAX_UDP + MAX_TCP];
    while (!atomic_load(&stopping)) {
        for (;;) {
            pthread_mutex_lock(&to_host.mu);
            Frame f = {0, NULL};
            if (to_host.head != to_host.tail) f = to_host.f[to_host.head++ % QUEUE_CAP];
            pthread_mutex_unlock(&to_host.mu);
            if (!f.data) break;
            process_tx_frame(f.data, f.len);
            free(f.data);
        }
        int nfds = 0;
        pfds[nfds] = (struct pollfd){wake_pipe[0], POLLIN, 0};
        pmap_kind[nfds] = 0; pmap_idx[nfds] = 0; nfds++;
        int64_t now = now_ms();
        for (int i = 0; i < MAX_UDP; i++) {
            UdpSlot *u = &udp_slots[i];
            if (!u->used) continue;
            if (now - u->last_ms > (u->is_dns ? 10000 : 60000)) { udp_close(u); continue; }
            pfds[nfds] = (struct pollfd){u->fd, POLLIN, 0};
            pmap_kind[nfds] = 1; pmap_idx[nfds] = i; nfds++;
        }
        for (int i = 0; i < MAX_TCP; i++) {
            TcpSlot *t = &tcp_slots[i];
            if (t->state == TCP_NONE) continue;
            if (now - t->last_ms > 120000) { tcp_close(t); continue; }
            short ev = 0;
            if (t->state == TCP_SYN_SENT || t->tx_len > 0) ev |= POLLOUT;
            if (!t->host_eof && t->rx_len < TCP_RX_CAP - TCP_MSS) ev |= POLLIN;
            /* poll reports HUP even with no events requested. Wait for the
               guest to drain buffered data before polling this socket again. */
            if (!ev) continue;
            pfds[nfds] = (struct pollfd){t->fd, ev, 0};
            pmap_kind[nfds] = 2; pmap_idx[nfds] = i; nfds++;
        }
        (void)poll(pfds, (nfds_t)nfds, 25);
        now = now_ms();
        for (int p = 0; p < nfds; p++) {
            short rev = pfds[p].revents;
            if (pmap_kind[p] == 0 && (rev & POLLIN)) {
                char buf[64];
                while (read(wake_pipe[0], buf, sizeof buf) > 0) {}
            } else if (pmap_kind[p] == 1 && (rev & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
                UdpSlot *u = &udp_slots[pmap_idx[p]];
                uint8_t rbuf[MAX_FRAME];
                if (u->is_dns) {
                    if (rev & POLLIN) {
                        int rcode;
                        int n = android_res_nresult(u->fd, &rcode, rbuf, sizeof rbuf);
                        u->fd = -1; /* Android consumed the descriptor */
                        if (n >= 12 && n <= MAX_FRAME - 42) {
                            wr16(rbuf, u->dns_id);
                            atomic_fetch_add(&dns_answered, 1);
                            send_udp_guest(u->guest_mac, IP_DNS, 53, u->guest_ip, u->guest_port, rbuf, (size_t)n);
                        }
                    }
                    udp_close(u);
                } else {
                    for (;;) {
                        ssize_t n = recv(u->fd, rbuf, sizeof rbuf, 0);
                        if (n <= 0) break;
                        u->last_ms = now;
                        send_udp_guest(u->guest_mac, u->dst_ip, u->dst_port, u->guest_ip, u->guest_port, rbuf, (size_t)n);
                    }
                    if (rev & (POLLERR | POLLHUP | POLLNVAL)) udp_close(u);
                }
            } else if (pmap_kind[p] == 2) {
                TcpSlot *t = &tcp_slots[pmap_idx[p]];
                if (t->state == TCP_NONE) continue;
                if (t->state == TCP_SYN_SENT && (rev & (POLLOUT | POLLERR | POLLHUP))) {
                    int err = 0;
                    socklen_t elen = sizeof err;
                    if (getsockopt(t->fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0) {
                        t->state = TCP_ESTABLISHED;
                        t->last_ms = now;
                        send_tcp_seg(t, 0x12, t->h_iss, t->g_nxt, 65535, NULL, 0, 1);
                    } else {
                        send_tcp_seg(t, 0x14, 0, t->g_nxt, 0, NULL, 0, 0);
                        tcp_close(t);
                        continue;
                    }
                }
                if (t->state != TCP_NONE && (rev & POLLOUT) && t->tx_len > 0) tcp_flush_host(t);
                if (t->state != TCP_NONE && (rev & (POLLIN | POLLHUP))) {
                    while (!t->host_eof && t->rx_len < TCP_RX_CAP) {
                        uint32_t wpos = (t->h_una + t->rx_len) % TCP_RX_CAP;
                        uint32_t space = TCP_RX_CAP - t->rx_len;
                        uint32_t contig = TCP_RX_CAP - wpos;
                        if (contig > space) contig = space;
                        if (!contig) break;
                        ssize_t n = recv(t->fd, t->rx_buf + wpos, contig, 0);
                        if (n > 0) {
                            t->rx_len += (uint32_t)n;
                            t->last_ms = now;
                        } else if (n == 0) {
                            t->host_eof = 1;
                            break;
                        } else {
                            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                                send_tcp_seg(t, 0x14, t->h_nxt, t->g_nxt, 0, NULL, 0, 0);
                                tcp_close(t);
                            }
                            break;
                        }
                    }
                }
                if (t->state != TCP_NONE) tcp_push_guest_data(t, now);
            }
        }
        /* Retransmit first unacked segment if guest has not ACKed within 350ms */
        for (int i = 0; i < MAX_TCP; i++) {
            TcpSlot *t = &tcp_slots[i];
            if (t->state == TCP_SYN_SENT || t->state == TCP_NONE) continue;
            if (t->h_nxt != t->h_una && now - t->last_rx_tx_ms > 350) {
                if (t->rx_len > 0) {
                    uint32_t chunk = t->rx_len < TCP_MSS ? t->rx_len : TCP_MSS;
                    uint8_t seg[TCP_MSS];
                    uint32_t pos = t->h_una % TCP_RX_CAP;
                    uint32_t first = TCP_RX_CAP - pos;
                    if (first >= chunk) memcpy(seg, t->rx_buf + pos, chunk);
                    else { memcpy(seg, t->rx_buf + pos, first); memcpy(seg + first, t->rx_buf, chunk - first); }
                    uint16_t rwnd = (uint16_t)(TCP_TX_CAP - t->tx_len > 65535 ? 65535 : TCP_TX_CAP - t->tx_len);
                    send_tcp_seg(t, 0x18, t->h_una, t->g_nxt, rwnd, seg, chunk, 0);
                    t->last_rx_tx_ms = now;
                } else if (t->fin_sent) {
                    uint16_t rwnd = (uint16_t)(TCP_TX_CAP - t->tx_len > 65535 ? 65535 : TCP_TX_CAP - t->tx_len);
                    send_tcp_seg(t, 0x11, t->h_una, t->g_nxt, rwnd, NULL, 0, 0);
                    t->last_rx_tx_ms = now;
                }
            }
        }
    }
    return NULL;
}

static void transmit(void *opaque, const uint8_t *frame, uint32_t len) {
    (void)opaque;
    hv_net_tx_frames++;
    if (queue_push(&to_host, frame, len)) {
        char c = 0;
        (void)!write(wake_pipe[1], &c, 1);
    }
}

void hv_net_poll(void) {
    if (!net) return;
    for (;;) {
        pthread_mutex_lock(&to_guest.mu);
        Frame f = {0, NULL};
        if (to_guest.head != to_guest.tail) f = to_guest.f[to_guest.head % QUEUE_CAP];
        pthread_mutex_unlock(&to_guest.mu);
        if (!f.data) return;
        if (!hv_virtio_net_receive(net, f.data, f.len)) return;
        hv_net_rx_frames++;
        pthread_mutex_lock(&to_guest.mu);
        to_guest.head++;
        pthread_mutex_unlock(&to_guest.mu);
        free(f.data);
    }
}

void hv_net_set_share_socket(const char *path) {
    if (!path || !path[0]) {
        share_socket[0] = 0;
        return;
    }
    snprintf(share_socket, sizeof share_socket, "%s", path);
}

int hv_net_attach(HvMachine *m, HvVirtioNet *n) {
    if (machine) return -1;
    machine = m;
    net = n;
    dhcp_logged = 0;
    atomic_store(&stopping, 0);
    atomic_store(&dns_answered, 0);
    hv_net_tx_frames = hv_net_rx_frames = 0;
    for (int i = 0; i < MAX_UDP; i++) udp_slots[i].fd = -1, udp_slots[i].used = 0;
    for (int i = 0; i < MAX_TCP; i++) tcp_slots[i].fd = -1, tcp_slots[i].state = TCP_NONE;
    pthread_mutex_init(&to_guest.mu, NULL);
    pthread_mutex_init(&to_host.mu, NULL);
    queues_init = 1;
    if (pipe(wake_pipe) != 0) { hv_net_detach(); return -1; }
    fcntl(wake_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(wake_pipe[1], F_SETFL, O_NONBLOCK);
    n->transmit = transmit;
    if (pthread_create(&net_tid, NULL, net_worker, NULL) != 0) { hv_net_detach(); return -1; }
    thread_started = 1;
    return 0;
}

void hv_net_detach(void) {
    atomic_store(&stopping, 1);
    if (thread_started) {
        char c = 0;
        (void)!write(wake_pipe[1], &c, 1);
        pthread_join(net_tid, NULL);
        thread_started = 0;
    }
    if (net) net->transmit = NULL;
    for (int i = 0; i < MAX_UDP; i++) udp_close(&udp_slots[i]);
    for (int i = 0; i < MAX_TCP; i++) tcp_close(&tcp_slots[i]);
    if (queues_init) {
        Queue *qs[] = {&to_guest, &to_host};
        for (int i = 0; i < 2; i++) {
            while (qs[i]->head != qs[i]->tail) free(qs[i]->f[qs[i]->head++ % QUEUE_CAP].data);
            pthread_mutex_destroy(&qs[i]->mu);
            memset(qs[i], 0, sizeof *qs[i]);
        }
        queues_init = 0;
    }
    for (int i = 0; i < 2; i++) {
        if (wake_pipe[i] >= 0) close(wake_pipe[i]);
        wake_pipe[i] = -1;
    }
    net = NULL;
    machine = NULL;
}

int hv_dns_proxy_on(void) { return 1; }
void hv_dns_proxy_start(void) { atomic_store(&dns_answered, 0); }
void hv_dns_proxy_stop(void) {}
int hv_dns_proxy_take(const uint8_t *frame, uint32_t len, HvDnsSend send) {
    (void)frame, (void)len, (void)send;
    return 0;
}
void hv_dns_proxy_stats(uint64_t *answered, uint64_t *handed_back, uint64_t *timed_out) {
    if (answered) *answered = atomic_load(&dns_answered);
    if (handed_back) *handed_back = 0;
    if (timed_out) *timed_out = 0;
}

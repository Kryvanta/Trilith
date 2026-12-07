/* Trilith: the slice of libcurl's easy API the restore tools use (libtatsu's signing requests,
 * idevicerestore's downloads, the restore OS's URL requests), as the engine's host/curl_shim.m gives it on iOS
 * with NSURLSession. Here: HTTP/1.1 over a socket, HTTPS with Mbed TLS (vendored in the engine) checked
 * against Android's system CA store. Synchronous, like curl_easy_perform; bodies stream to the callback.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * Based on the engine's host/curl_shim.m.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#include <errno.h>
#include <netdb.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "curl/curl.h"
#include "mbedtls/ctr_drbg.h"
#include "mbedtls/entropy.h"
#include "mbedtls/error.h"
#include "mbedtls/net_sockets.h"
#include "mbedtls/ssl.h"
#include "mbedtls/x509_crt.h"
#include "psa/crypto.h"

#include "apple_roots.h"

typedef struct {
    char *url, *useragent;
    const void *postfields;
    long postsize;
    int post, follow, verify;
    curl_write_callback write_cb, header_cb;
    void *write_data, *header_data;
    curl_xferinfo_callback xferinfo;
    curl_progress_callback progress;
    void *xferinfo_data;
    int noprogress;
    struct curl_slist *headers;
    char *errorbuffer;
    long response_code;
} Easy;

/* ---- TLS: one configuration for the process, with Android's CA store ---- */
static pthread_once_t tls_once = PTHREAD_ONCE_INIT;
static mbedtls_ssl_config tls_conf;
static mbedtls_x509_crt tls_ca;
static mbedtls_entropy_context tls_entropy;
static mbedtls_ctr_drbg_context tls_drbg;
static pthread_mutex_t tls_rng_mu = PTHREAD_MUTEX_INITIALIZER;
static int tls_ready, tls_cas;

static int locked_rng(void *p, unsigned char *out, size_t n) {
    pthread_mutex_lock(&tls_rng_mu);
    int r = mbedtls_ctr_drbg_random(p, out, n);
    pthread_mutex_unlock(&tls_rng_mu);
    return r;
}

static void tls_init(void) {
    psa_crypto_init(); /* TLS 1.3 in Mbed TLS 3.6 works through PSA */
    mbedtls_ssl_config_init(&tls_conf);
    mbedtls_x509_crt_init(&tls_ca);
    mbedtls_entropy_init(&tls_entropy);
    mbedtls_ctr_drbg_init(&tls_drbg);
    if (mbedtls_ctr_drbg_seed(&tls_drbg, mbedtls_entropy_func, &tls_entropy, (const unsigned char *)"trilith-curl", 10)) return;
    /* Android 14+ updates its CAs through the Conscrypt APEX; older releases keep them in /system. */
    const char *dirs[] = {getenv("TRILITH_CA_DIR"), "/apex/com.android.conscrypt/cacerts", "/system/etc/security/cacerts"};
    for (int i = 0; i < 3 && !tls_ca.version; i++)
        if (dirs[i]) mbedtls_x509_crt_parse_path(&tls_ca, dirs[i]);
    for (size_t i = 0; i < sizeof apple_roots / sizeof apple_roots[0]; i++)
        mbedtls_x509_crt_parse(&tls_ca, (const unsigned char *)apple_roots[i], strlen(apple_roots[i]) + 1);
    for (mbedtls_x509_crt *c = &tls_ca; c && c->version; c = c->next) tls_cas++;
    if (mbedtls_ssl_config_defaults(&tls_conf, MBEDTLS_SSL_IS_CLIENT, MBEDTLS_SSL_TRANSPORT_STREAM, MBEDTLS_SSL_PRESET_DEFAULT))
        return;
    mbedtls_ssl_conf_ca_chain(&tls_conf, &tls_ca, NULL);
    mbedtls_ssl_conf_rng(&tls_conf, locked_rng, &tls_drbg);
    mbedtls_ssl_conf_authmode(&tls_conf, MBEDTLS_SSL_VERIFY_REQUIRED);
    tls_ready = tls_cas > 0;
}

/* ---- A connection: plain or TLS ---- */
typedef struct {
    int fd, tls;
    mbedtls_ssl_context ssl;
    uint8_t buf[16384];
    size_t have, at; /* buffered bytes not yet handed out */
} Conn;

static int net_send(void *ctx, const unsigned char *b, size_t n) {
    ssize_t r = send(*(int *)ctx, b, n, MSG_NOSIGNAL);
    if (r < 0) return errno == EAGAIN || errno == EINTR ? MBEDTLS_ERR_SSL_WANT_WRITE : MBEDTLS_ERR_NET_SEND_FAILED;
    return (int)r;
}
static int net_recv(void *ctx, unsigned char *b, size_t n) {
    ssize_t r = recv(*(int *)ctx, b, n, 0);
    if (r < 0) return errno == EAGAIN || errno == EINTR ? MBEDTLS_ERR_SSL_WANT_READ : MBEDTLS_ERR_NET_RECV_FAILED;
    return (int)r;
}

static void fail(Easy *e, const char *fmt, ...) {
    if (!e->errorbuffer) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->errorbuffer, CURL_ERROR_SIZE, fmt, ap);
    va_end(ap);
}

static int conn_open(Conn *c, Easy *e, const char *host, const char *port, int tls) {
    memset(c, 0, sizeof *c);
    c->fd = -1;
    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM}, *res = NULL;
    int g = getaddrinfo(host, port, &hints, &res);
    if (g) return fail(e, "%s: %s", host, gai_strerror(g)), -1;
    for (struct addrinfo *a = res; a && c->fd < 0; a = a->ai_next) {
        int fd = socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, a->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv = {300, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        if (connect(fd, a->ai_addr, a->ai_addrlen) == 0) c->fd = fd;
        else close(fd);
    }
    freeaddrinfo(res);
    if (c->fd < 0) return fail(e, "cannot connect to %s:%s: %s", host, port, strerror(errno)), -1;
    if (!tls) return 0;
    pthread_once(&tls_once, tls_init);
    if (!tls_ready) return fail(e, "no TLS: %d CA certificates found", tls_cas), -1;
    c->tls = 1;
    mbedtls_ssl_init(&c->ssl);
    if (mbedtls_ssl_setup(&c->ssl, &tls_conf) || mbedtls_ssl_set_hostname(&c->ssl, host)) return fail(e, "TLS setup"), -1;
    if (!e->verify) mbedtls_ssl_set_hs_authmode(&c->ssl, MBEDTLS_SSL_VERIFY_NONE);
    mbedtls_ssl_set_bio(&c->ssl, &c->fd, net_send, net_recv, NULL);
    int r;
    while ((r = mbedtls_ssl_handshake(&c->ssl)) != 0) {
        if (r == MBEDTLS_ERR_SSL_WANT_READ || r == MBEDTLS_ERR_SSL_WANT_WRITE) continue;
        char why[128];
        mbedtls_strerror(r, why, sizeof why);
        uint32_t flags = mbedtls_ssl_get_verify_result(&c->ssl);
        return fail(e, "TLS with %s: %s (verify flags %x)", host, why, flags), -1;
    }
    c->tls = 2;
    return 0;
}

static void conn_close(Conn *c) {
    if (c->tls >= 2) mbedtls_ssl_close_notify(&c->ssl);
    if (c->tls >= 1) mbedtls_ssl_free(&c->ssl);
    if (c->fd >= 0) close(c->fd);
    c->fd = -1, c->tls = 0;
}

static int conn_write(Conn *c, const void *p, size_t n) {
    const uint8_t *b = p;
    while (n) {
        int r = c->tls ? mbedtls_ssl_write(&c->ssl, b, n) : (int)send(c->fd, b, n, MSG_NOSIGNAL);
        if (c->tls && (r == MBEDTLS_ERR_SSL_WANT_READ || r == MBEDTLS_ERR_SSL_WANT_WRITE)) continue;
        if (r <= 0) {
            if (!c->tls && r < 0 && errno == EINTR) continue;
            return -1;
        }
        b += r, n -= (size_t)r;
    }
    return 0;
}

/* Up to n bytes: buffered ones first. 0 at the end of the stream, -1 on an error. */
static long conn_read(Conn *c, void *p, size_t n) {
    if (c->at < c->have) {
        size_t k = c->have - c->at < n ? c->have - c->at : n;
        memcpy(p, c->buf + c->at, k);
        c->at += k;
        return (long)k;
    }
    for (;;) {
        int r = c->tls ? mbedtls_ssl_read(&c->ssl, p, n) : (int)recv(c->fd, p, n, 0);
        if (c->tls) {
            if (r == MBEDTLS_ERR_SSL_WANT_READ || r == MBEDTLS_ERR_SSL_WANT_WRITE) continue;
#ifdef MBEDTLS_ERR_SSL_RECEIVED_NEW_SESSION_TICKET
            if (r == MBEDTLS_ERR_SSL_RECEIVED_NEW_SESSION_TICKET) continue;
#endif
            if (r == MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY) return 0;
        } else if (r < 0 && errno == EINTR) {
            continue;
        }
        return r < 0 ? -1 : r;
    }
}

/* One line (CRLF stripped) into out; -1 if the stream ends first. */
static int conn_line(Conn *c, char *out, size_t cap) {
    size_t k = 0;
    for (;;) {
        if (c->at >= c->have) {
            long r = conn_read(c, c->buf, sizeof c->buf);
            if (r <= 0) return -1;
            c->have = (size_t)r, c->at = 0;
        }
        char ch = (char)c->buf[c->at++];
        if (ch == '\n') {
            if (k && out[k - 1] == '\r') k--;
            out[k] = 0;
            return (int)k;
        }
        if (k + 1 < cap) out[k++] = ch;
    }
}

/* ---- URLs ---- */
typedef struct {
    int tls;
    char host[256], port[8], path[4096];
} Url;

static int parse_url(const char *s, Url *u) {
    memset(u, 0, sizeof *u);
    if (!strncasecmp(s, "https://", 8)) u->tls = 1, s += 8;
    else if (!strncasecmp(s, "http://", 7)) s += 7;
    else return -1;
    const char *slash = strchr(s, '/'), *end = slash ? slash : s + strlen(s);
    const char *colon = memchr(s, ':', (size_t)(end - s));
    const char *hend = colon ? colon : end;
    if (hend == s || (size_t)(hend - s) >= sizeof u->host) return -1;
    memcpy(u->host, s, (size_t)(hend - s));
    snprintf(u->port, sizeof u->port, "%s", u->tls ? "443" : "80");
    if (colon) {
        size_t n = (size_t)(end - colon - 1);
        if (!n || n >= sizeof u->port) return -1;
        memcpy(u->port, colon + 1, n);
        u->port[n] = 0;
    }
    snprintf(u->path, sizeof u->path, "%s", slash ? slash : "/");
    return 0;
}

/* A Location header against the URL it came from. */
static char *resolve(const Url *base, const char *loc) {
    char *out = malloc(8192);
    if (!out) return NULL;
    if (strstr(loc, "://")) snprintf(out, 8192, "%s", loc);
    else if (loc[0] == '/' && loc[1] == '/') snprintf(out, 8192, "%s:%s", base->tls ? "https" : "http", loc);
    else if (loc[0] == '/') snprintf(out, 8192, "%s://%s:%s%s", base->tls ? "https" : "http", base->host, base->port, loc);
    else {
        char dir[4096];
        snprintf(dir, sizeof dir, "%s", base->path);
        char *q = strchr(dir, '?');
        if (q) *q = 0;
        char *last = strrchr(dir, '/');
        if (last) last[1] = 0;
        snprintf(out, 8192, "%s://%s:%s%s%s", base->tls ? "https" : "http", base->host, base->port, dir, loc);
    }
    return out;
}

/* ---- The easy API ---- */
CURLcode curl_global_init(long flags) {
    (void)flags;
    return CURLE_OK;
}
void curl_global_cleanup(void) {}

CURL *curl_easy_init(void) {
    Easy *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->noprogress = 1;
    e->verify = 1;
    return (CURL *)e;
}

void curl_easy_cleanup(CURL *c) {
    Easy *e = (Easy *)c;
    if (!e) return;
    free(e->url);
    free(e->useragent);
    free(e);
}

CURLcode curl_easy_setopt(CURL *c, CURLoption opt, ...) {
    Easy *e = (Easy *)c;
    va_list ap;
    va_start(ap, opt);
    switch (opt) {
    case CURLOPT_URL: {
        const char *v = va_arg(ap, const char *);
        free(e->url);
        e->url = v ? strdup(v) : NULL;
        break;
    }
    case CURLOPT_USERAGENT: {
        const char *v = va_arg(ap, const char *);
        free(e->useragent);
        e->useragent = v ? strdup(v) : NULL;
        break;
    }
    case CURLOPT_POSTFIELDS: e->postfields = va_arg(ap, const void *); e->post = 1; break;
    case CURLOPT_POSTFIELDSIZE: e->postsize = va_arg(ap, long); break;
    case CURLOPT_HTTPGET: e->post = 0; (void)va_arg(ap, long); break;
    case CURLOPT_FOLLOWLOCATION: e->follow = (int)va_arg(ap, long); break;
    case CURLOPT_WRITEFUNCTION: e->write_cb = va_arg(ap, curl_write_callback); break;
    case CURLOPT_WRITEDATA: e->write_data = va_arg(ap, void *); break;
    case CURLOPT_HEADERFUNCTION: e->header_cb = va_arg(ap, curl_write_callback); break;
    case CURLOPT_HEADERDATA: e->header_data = va_arg(ap, void *); break;
    case CURLOPT_HTTPHEADER: e->headers = va_arg(ap, struct curl_slist *); break;
    case CURLOPT_ERRORBUFFER: e->errorbuffer = va_arg(ap, char *); break;
    case CURLOPT_XFERINFOFUNCTION: e->xferinfo = va_arg(ap, curl_xferinfo_callback); break;
    case CURLOPT_PROGRESSFUNCTION: e->progress = va_arg(ap, curl_progress_callback); break;
    case CURLOPT_XFERINFODATA: e->xferinfo_data = va_arg(ap, void *); break;
    case CURLOPT_NOPROGRESS: e->noprogress = (int)va_arg(ap, long); break;
    case CURLOPT_SSL_VERIFYPEER: e->verify = va_arg(ap, long) != 0; break;
    default: (void)va_arg(ap, void *); break; /* VERBOSE and the like: nothing to do */
    }
    va_end(ap);
    return CURLE_OK;
}

CURLcode curl_easy_getinfo(CURL *c, CURLINFO info, ...) {
    Easy *e = (Easy *)c;
    va_list ap;
    va_start(ap, info);
    if (info == CURLINFO_RESPONSE_CODE) *va_arg(ap, long *) = e->response_code;
    va_end(ap);
    return CURLE_OK;
}

static int deliver(Easy *e, const char *p, size_t n) {
    if (!n) return 0;
    size_t w = e->write_cb ? e->write_cb((char *)p, 1, n, e->write_data)
                           : fwrite(p, 1, n, e->write_data ? (FILE *)e->write_data : stdout);
    return w == n ? 0 : -1;
}

static int report(Easy *e, int64_t total, int64_t now) {
    if (e->noprogress) return 0;
    if (e->xferinfo) return e->xferinfo(e->xferinfo_data, total > 0 ? total : 0, now, 0, 0);
    if (e->progress) return e->progress(e->xferinfo_data, total > 0 ? (double)total : 0, (double)now, 0, 0);
    return 0;
}

/* One request on a new connection. Returns CURLE_OK with *redirect set when a followed redirect is due. */
static CURLcode one(Easy *e, const char *url, int post, char **redirect) {
    *redirect = NULL;
    Url u;
    if (parse_url(url, &u)) return fail(e, "bad URL %s", url), CURLE_URL_MALFORMAT;
    Conn *c = calloc(1, sizeof *c);
    if (!c) return CURLE_COULDNT_CONNECT;
    CURLcode rc = CURLE_COULDNT_CONNECT;
    if (conn_open(c, e, u.host, u.port, u.tls)) goto out;

    long body_n = post ? (e->postsize > 0 ? e->postsize : (e->postfields ? (long)strlen(e->postfields) : 0)) : 0;
    size_t cap = 8192 + strlen(u.path);
    for (struct curl_slist *h = e->headers; h; h = h->next) cap += strlen(h->data) + 2;
    char *req = malloc(cap);
    if (!req) goto out;
    int defport = !strcmp(u.port, u.tls ? "443" : "80");
    int w = snprintf(req, cap, "%s %s HTTP/1.1\r\nHost: %s%s%s\r\nConnection: close\r\nAccept-Encoding: identity\r\n",
                     post ? "POST" : "GET", u.path, u.host, defport ? "" : ":", defport ? "" : u.port);
    if (w < 0 || (size_t)w >= cap) { free(req); fail(e, "request too large"); goto out; }
    size_t n = (size_t)w;
    int has_ua = 0, has_ct = 0, has_accept = 0;
    for (struct curl_slist *h = e->headers; h; h = h->next) {
        if (!strchr(h->data, ':')) continue; /* "Name;" forms: not used by the restore tools */
        has_ua |= !strncasecmp(h->data, "User-Agent:", 11);
        has_ct |= !strncasecmp(h->data, "Content-Type:", 13);
        has_accept |= !strncasecmp(h->data, "Accept:", 7);
        w = snprintf(req + n, cap - n, "%s\r\n", h->data);
        if (w < 0 || (size_t)w >= cap - n) { free(req); fail(e, "request too large"); goto out; }
        n += (size_t)w;
    }
    if (!has_ua) {
        w = snprintf(req + n, cap - n, "User-Agent: %s\r\n", e->useragent ? e->useragent : "trilith-android");
        if (w < 0 || (size_t)w >= cap - n) { free(req); fail(e, "request too large"); goto out; }
        n += (size_t)w;
    }
    if (!has_accept) {
        w = snprintf(req + n, cap - n, "Accept: */*\r\n");
        if (w < 0 || (size_t)w >= cap - n) { free(req); fail(e, "request too large"); goto out; }
        n += (size_t)w;
    }
    if (post) {
        if (!has_ct) {
            w = snprintf(req + n, cap - n, "Content-Type: application/x-www-form-urlencoded\r\n");
            if (w < 0 || (size_t)w >= cap - n) { free(req); fail(e, "request too large"); goto out; }
            n += (size_t)w;
        }
        w = snprintf(req + n, cap - n, "Content-Length: %ld\r\n", body_n);
        if (w < 0 || (size_t)w >= cap - n) { free(req); fail(e, "request too large"); goto out; }
        n += (size_t)w;
    }
    w = snprintf(req + n, cap - n, "\r\n");
    if (w < 0 || (size_t)w >= cap - n) { free(req); fail(e, "request too large"); goto out; }
    n += (size_t)w;
    int bad = conn_write(c, req, n) || (body_n && conn_write(c, e->postfields, (size_t)body_n));
    free(req);
    if (bad) {
        fail(e, "sending to %s failed", u.host);
        goto out;
    }

    char line[8192];
    int status = 0;
    do { /* 1xx answers come before the real one */
        if (conn_line(c, line, sizeof line) < 0 || sscanf(line, "HTTP/%*s %d", &status) != 1) {
            fail(e, "no HTTP answer from %s", u.host);
            goto out;
        }
        if (status >= 100 && status < 200)
            while (conn_line(c, line, sizeof line) > 0) {}
    } while (status >= 100 && status < 200);
    e->response_code = status;
    int redirecting = e->follow && (status == 301 || status == 302 || status == 303 || status == 307 || status == 308);
    char status_line[64];
    snprintf(status_line, sizeof status_line, "HTTP/1.1 %d\r\n", status);
    if (e->header_cb && !redirecting) e->header_cb(status_line, 1, strlen(status_line), e->header_data);
    int64_t length = -1;
    int chunked = 0;
    for (;;) {
        int k = conn_line(c, line, sizeof line - 2);
        if (k < 0) {
            fail(e, "%s closed the connection in the headers", u.host);
            goto out;
        }
        if (k == 0) break;
        if (!strncasecmp(line, "Content-Length:", 15)) length = strtoll(line + 15, NULL, 10);
        else if (!strncasecmp(line, "Transfer-Encoding:", 18) && strcasestr(line, "chunked")) chunked = 1;
        else if (redirecting && !strncasecmp(line, "Location:", 9)) {
            const char *v = line + 9;
            while (*v == ' ' || *v == '\t') v++;
            *redirect = resolve(&u, v);
        }
        if (e->header_cb && !redirecting) {
            memcpy(line + k, "\r\n", 3);
            e->header_cb(line, 1, (size_t)k + 2, e->header_data);
        }
    }
    if (e->header_cb && !redirecting) e->header_cb("\r\n", 1, 2, e->header_data);
    if (redirecting && *redirect) {
        rc = CURLE_OK;
        goto out;
    }

    /* The body: chunked, of a known length, or up to the end of the stream. */
    static __thread char body[65536];
    int64_t got = 0;
    rc = CURLE_OK;
    if (chunked) {
        for (;;) {
            if (conn_line(c, line, sizeof line) < 0) { rc = CURLE_COULDNT_CONNECT; break; }
            char *endp = NULL;
            int64_t size = strtoll(line, &endp, 16);
            if (endp == line || size < 0) { rc = CURLE_COULDNT_CONNECT; break; }
            if (size == 0) {
                while (conn_line(c, line, sizeof line) > 0) {} /* trailers */
                break;
            }
            while (size > 0) {
                long r = conn_read(c, body, size < (int64_t)sizeof body ? (size_t)size : sizeof body);
                if (r <= 0) { rc = CURLE_COULDNT_CONNECT; break; }
                if (deliver(e, body, (size_t)r)) { rc = CURLE_WRITE_ERROR; break; }
                size -= r, got += r;
                if (report(e, -1, got)) { rc = CURLE_WRITE_ERROR; break; }
            }
            if (rc != CURLE_OK) break;
            if (conn_line(c, line, sizeof line) < 0) { rc = CURLE_COULDNT_CONNECT; break; } /* the CRLF after the chunk */
        }
    } else {
        while (length < 0 || got < length) {
            size_t want = sizeof body;
            if (length >= 0 && length - got < (int64_t)want) want = (size_t)(length - got);
            long r = conn_read(c, body, want);
            if (r == 0 && length < 0) break;
            if (r <= 0) { rc = CURLE_COULDNT_CONNECT; break; }
            if (deliver(e, body, (size_t)r)) { rc = CURLE_WRITE_ERROR; break; }
            got += r;
            if (report(e, length, got)) { rc = CURLE_WRITE_ERROR; break; }
        }
    }
    if (rc == CURLE_COULDNT_CONNECT) fail(e, "%s: the answer was cut short after %lld bytes", u.host, (long long)got);
out:
    conn_close(c);
    free(c);
    return rc;
}

CURLcode curl_easy_perform(CURL *c) {
    Easy *e = (Easy *)c;
    if (!e || !e->url) return CURLE_URL_MALFORMAT;
    char *url = strdup(e->url);
    int post = e->post;
    CURLcode rc = CURLE_OK;
    for (int hops = 0; url; hops++) {
        char *next = NULL;
        rc = one(e, url, post, &next);
        free(url);
        url = NULL;
        if (rc != CURLE_OK || !next) break;
        if (hops >= 10) {
            free(next);
            fail(e, "too many redirects");
            rc = CURLE_COULDNT_CONNECT;
            break;
        }
        if (e->response_code != 307 && e->response_code != 308) post = 0;
        url = next;
    }
    return rc;
}

struct curl_slist *curl_slist_append(struct curl_slist *list, const char *s) {
    struct curl_slist *n = calloc(1, sizeof *n);
    if (!n) return list;
    n->data = s ? strdup(s) : NULL;
    if (s && !n->data) { free(n); return list; }
    if (!list) return n;
    struct curl_slist *p = list;
    while (p->next) p = p->next;
    p->next = n;
    return list;
}

void curl_slist_free_all(struct curl_slist *list) {
    while (list) {
        struct curl_slist *n = list->next;
        free(list->data);
        free(list);
        list = n;
    }
}

const char *curl_easy_strerror(CURLcode c) {
    switch (c) {
    case CURLE_OK: return "No error";
    case CURLE_URL_MALFORMAT: return "URL using bad/illegal format";
    case CURLE_COULDNT_CONNECT: return "Could not connect";
    case CURLE_WRITE_ERROR: return "Write error";
    default: return "curl error";
    }
}

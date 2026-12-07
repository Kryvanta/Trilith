/* Modified for Trilith on 2026-11-26: names changed. */
/* The folder and clipboard a virtual Mac shares with the device it runs on.

   The folder is a small WebDAV server, because macOS has a WebDAV client built in, so it mounts like any
   network drive with nothing to install for that part. The network hands each connection the guest makes to
   10.0.2.4:80 to a Unix socket in the app's own storage: no TCP port is open, so other apps can't reach this.

   /.trilith/ is not part of the folder. It has the clipboard, where the helper inside macOS (tools/trilith-agent.m)
   waits for the device's clipboard and sends the guest's, and what it takes to install that helper.

   Locks are accepted but not enforced: macOS only writes to a server that offers them, and there is one client. */
#include "share.h"

#include <copyfile.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <removefile.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define HEAD_MAX (32 * 1024)
#define SMALL_BODY_MAX (16 * 1024 * 1024) /* a clipboard, or a request's XML */
#define TEMP_PREFIX ".trilith-put-"

static char root[PATH_MAX];
static char agent_path[PATH_MAX];

/* ---- the clipboard ---- */

static pthread_mutex_t clip_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t clip_cond = PTHREAD_COND_INITIALIZER;
static char *device_clip; /* the device's, for the guest */
static unsigned long device_seq;
static char *guest_clip; /* the guest's, until the device takes it */
static time_t agent_seen;

void hv_share_set_clipboard(const char *text) {
    pthread_mutex_lock(&clip_mu);
    free(device_clip);
    device_clip = strdup(text);
    device_seq++;
    pthread_cond_broadcast(&clip_cond);
    pthread_mutex_unlock(&clip_mu);
}

char *hv_share_take_clipboard(void) {
    pthread_mutex_lock(&clip_mu);
    char *text = guest_clip;
    guest_clip = NULL;
    pthread_mutex_unlock(&clip_mu);
    return text;
}

long hv_share_agent_seen(void) {
    pthread_mutex_lock(&clip_mu);
    long ago = agent_seen ? (long)(time(NULL) - agent_seen) : -1;
    pthread_mutex_unlock(&clip_mu);
    return ago;
}

/* ---- connections ---- */

typedef struct Conn {
    int fd;
    char buf[64 * 1024]; /* read ahead */
    size_t at, have;
} Conn;

typedef struct Request {
    char method[16];
    char target[HEAD_MAX]; /* as sent, without the query */
    char path[PATH_MAX];   /* decoded */
    char query[128];
    char destination[PATH_MAX]; /* decoded path */
    char if_header[256];
    long long length;
    int chunked, expect_continue, close, overwrite, depth;
    long long range_from, range_to; /* -1: none */
    long chunk_left;
    int body_done;
} Request;

/* A growing string for XML. */
typedef struct Text {
    char *s;
    size_t len, cap;
} Text;

static void add(Text *t, const char *s, size_t n) {
    if (t->len + n + 1 > t->cap) {
        size_t next_cap = (t->len + n + 1) * 2;
        char *next = realloc(t->s, next_cap);
        if (!next) return;
        t->s = next;
        t->cap = next_cap;
    }
    memcpy(t->s + t->len, s, n);
    t->len += n;
    t->s[t->len] = 0;
}

static void adds(Text *t, const char *s) { add(t, s, strlen(s)); }

static void addf(Text *t, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#include <stdarg.h>
static void addf(Text *t, const char *fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (n > 0) add(t, line, (size_t)n < sizeof line ? (size_t)n : sizeof line - 1);
}

static void add_xml(Text *t, const char *s) {
    for (; *s; s++) {
        switch (*s) {
        case '&': adds(t, "&amp;"); break;
        case '<': adds(t, "&lt;"); break;
        case '>': adds(t, "&gt;"); break;
        case '"': adds(t, "&quot;"); break;
        default: add(t, s, 1);
        }
    }
}

static void add_url(Text *t, const char *s) {
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || strchr("-._~/", c)) add(t, s, 1);
        else addf(t, "%%%02X", c);
    }
}

static int send_all(int fd, const void *p, size_t n) {
    const char *c = p;
    while (n) {
        ssize_t w = send(fd, c, n, 0);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return -1;
        c += w, n -= (size_t)w;
    }
    return 0;
}

static ssize_t conn_read(Conn *c, void *out, size_t n) {
    if (c->at < c->have) {
        size_t take = c->have - c->at < n ? c->have - c->at : n;
        memcpy(out, c->buf + c->at, take);
        c->at += take;
        return (ssize_t)take;
    }
    for (;;) {
        ssize_t r = recv(c->fd, out, n, 0);
        if (r < 0 && errno == EINTR) continue;
        return r;
    }
}

/* A line of a chunked body's framing. */
static int conn_line(Conn *c, char *line, size_t cap) {
    size_t n = 0;
    while (n + 1 < cap) {
        char ch;
        if (conn_read(c, &ch, 1) != 1) return -1;
        if (ch == '\n') {
            if (n && line[n - 1] == '\r') n--;
            line[n] = 0;
            return 0;
        }
        line[n++] = ch;
    }
    return -1;
}

/* The next piece of the request's body: >0 bytes, 0 at its end, <0 if the connection broke. */
static ssize_t body_read(Conn *c, Request *r, void *out, size_t n) {
    if (r->body_done) return 0;
    if (r->chunked) {
        if (r->chunk_left == 0) {
            char line[64];
            if (conn_line(c, line, sizeof line) != 0) return -1;
            if (!line[0] && conn_line(c, line, sizeof line) != 0) return -1; /* the CRLF ending the last chunk */
            r->chunk_left = strtol(line, NULL, 16);
            if (r->chunk_left < 0) return -1;
            if (r->chunk_left == 0) {
                while (conn_line(c, line, sizeof line) == 0 && line[0]) {} /* trailers */
                r->body_done = 1;
                return 0;
            }
        }
        size_t take = (size_t)r->chunk_left < n ? (size_t)r->chunk_left : n;
        ssize_t got = conn_read(c, out, take);
        if (got <= 0) return -1;
        r->chunk_left -= got;
        return got;
    }
    if (r->length <= 0) {
        r->body_done = 1;
        return 0;
    }
    size_t take = (unsigned long long)r->length < n ? (size_t)r->length : n;
    ssize_t got = conn_read(c, out, take);
    if (got <= 0) return -1;
    r->length -= got;
    return got;
}

static void body_ready(Conn *c, Request *r) {
    if (r->expect_continue) {
        r->expect_continue = 0;
        static const char go[] = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(c->fd, go, sizeof go - 1);
    }
}

/* Reads what is left of a body, so the connection can carry on. Returns -1 if it can't. */
static int body_discard(Conn *c, Request *r) {
    char junk[8192];
    body_ready(c, r);
    for (;;) {
        ssize_t got = body_read(c, r, junk, sizeof junk);
        if (got == 0) return 0;
        if (got < 0) return -1;
    }
}

static char *body_small(Conn *c, Request *r, size_t *len) {
    Text t = {0};
    char piece[16384];
    body_ready(c, r);
    for (;;) {
        ssize_t got = body_read(c, r, piece, sizeof piece);
        if (got < 0 || t.len + (size_t)got > SMALL_BODY_MAX) {
            free(t.s);
            return NULL;
        }
        if (got == 0) break;
        add(&t, piece, (size_t)got);
    }
    add(&t, "", 0);
    *len = t.len;
    return t.s;
}

static int respond(Conn *c, Request *r, int status, const char *reason, const char *headers, const char *body, size_t len) {
    char head[2048];
    int n = snprintf(head, sizeof head, "HTTP/1.1 %d %s\r\nServer: Trilith\r\nContent-Length: %zu\r\n%s%s\r\n", status, reason, len,
                     headers ? headers : "", r->close ? "Connection: close\r\n" : "");
    if (n < 0 || (size_t)n >= sizeof head) return -1;
    if (send_all(c->fd, head, (size_t)n) != 0) return -1;
    return (body && len && strcmp(r->method, "HEAD") != 0) ? send_all(c->fd, body, len) : 0;
}

static int respond_empty(Conn *c, Request *r, int status, const char *reason) {
    return respond(c, r, status, reason, NULL, NULL, 0);
}

/* ---- paths ---- */

static int hex(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Percent-decodes a URL path, and refuses any that could leave the folder. */
static int decode_path(const char *in, char *out, size_t cap) {
    size_t n = 0;
    for (const char *p = in; *p; p++) {
        int c = (unsigned char)*p;
        if (c == '%') {
            int a = hex(p[1]), b = a < 0 ? -1 : hex(p[2]);
            if (a < 0 || b < 0) return -1;
            c = a * 16 + b;
            p += 2;
            if (c == 0) return -1;
        }
        if (n + 1 >= cap) return -1;
        out[n++] = (char)c;
    }
    out[n] = 0;
    if (out[0] != '/') return -1;
    for (const char *s = out; s; s = strchr(s + 1, '/')) {
        const char *part = s + 1, *end = strchr(part, '/');
        size_t len = end ? (size_t)(end - part) : strlen(part);
        if (len == 2 && part[0] == '.' && part[1] == '.') return -1;
    }
    return 0;
}

static int local_path(const char *path, char *out, size_t cap) {
    int n = snprintf(out, cap, "%s%s", root, path);
    if (n < 0 || (size_t)n >= cap) return -1;
    while (n > 1 && out[n - 1] == '/') out[--n] = 0;
    return 0;
}

/* ---- the folder ---- */

static void add_entry(Text *t, const char *url_path, const char *name, const struct stat *st, int is_root) {
    int dir = S_ISDIR(st->st_mode);
    char modified[64], created[64];
    struct tm tm;
    gmtime_r(&st->st_mtimespec.tv_sec, &tm);
    strftime(modified, sizeof modified, "%a, %d %b %Y %H:%M:%S GMT", &tm);
    gmtime_r(&st->st_birthtimespec.tv_sec, &tm);
    strftime(created, sizeof created, "%Y-%m-%dT%H:%M:%SZ", &tm);
    adds(t, "<D:response><D:href>");
    add_url(t, url_path);
    if (dir && url_path[strlen(url_path) - 1] != '/') adds(t, "/");
    adds(t, "</D:href><D:propstat><D:prop><D:displayname>");
    add_xml(t, name);
    addf(t, "</D:displayname><D:getlastmodified>%s</D:getlastmodified><D:creationdate>%s</D:creationdate>", modified, created);
    if (dir) {
        adds(t, "<D:resourcetype><D:collection/></D:resourcetype>");
    } else {
        addf(t, "<D:resourcetype/><D:getcontentlength>%lld</D:getcontentlength><D:getcontenttype>application/octet-stream</D:getcontenttype>"
                "<D:getetag>\"%llx-%llx\"</D:getetag>",
             (long long)st->st_size, (unsigned long long)st->st_size, (unsigned long long)st->st_mtimespec.tv_sec);
    }
    adds(t, "<D:supportedlock><D:lockentry><D:lockscope><D:exclusive/></D:lockscope><D:locktype><D:write/></D:locktype></D:lockentry></D:supportedlock>"
            "<D:lockdiscovery/>");
    if (is_root) {
        struct statfs fs;
        if (statfs(root, &fs) == 0) {
            addf(t, "<D:quota-available-bytes>%llu</D:quota-available-bytes><D:quota-used-bytes>%llu</D:quota-used-bytes>",
                 (unsigned long long)fs.f_bavail * fs.f_bsize, (unsigned long long)(fs.f_blocks - fs.f_bfree) * fs.f_bsize);
        }
    }
    adds(t, "</D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>");
}

static int do_propfind(Conn *c, Request *r) {
    if (body_discard(c, r) != 0) return -1;
    char local[PATH_MAX];
    struct stat st;
    if (local_path(r->path, local, sizeof local) != 0 || stat(local, &st) != 0) return respond_empty(c, r, 404, "Not Found");
    Text t = {0};
    adds(&t, "<?xml version=\"1.0\" encoding=\"utf-8\"?><D:multistatus xmlns:D=\"DAV:\">");
    const char *slash = strrchr(r->path, '/');
    int is_root = strcmp(r->path, "/") == 0;
    add_entry(&t, r->path, is_root ? "Trilith" : (slash && slash[1] ? slash + 1 : r->path), &st, is_root);
    if (S_ISDIR(st.st_mode) && r->depth != 0) {
        DIR *d = opendir(local);
        struct dirent *e;
        while (d && (e = readdir(d))) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..") || !strncmp(e->d_name, TEMP_PREFIX, strlen(TEMP_PREFIX))) continue;
            char child[PATH_MAX], url[PATH_MAX];
            struct stat cs;
            if (snprintf(child, sizeof child, "%s/%s", local, e->d_name) >= (int)sizeof child) continue;
            if (snprintf(url, sizeof url, "%s%s%s", r->path, r->path[strlen(r->path) - 1] == '/' ? "" : "/", e->d_name) >= (int)sizeof url) continue;
            if (lstat(child, &cs) != 0 || !(S_ISREG(cs.st_mode) || S_ISDIR(cs.st_mode))) continue; /* no links out of the folder */
            add_entry(&t, url, e->d_name, &cs, 0);
        }
        if (d) closedir(d);
    }
    adds(&t, "</D:multistatus>");
    int rc = respond(c, r, 207, "Multi-Status", "Content-Type: application/xml; charset=utf-8\r\n", t.s, t.len);
    free(t.s);
    return rc;
}

static int do_proppatch(Conn *c, Request *r) {
    if (body_discard(c, r) != 0) return -1;
    Text t = {0};
    adds(&t, "<?xml version=\"1.0\" encoding=\"utf-8\"?><D:multistatus xmlns:D=\"DAV:\"><D:response><D:href>");
    add_url(&t, r->path);
    adds(&t, "</D:href><D:propstat><D:prop/><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response></D:multistatus>");
    int rc = respond(c, r, 207, "Multi-Status", "Content-Type: application/xml; charset=utf-8\r\n", t.s, t.len);
    free(t.s);
    return rc;
}

static int do_get(Conn *c, Request *r) {
    if (body_discard(c, r) != 0) return -1;
    char local[PATH_MAX];
    struct stat st;
    if (local_path(r->path, local, sizeof local) != 0) return respond_empty(c, r, 404, "Not Found");
    int fd = open(local, O_RDONLY | O_NOFOLLOW);
    if (fd < 0 || fstat(fd, &st) != 0) {
        if (fd >= 0) close(fd);
        return respond_empty(c, r, 404, "Not Found");
    }
    if (S_ISDIR(st.st_mode)) {
        close(fd);
        return respond_empty(c, r, 405, "Method Not Allowed");
    }
    long long from = 0, to = st.st_size - 1;
    int partial = 0;
    if (r->range_from >= 0 || r->range_to >= 0) {
        if (r->range_from < 0) { /* the last N bytes */
            from = st.st_size > r->range_to ? st.st_size - r->range_to : 0;
        } else {
            from = r->range_from;
            if (r->range_to >= 0 && r->range_to < to) to = r->range_to;
        }
        if ((st.st_size > 0 && from >= st.st_size) || to < from) {
            close(fd);
            char h[80];
            snprintf(h, sizeof h, "Content-Range: bytes */%lld\r\n", (long long)st.st_size);
            return respond(c, r, 416, "Range Not Satisfiable", h, NULL, 0);
        }
        partial = 1;
    }
    long long len = st.st_size ? to - from + 1 : 0;
    char modified[64];
    struct tm tm;
    gmtime_r(&st.st_mtimespec.tv_sec, &tm);
    strftime(modified, sizeof modified, "%a, %d %b %Y %H:%M:%S GMT", &tm);
    char head[1024];
    int n = snprintf(head, sizeof head,
                     "HTTP/1.1 %s\r\nServer: Trilith\r\nContent-Length: %lld\r\nContent-Type: application/octet-stream\r\nAccept-Ranges: bytes\r\n"
                     "Last-Modified: %s\r\nETag: \"%llx-%llx\"\r\n",
                     partial ? "206 Partial Content" : "200 OK", len, modified, (unsigned long long)st.st_size,
                     (unsigned long long)st.st_mtimespec.tv_sec);
    if (partial && n >= 0 && (size_t)n < sizeof head) {
        int extra = snprintf(head + n, sizeof head - (size_t)n, "Content-Range: bytes %lld-%lld/%lld\r\n", from, to, (long long)st.st_size);
        n = (extra < 0) ? -1 : n + extra;
    }
    if (n >= 0 && (size_t)n < sizeof head) {
        int extra = snprintf(head + n, sizeof head - (size_t)n, "%s\r\n", r->close ? "Connection: close\r\n" : "");
        n = (extra < 0) ? -1 : n + extra;
    }
    if (n < 0 || (size_t)n >= sizeof head) {
        close(fd);
        return -1;
    }
    int rc = send_all(c->fd, head, (size_t)n);
    if (rc == 0 && strcmp(r->method, "HEAD") != 0) {
        static const size_t piece = 256 * 1024;
        char *buf = malloc(piece);
        if (!buf) {
            close(fd);
            return -1;
        }
        long long at = from, left = len;
        while (rc == 0 && left > 0) {
            ssize_t got = pread(fd, buf, (size_t)left < piece ? (size_t)left : piece, at);
            if (got <= 0) rc = -1;
            else {
                rc = send_all(c->fd, buf, (size_t)got);
                at += got, left -= got;
            }
        }
        free(buf);
    }
    close(fd);
    return rc;
}

/* Into a temporary file beside it, then renamed, so a transfer cut short leaves the old file alone. */
static int do_put(Conn *c, Request *r) {
    char local[PATH_MAX], temp[PATH_MAX];
    struct stat st;
    if (local_path(r->path, local, sizeof local) != 0) {
        body_discard(c, r);
        return respond_empty(c, r, 403, "Forbidden");
    }
    int existed = stat(local, &st) == 0;
    if (existed && S_ISDIR(st.st_mode)) {
        if (body_discard(c, r) != 0) return -1;
        return respond_empty(c, r, 405, "Method Not Allowed");
    }
    char *slash = strrchr(local, '/');
    size_t dir_len = (size_t)(slash - local);
    if (snprintf(temp, sizeof temp, "%.*s/" TEMP_PREFIX "XXXXXX", (int)dir_len, local) >= (int)sizeof temp) {
        body_discard(c, r);
        return respond_empty(c, r, 414, "URI Too Long");
    }
    int fd = mkstemp(temp);
    if (fd < 0) {
        int gone = errno == ENOENT;
        if (body_discard(c, r) != 0) return -1;
        return gone ? respond_empty(c, r, 409, "Conflict") : respond_empty(c, r, 507, "Insufficient Storage");
    }
    fchmod(fd, 0644);
    body_ready(c, r);
    static const size_t piece = 256 * 1024;
    char *buf = malloc(piece);
    if (!buf) {
        close(fd);
        unlink(temp);
        return respond_empty(c, r, 500, "Internal Server Error");
    }
    int full = 0;
    for (;;) {
        ssize_t got = body_read(c, r, buf, piece);
        if (got < 0) { /* the client went away: no response to give */
            close(fd);
            unlink(temp);
            free(buf);
            return -1;
        }
        if (got == 0) break;
        if (!full) {
            for (ssize_t done = 0; done < got;) {
                ssize_t w = write(fd, buf + done, (size_t)(got - done));
                if (w < 0 && errno == EINTR) continue;
                if (w <= 0) {
                    full = 1;
                    break;
                }
                done += w;
            }
        }
    }
    free(buf);
    close(fd);
    if (full || rename(temp, local) != 0) {
        unlink(temp);
        return respond_empty(c, r, 507, "Insufficient Storage");
    }
    return existed ? respond_empty(c, r, 204, "No Content") : respond_empty(c, r, 201, "Created");
}

static int remove_path(const char *local) {
    struct stat st;
    if (lstat(local, &st) != 0) return -1;
    if (S_ISDIR(st.st_mode)) return removefile(local, NULL, REMOVEFILE_RECURSIVE);
    return unlink(local);
}

static int do_delete(Conn *c, Request *r) {
    if (body_discard(c, r) != 0) return -1;
    char local[PATH_MAX];
    if (strcmp(r->path, "/") == 0 || local_path(r->path, local, sizeof local) != 0) return respond_empty(c, r, 403, "Forbidden");
    if (remove_path(local) != 0) return errno == ENOENT ? respond_empty(c, r, 404, "Not Found") : respond_empty(c, r, 403, "Forbidden");
    return respond_empty(c, r, 204, "No Content");
}

static int do_mkcol(Conn *c, Request *r) {
    if (body_discard(c, r) != 0) return -1;
    char local[PATH_MAX];
    if (local_path(r->path, local, sizeof local) != 0) return respond_empty(c, r, 403, "Forbidden");
    if (mkdir(local, 0755) == 0) return respond_empty(c, r, 201, "Created");
    if (errno == EEXIST) return respond_empty(c, r, 405, "Method Not Allowed");
    if (errno == ENOENT) return respond_empty(c, r, 409, "Conflict");
    return respond_empty(c, r, 403, "Forbidden");
}

static int do_move_copy(Conn *c, Request *r, int move) {
    if (body_discard(c, r) != 0) return -1;
    char from[PATH_MAX], to[PATH_MAX];
    struct stat st;
    if (!r->destination[0] || strcmp(r->path, "/") == 0 || local_path(r->path, from, sizeof from) != 0 ||
        local_path(r->destination, to, sizeof to) != 0)
        return respond_empty(c, r, 400, "Bad Request");
    if (stat(from, &st) != 0) return respond_empty(c, r, 404, "Not Found");
    int existed = stat(to, &st) == 0;
    if (existed && !r->overwrite) return respond_empty(c, r, 412, "Precondition Failed");
    if (existed && strcmp(from, to) != 0 && remove_path(to) != 0) return respond_empty(c, r, 403, "Forbidden");
    int rc = move ? rename(from, to) : copyfile(from, to, NULL, COPYFILE_ALL | COPYFILE_RECURSIVE);
    if (rc != 0) return errno == ENOENT ? respond_empty(c, r, 409, "Conflict") : respond_empty(c, r, 403, "Forbidden");
    return existed ? respond_empty(c, r, 204, "No Content") : respond_empty(c, r, 201, "Created");
}

static int do_lock(Conn *c, Request *r) {
    if (body_discard(c, r) != 0) return -1;
    static unsigned long counter;
    char token[128];
    const char *open_ = strchr(r->if_header, '<'), *end = open_ ? strchr(open_, '>') : NULL;
    int valid_tok = 0;
    if (open_ && end && end > open_ + 1 && (size_t)(end - open_ - 1) < sizeof token) { /* a refresh keeps its token */
        valid_tok = 1;
        for (const char *p = open_ + 1; p < end; p++) {
            unsigned char ch = (unsigned char)*p;
            if (ch < 0x20 || ch == 0x7f || ch == '<' || ch == '>' || ch == '&' || ch == '"' || ch == '\'') {
                valid_tok = 0;
                break;
            }
        }
        if (valid_tok) snprintf(token, sizeof token, "%.*s", (int)(end - open_ - 1), open_ + 1);
    }
    if (!valid_tok) {
        snprintf(token, sizeof token, "opaquelocktoken:trilith-%lx-%lx", (unsigned long)time(NULL), __atomic_add_fetch(&counter, 1, __ATOMIC_RELAXED));
    }
    int status = 200;
    char local[PATH_MAX];
    struct stat st;
    if (local_path(r->path, local, sizeof local) != 0) return respond_empty(c, r, 403, "Forbidden");
    if (stat(local, &st) != 0) { /* locking a name that isn't there makes an empty file */
        int fd = open(local, O_CREAT | O_WRONLY, 0644);
        if (fd < 0) return respond_empty(c, r, 409, "Conflict");
        close(fd);
        status = 201;
    }
    Text t = {0};
    addf(&t, "<?xml version=\"1.0\" encoding=\"utf-8\"?><D:prop xmlns:D=\"DAV:\"><D:lockdiscovery><D:activelock>"
             "<D:locktype><D:write/></D:locktype><D:lockscope><D:exclusive/></D:lockscope><D:depth>0</D:depth>"
             "<D:timeout>Second-3600</D:timeout><D:locktoken><D:href>%s</D:href></D:locktoken></D:activelock></D:lockdiscovery></D:prop>",
         token);
    if (!t.s) return respond_empty(c, r, 500, "Internal Server Error");
    char headers[256];
    snprintf(headers, sizeof headers, "Content-Type: application/xml; charset=utf-8\r\nLock-Token: <%s>\r\n", token);
    int rc = respond(c, r, status, status == 201 ? "Created" : "OK", headers, t.s, t.len);
    free(t.s);
    return rc;
}

/* ---- /.trilith/ ---- */

/* What "curl -s http://10.0.2.4/.trilith/install | sh" runs in macOS. */
static const char install_script[] =
    "#!/bin/sh\n"
    "D=\"$HOME/Library/Application Support/Trilith\"\n"
    "P=\"$HOME/Library/LaunchAgents/com.trilith.agent.plist\"\n"
    "mkdir -p \"$D\" \"$HOME/Library/LaunchAgents\"\n"
    "launchctl bootout \"gui/$(id -u)/com.trilith.agent\" 2>/dev/null\n"
    "curl -fsS http://" HV_SHARE_ADDR "/.trilith/agent | gunzip > \"$D/trilith-agent\" || { echo 'Could not reach Trilith.'; exit 1; }\n"
    "chmod 755 \"$D/trilith-agent\"\n"
    "cat > \"$P\" <<EOF\n"
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
    "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
    "<plist version=\"1.0\"><dict>\n"
    "<key>Label</key><string>com.trilith.agent</string>\n"
    "<key>ProgramArguments</key><array><string>$D/trilith-agent</string></array>\n"
    "<key>RunAtLoad</key><true/><key>KeepAlive</key><true/>\n"
    "<key>LimitLoadToSessionType</key><string>Aqua</string>\n"
    "<key>ProcessType</key><string>Background</string>\n"
    "</dict></plist>\n"
    "EOF\n"
    "launchctl bootstrap \"gui/$(id -u)\" \"$P\"\n"
    "echo 'Trilith is set up. You can close this window.'\n";

/* Pure POSIX /bin/sh + LaunchAgent clipboard sync used when no compiled host agent binary is bundled (Android). */
static const char install_clipboard_script[] =
    "#!/bin/sh\n"
    "D=\"$HOME/Library/Application Support/Trilith\"\n"
    "S=\"$D/trilith-clipboard.sh\"\n"
    "P=\"$HOME/Library/LaunchAgents/com.trilith.agent.plist\"\n"
    "mkdir -p \"$D\" \"$HOME/Library/LaunchAgents\"\n"
    "launchctl bootout \"gui/$(id -u)/com.trilith.agent\" </dev/null >/dev/null 2>&1 || true\n"
    "cat > \"$S\" <<'TRILITH_CLIP_EOF'\n"
    "#!/bin/sh\n"
    "URL=\"http://" HV_SHARE_ADDR "/.trilith/clipboard\"\n"
    "TMPD=$(mktemp -d /tmp/trilith-clip.XXXXXX) || exit 1\n"
    "CHILD=\"\"\n"
    "cleanup() {\n"
    "  [ -n \"$CHILD\" ] && kill \"$CHILD\" 2>/dev/null || true\n"
    "  rm -rf \"$TMPD\"\n"
    "}\n"
    "trap cleanup EXIT INT TERM\n"
    ": > \"$TMPD/last_hash\"\n"
    ": > \"$TMPD/local_hash\"\n"
    "(\n"
    "  SEQ=0\n"
    "  while :; do\n"
    "    CODE=$(curl -fsS --max-time 35 -D \"$TMPD/hdr\" -o \"$TMPD/body\" -w '%{http_code}' \"$URL?since=$SEQ\" 2>/dev/null || echo 000)\n"
    "    NEW_SEQ=$(awk -F': *' 'tolower($1)==\"x-trilith-seq\"{gsub(/\\r/,\"\",$2); print $2}' \"$TMPD/hdr\" 2>/dev/null)\n"
    "    case \"$NEW_SEQ\" in\n"
    "      [0-9]*) [ -n \"$NEW_SEQ\" ] && SEQ=\"$NEW_SEQ\" ;;\n"
    "    esac\n"
    "    if [ \"$CODE\" = \"200\" ] && [ -s \"$TMPD/body\" ]; then\n"
    "      H=$(shasum \"$TMPD/body\" 2>/dev/null | awk '{print $1}')\n"
    "      printf '%s\\n' \"$H\" > \"$TMPD/last_hash\"\n"
    "      pbcopy < \"$TMPD/body\" 2>/dev/null || true\n"
    "    elif [ \"$CODE\" = \"000\" ]; then\n"
    "      sleep 2\n"
    "    fi\n"
    "  done\n"
    ") &\n"
    "CHILD=$!\n"
    "while :; do\n"
    "  pbpaste > \"$TMPD/out\" 2>/dev/null || : > \"$TMPD/out\"\n"
    "  if [ -s \"$TMPD/out\" ]; then\n"
    "    SZ=$(wc -c < \"$TMPD/out\" | tr -d ' ')\n"
    "    if [ \"${SZ:-0}\" -le 262144 ]; then\n"
    "      H=$(shasum \"$TMPD/out\" 2>/dev/null | awk '{print $1}')\n"
    "      LAST=$(cat \"$TMPD/last_hash\" 2>/dev/null || true)\n"
    "      PREV=$(cat \"$TMPD/local_hash\" 2>/dev/null || true)\n"
    "      if [ -n \"$H\" ] && [ \"$H\" != \"$LAST\" ] && [ \"$H\" != \"$PREV\" ]; then\n"
    "        printf '%s\\n' \"$H\" > \"$TMPD/local_hash\"\n"
    "        printf '%s\\n' \"$H\" > \"$TMPD/last_hash\"\n"
    "        curl -fsS --max-time 5 -X PUT --data-binary \"@$TMPD/out\" \"$URL\" >/dev/null 2>&1 || true\n"
    "      fi\n"
    "    fi\n"
    "  fi\n"
    "  sleep 1\n"
    "done\n"
    "TRILITH_CLIP_EOF\n"
    "chmod 755 \"$S\"\n"
    "cat > \"$P\" <<EOF\n"
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
    "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
    "<plist version=\"1.0\"><dict>\n"
    "<key>Label</key><string>com.trilith.agent</string>\n"
    "<key>ProgramArguments</key><array><string>$S</string></array>\n"
    "<key>RunAtLoad</key><true/><key>KeepAlive</key><true/>\n"
    "<key>LimitLoadToSessionType</key><string>Aqua</string>\n"
    "<key>ProcessType</key><string>Background</string>\n"
    "</dict></plist>\n"
    "EOF\n"
    "launchctl bootstrap \"gui/$(id -u)\" \"$P\" </dev/null\n"
    "echo 'Trilith live clipboard sync is running. You can close this window.'\n";

/* What "curl -s http://10.0.2.4/.trilith/lighten | sh" runs in macOS: less background work and drawing, for a Mac
   whose CPUs are emulated. Launchd daemon list, MiniBuddy/UserAccountUpdater stamps, launchd override sync,
   and shrink cleanup are adapted from mxhm11cr/WSM (Apache-2.0).
   POSIX /bin/sh only; nothing reads the script's own stdin (sh is reading the script from it). */
#define TRILITH_USER_JOBS \
    "com.apple.assistantd com.apple.assistant_service com.apple.assistant_cdmd com.apple.siri.context.service " \
    "com.apple.siriactionsd com.apple.siriinferenced com.apple.siriknowledged com.apple.sirittsd com.apple.SiriTTSTrainingAgent " \
    "com.apple.intelligencecontextd com.apple.intelligenceflowd com.apple.intelligenceplatformd com.apple.intelligencetasksd " \
    "com.apple.generativeexperiencesd com.apple.knowledge-agent com.apple.knowledgeconstructiond com.apple.suggestd " \
    "com.apple.duetexpertd com.apple.parsecd com.apple.parsec-fbf com.apple.triald com.apple.mlhostd com.apple.translationd " \
    "com.apple.spotlightknowledged com.apple.spotlightknowledged.importer com.apple.spotlightknowledged.updater " \
    "com.apple.ContextStoreAgent com.apple.routined com.apple.CoreRoutine.helperservice com.apple.biomesyncd " \
    "com.apple.Spotlight com.apple.corespotlightd com.apple.managedcorespotlightd com.apple.metadata.mdbulkimport com.apple.helpd " \
    "com.apple.imagent com.apple.imcore.imtransferagent com.apple.imdpersistence.IMDPersistenceAgent " \
    "com.apple.telephonyutilities.callservicesd com.apple.callhistoryd com.apple.CallHistoryPluginHelper com.apple.CallHistorySyncHelper " \
    "com.apple.callintelligenced com.apple.sharingd com.apple.rapportd com.apple.RapportUIAgent com.apple.StatusKitAgent " \
    "com.apple.sociallayerd com.apple.liveactivitiesd " \
    "com.apple.findmy.findmylocateagent com.apple.findmymacmessenger com.apple.icloud.findmydeviced.findmydevice-user-agent " \
    "com.apple.icloud.searchpartyuseragent com.apple.familycircled com.apple.familynotificationd com.apple.FamilyControlsAgent " \
    "com.apple.familycontrols.useragent com.apple.ScreenTimeAgent com.apple.ScreenTimeSettingsAgent com.apple.UsageTrackingAgent " \
    "com.apple.dmd com.apple.AppSSOAgent " \
    "com.apple.photoanalysisd com.apple.photolibraryd com.apple.mediaanalysisd com.apple.cloudphotod com.apple.CloudPhotosConfiguration " \
    "com.apple.amp.mediasharingd com.apple.AMPLibraryAgent com.apple.itunescloudd com.apple.bird " \
    "com.apple.ap.adprivacyd com.apple.ap.promotedcontentd com.apple.SoftwareUpdateNotificationManager com.apple.financed " \
    "com.apple.chronod com.apple.newsd com.apple.weatherd com.apple.tipsd com.apple.gamed com.apple.homed com.apple.passd " \
    "com.apple.navd com.apple.geod com.apple.CoreLocationAgent com.apple.notificationcenterui.agent " \
    "com.apple.AddressBook.SourceSync com.apple.AddressBook.abd com.apple.AddressBook.AssistantService " \
    "com.apple.metrickitd com.apple.diagnosticextensionsd com.apple.ReportCrash com.apple.spindump_agent " \
    "com.apple.accessibility.heard com.apple.wifi.WiFiAgent com.apple.remindd com.apple.SafariBookmarksSyncAgent"

#define TRILITH_SYSTEM_JOBS \
    "com.apple.analyticsd com.apple.audioanalyticsd com.apple.ecosystemanalyticsd com.apple.wifianalyticsd " \
    "com.apple.osanalytics.osanalyticshelper com.apple.systemstats.analysis com.apple.systemstats.daily " \
    "com.apple.systemstats.microstackshot_periodic com.apple.spindump com.apple.metadata.mds.spindump " \
    "com.apple.PerfPowerServices com.apple.PerfPowerServicesExtended com.apple.perfpowermetricd " \
    "com.apple.triald.system com.apple.modelmanagerd com.apple.contextstored " \
    "com.apple.softwareupdated com.apple.mobile.softwareupdated com.apple.managedappdistributiond " \
    "com.apple.gamepolicyd com.apple.findmymacd com.apple.findmymacmessenger com.apple.findmy.findmybeaconingd " \
    "com.apple.icloud.findmydeviced com.apple.icloud.searchpartyd com.apple.backupd com.apple.backupd-helper " \
    "com.apple.InstallerDiagnostics.installerdiagd com.apple.InstallerDiagnostics.installerdiagwatcher " \
    "com.apple.wifip2pd com.apple.wifivelocityd com.apple.biometrickitd com.apple.inputanalyticsd com.apple.mediaanalysisd"

static const char lighten_script[] =
    "#!/bin/sh\n"
    "echo 'Making macOS lighter for Trilith...'\n"
    "U=$(id -u)\n"
    "HAVE_SUDO=0\n"
    "if sudo -n true </dev/null >/dev/null 2>&1; then\n"
    "  HAVE_SUDO=1\n"
    "elif [ -r /dev/tty ]; then\n"
    "  echo 'Optional: enter Mac password for system-wide optimization (or press Enter 3x to skip):'\n"
    "  if sudo -v </dev/tty 2>/dev/null; then HAVE_SUDO=1; fi\n"
    "fi\n"
    "defaults write com.apple.universalaccess reduceMotion -bool true </dev/null 2>/dev/null || "
    "echo '  Reduce Motion: turn it on in System Settings, Accessibility, Motion.'\n"
    "defaults write com.apple.universalaccess reduceTransparency -bool true </dev/null 2>/dev/null || "
    "echo '  Reduce Transparency: turn it on in System Settings, Accessibility, Display.'\n"
    "defaults write -g NSAutomaticWindowAnimationsEnabled -bool false </dev/null\n"
    "defaults write -g NSWindowResizeTime -float 0.001 </dev/null\n"
    "defaults write -g NSQuitAlwaysKeepsWindows -bool false </dev/null\n"
    "defaults write com.apple.dock launchanim -bool false </dev/null\n"
    "defaults write com.apple.dock mineffect -string scale </dev/null\n"
    "defaults write com.apple.dock show-recents -bool false </dev/null\n"
    "defaults -currentHost write com.apple.screensaver idleTime -int 0 </dev/null\n"
    "defaults write com.apple.WindowManager StandardHideWidgets -int 1 </dev/null\n"
    "defaults write com.apple.WindowManager StageManagerHideWidgets -int 1 </dev/null\n"
    "defaults write com.apple.WindowManager EnableStandardClickToShowDesktop -bool false </dev/null\n"
    "defaults write com.apple.WindowManager EnableTilingByEdgeDrag -bool false </dev/null\n"
    "defaults write com.apple.WindowManager EnableTopTilingByEdgeDrag -bool false </dev/null\n"
    "defaults write com.apple.loginwindow TALLogoutSavesState -bool false </dev/null\n"
    "defaults write com.apple.loginwindow LoginwindowLaunchesRelaunchApps -bool false </dev/null\n"
    "rm -f \"$HOME\"/Library/Preferences/ByHost/com.apple.loginwindow.*.plist 2>/dev/null\n"
    "SA_V=$(sw_vers -productVersion 2>/dev/null)\n"
    "SA_B=$(sw_vers -buildVersion 2>/dev/null)\n"
    "if [ -n \"$SA_V\" ] && [ -n \"$SA_B\" ]; then\n"
    "  for k in LastSeenCloudProductVersion LastSeenSyncProductVersion LastSeenDiagnosticsProductVersion "
    "LastSeenSiriProductVersion LastSeenAgeRangeSelectionProductVersion DidSeeNewFeaturesProductVersion; do\n"
    "    defaults write com.apple.SetupAssistant \"$k\" -string \"$SA_V\" </dev/null\n"
    "  done\n"
    "  defaults write com.apple.SetupAssistant LastSeenBuddyBuildVersion -string \"$SA_B\" </dev/null\n"
    "  defaults write com.apple.SetupAssistant MiniBuddyLaunchReason -int 0 </dev/null\n"
    "  defaults write com.apple.SetupAssistant MiniBuddyShouldLaunchToResumeSetup -bool false </dev/null\n"
    "  defaults write com.apple.loginwindow BuildVersionStampAsString -string \"$SA_B\" </dev/null\n"
    "  defaults write com.apple.loginwindow SystemVersionStampAsString -string \"$SA_V\" </dev/null\n"
    "  defaults write com.apple.loginwindow lastUpdatedBuildVersion -string \"$SA_B\" </dev/null\n"
    "  defaults write com.apple.loginwindow lastUpdatedSystemVersion -string \"$SA_V\" </dev/null\n"
    "  defaults write com.apple.UserAccountUpdater lastUpdatedBuildVersion -string \"$SA_B\" </dev/null\n"
    "  defaults write com.apple.UserAccountUpdater lastUpdatedSystemVersion -string \"$SA_V\" </dev/null\n"
    "fi\n"
    "defaults read com.apple.loginwindow MiniBuddyLaunch </dev/null >/dev/null 2>&1 && "
    "defaults delete com.apple.loginwindow MiniBuddyLaunch </dev/null 2>/dev/null || true\n"
    "W=\"/System/Library/Desktop Pictures/Solid Colors/Black.png\"\n"
    "[ -f \"$W\" ] || W=$(ls \"/System/Library/Desktop Pictures/Solid Colors/\"*.png 2>/dev/null | head -1)\n"
    "if [ -n \"$W\" ]; then\n"
    "  osascript -l JavaScript - \"$W\" </dev/null >/dev/null 2>&1 <<'JS'\n"
    "ObjC.import('AppKit');\n"
    "function run(argv) {\n"
    "  var url = $.NSURL.fileURLWithPath(argv[0]), screens = $.NSScreen.screens;\n"
    "  for (var i = 0; i < screens.count; i++)\n"
    "    $.NSWorkspace.sharedWorkspace.setDesktopImageURLForScreenOptionsError(url, screens.objectAtIndex(i), $({}), null);\n"
    "}\n"
    "JS\n"
    "fi\n"
    "USER_JOBS=\"" TRILITH_USER_JOBS "\"\n"
    "for j in $USER_JOBS; do\n"
    "  launchctl disable \"gui/$U/$j\" </dev/null >/dev/null 2>&1 || true\n"
    "  launchctl bootout \"gui/$U/$j\" </dev/null >/dev/null 2>&1 || true\n"
    "done\n"
    "if [ \"$HAVE_SUDO\" = 1 ]; then\n"
    "  for j in $USER_JOBS; do\n"
    "    sudo launchctl disable \"user/$U/$j\" </dev/null >/dev/null 2>&1 || true\n"
    "  done\n"
    "  SYSTEM_JOBS=\"" TRILITH_SYSTEM_JOBS "\"\n"
    "  for j in $SYSTEM_JOBS; do\n"
    "    sudo launchctl disable \"system/$j\" </dev/null >/dev/null 2>&1 || true\n"
    "    sudo launchctl bootout \"system/$j\" </dev/null >/dev/null 2>&1 || true\n"
    "  done\n"
    "  sudo launchctl enable system/com.apple.mds </dev/null >/dev/null 2>&1 || true\n"
    "  sudo mdutil -a -i off </dev/null >/dev/null 2>&1 || true\n"
    "  sudo log config --mode \"level:default\" </dev/null >/dev/null 2>&1 || true\n"
    "  sudo pmset -a displaysleep 0 sleep 0 disksleep 0 powernap 0 </dev/null >/dev/null 2>&1 || true\n"
    "  sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticCheckEnabled -bool false </dev/null 2>/dev/null || true\n"
    "  sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticDownload -bool false </dev/null 2>/dev/null || true\n"
    "  sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate CriticalUpdateInstall -bool false </dev/null 2>/dev/null || true\n"
    "  sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate ConfigDataInstall -bool false </dev/null 2>/dev/null || true\n"
    "  sudo defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticallyInstallMacOSUpdates -bool true </dev/null 2>/dev/null || true\n"
    "  sudo defaults write /Library/Preferences/com.apple.commerce AutoUpdate -bool false </dev/null 2>/dev/null || true\n"
    "  sudo defaults write /Library/Preferences/com.apple.TimeMachine DoNotOfferNewDisksForBackup -bool true </dev/null 2>/dev/null || true\n"
    "  sudo defaults write /Library/Preferences/com.apple.keyboardtype keyboardtype -dict-add \"1-1575-0\" -int 40 </dev/null 2>/dev/null || true\n"
    "  sudo chmod 644 /Library/Preferences/com.apple.SoftwareUpdate.plist /Library/Preferences/com.apple.TimeMachine.plist "
    "/Library/Preferences/com.apple.keyboardtype.plist </dev/null 2>/dev/null || true\n"
    "  if [ -n \"$SA_V\" ] && [ -n \"$SA_B\" ]; then\n"
    "    sudo defaults write /Library/Preferences/com.apple.SetupAssistant LastPreLoginTasksPerformedVersion -string \"$SA_V\" </dev/null 2>/dev/null || true\n"
    "    sudo defaults write /Library/Preferences/com.apple.SetupAssistant LastPreLoginTasksPerformedBuild -string \"$SA_B\" </dev/null 2>/dev/null || true\n"
    "  fi\n"
    "fi\n"
    "pkill -x Tips </dev/null >/dev/null 2>&1 || true\n"
    "killall Dock WindowManager tipsd chronod Spotlight corespotlightd spotlightknowledged duetexpertd siriinferenced "
    "SoftwareUpdateNotificationManager photoanalysisd mediaanalysisd knowledge-agent suggestd triald SafariBookmarksSyncAgent 2>/dev/null || true\n"
    "sync; sleep 1; sync\n"
    "ON=$(launchctl print-disabled \"gui/$U\" 2>/dev/null | grep -c '=> disabled' || true)\n"
    "echo \"Done: animations, heavy wallpaper, and $ON background agents disabled (system tweaks: $HAVE_SUDO).\"\n"
    "echo 'Also turn on Reduce Motion and Reduce Transparency: System Settings, Accessibility.'\n"
    "echo 'Log out and back in for all of it to take effect. To undo: curl -s http://" HV_SHARE_ADDR "/.trilith/unlighten | sh'\n";

/* Symmetrically re-enables services and settings changed by lighten_script. */
static const char unlighten_script[] =
    "#!/bin/sh\n"
    "echo 'Restoring macOS defaults...'\n"
    "U=$(id -u)\n"
    "HAVE_SUDO=0\n"
    "if sudo -n true </dev/null >/dev/null 2>&1; then\n"
    "  HAVE_SUDO=1\n"
    "elif [ -r /dev/tty ]; then\n"
    "  if sudo -v </dev/tty 2>/dev/null; then HAVE_SUDO=1; fi\n"
    "fi\n"
    "defaults write com.apple.universalaccess reduceMotion -bool false </dev/null 2>/dev/null || true\n"
    "defaults write com.apple.universalaccess reduceTransparency -bool false </dev/null 2>/dev/null || true\n"
    "defaults delete -g NSAutomaticWindowAnimationsEnabled </dev/null 2>/dev/null || true\n"
    "defaults delete -g NSWindowResizeTime </dev/null 2>/dev/null || true\n"
    "defaults delete -g NSQuitAlwaysKeepsWindows </dev/null 2>/dev/null || true\n"
    "defaults delete com.apple.dock launchanim </dev/null 2>/dev/null || true\n"
    "defaults delete com.apple.dock mineffect </dev/null 2>/dev/null || true\n"
    "defaults delete com.apple.dock show-recents </dev/null 2>/dev/null || true\n"
    "defaults -currentHost delete com.apple.screensaver idleTime </dev/null 2>/dev/null || true\n"
    "defaults write com.apple.WindowManager StandardHideWidgets -int 0 </dev/null\n"
    "defaults write com.apple.WindowManager StageManagerHideWidgets -int 0 </dev/null\n"
    "defaults delete com.apple.WindowManager EnableStandardClickToShowDesktop </dev/null 2>/dev/null || true\n"
    "defaults delete com.apple.WindowManager EnableTilingByEdgeDrag </dev/null 2>/dev/null || true\n"
    "defaults delete com.apple.WindowManager EnableTopTilingByEdgeDrag </dev/null 2>/dev/null || true\n"
    "defaults delete com.apple.loginwindow TALLogoutSavesState </dev/null 2>/dev/null || true\n"
    "defaults delete com.apple.loginwindow LoginwindowLaunchesRelaunchApps </dev/null 2>/dev/null || true\n"
    "USER_JOBS=\"" TRILITH_USER_JOBS "\"\n"
    "for j in $USER_JOBS; do\n"
    "  launchctl enable \"gui/$U/$j\" </dev/null >/dev/null 2>&1 || true\n"
    "done\n"
    "if [ \"$HAVE_SUDO\" = 1 ]; then\n"
    "  for j in $USER_JOBS; do\n"
    "    sudo launchctl enable \"user/$U/$j\" </dev/null >/dev/null 2>&1 || true\n"
    "  done\n"
    "  SYSTEM_JOBS=\"" TRILITH_SYSTEM_JOBS "\"\n"
    "  for j in $SYSTEM_JOBS; do\n"
    "    sudo launchctl enable \"system/$j\" </dev/null >/dev/null 2>&1 || true\n"
    "  done\n"
    "  sudo mdutil -a -i on </dev/null >/dev/null 2>&1 || true\n"
    "  sudo defaults delete /Library/Preferences/com.apple.SoftwareUpdate AutomaticCheckEnabled </dev/null 2>/dev/null || true\n"
    "  sudo defaults delete /Library/Preferences/com.apple.SoftwareUpdate AutomaticDownload </dev/null 2>/dev/null || true\n"
    "  sudo defaults delete /Library/Preferences/com.apple.SoftwareUpdate CriticalUpdateInstall </dev/null 2>/dev/null || true\n"
    "  sudo defaults delete /Library/Preferences/com.apple.SoftwareUpdate ConfigDataInstall </dev/null 2>/dev/null || true\n"
    "  sudo defaults delete /Library/Preferences/com.apple.commerce AutoUpdate </dev/null 2>/dev/null || true\n"
    "  sudo defaults delete /Library/Preferences/com.apple.TimeMachine DoNotOfferNewDisksForBackup </dev/null 2>/dev/null || true\n"
    "fi\n"
    "killall Dock WindowManager 2>/dev/null || true\n"
    "sync; sleep 1; sync\n"
    "echo 'Back as it was, apart from the wallpaper (System Settings, Wallpaper).'\n"
    "echo 'Log out and back in (or restart) for all of it to take effect.'\n";

/* Removes installer leftovers, heavy MobileAssets, old logs, sleepimage, and APFS local snapshots
   without touching font/system caches (adapted from mxhm11cr/WSM wsm-shrink.sh, Apache-2.0). */
#define TRILITH_SHRINK_BODY \
    "echo 'Reclaiming macOS disk space for Trilith...'\n" \
    "HAVE_SUDO=0\n" \
    "if sudo -n true </dev/null >/dev/null 2>&1; then\n" \
    "  HAVE_SUDO=1\n" \
    "elif [ -r /dev/tty ]; then\n" \
    "  echo 'Enter Mac password to remove system leftovers and snapshots:'\n" \
    "  if sudo -v </dev/tty 2>/dev/null; then HAVE_SUDO=1; fi\n" \
    "fi\n" \
    "BEFORE=$(df -k /System/Volumes/Data | awk 'NR==2 {print $3}')\n" \
    "rm -rf \"$HOME\"/Library/Logs/* 2>/dev/null || true\n" \
    "if [ \"$HAVE_SUDO\" = 1 ]; then\n" \
    "  sudo rm -rf \"/macOS Install Data\" /Applications/Install\\ macOS*.app \"/System/Volumes/Data/macOS Install Data\" 2>/dev/null || true\n" \
    "  sudo rm -rf \"/System/Volumes/Data/Previous Content/\"* 2>/dev/null || true\n" \
    "  sudo rm -rf /Library/Updates/* /private/var/db/softwareupdate/* 2>/dev/null || true\n" \
    "  sudo rm -rf /System/Library/AssetsV2/com_apple_MobileAsset_UAF_* /System/Library/AssetsV2/com_apple_MobileAsset_Trial* " \
    "/System/Library/AssetsV2/com_apple_MobileAsset_VoiceServices* /System/Library/AssetsV2/com_apple_MobileAsset_Speech* " \
    "/System/Library/AssetsV2/com_apple_MobileAsset_LinguisticData* 2>/dev/null || true\n" \
    "  sudo rm -rf /private/var/MobileAsset/AssetsV2/com_apple_MobileAsset_UAF_* /private/var/MobileAsset/AssetsV2/com_apple_MobileAsset_Trial* 2>/dev/null || true\n" \
    "  sudo rm -rf \"/Library/Application Support/com.apple.idleassetsd/Customer/\"* 2>/dev/null || true\n" \
    "  sudo log erase --all </dev/null >/dev/null 2>&1 || true\n" \
    "  sudo rm -rf /private/var/log/*.gz /private/var/log/asl/*.asl /Library/Logs/DiagnosticReports/* 2>/dev/null || true\n" \
    "  sudo mdutil -a -i off </dev/null >/dev/null 2>&1 || true\n" \
    "  sudo mdutil -a -E </dev/null >/dev/null 2>&1 || true\n" \
    "  sudo rm -f /private/var/vm/sleepimage 2>/dev/null || true\n" \
    "  for s in $(tmutil listlocalsnapshotdates / 2>/dev/null | grep -E '^[0-9]'); do\n" \
    "    sudo tmutil deletelocalsnapshots \"$s\" </dev/null >/dev/null 2>&1 || true\n" \
    "  done\n" \
    "else\n" \
    "  echo 'Warning: skipped system cleanup because sudo was unavailable.'\n" \
    "fi\n" \
    "sync\n" \
    "AFTER=$(df -k /System/Volumes/Data | awk 'NR==2 {print $3}')\n" \
    "FREED=$(( (BEFORE - AFTER) / 1024 ))\n" \
    "USED=$(df -h /System/Volumes/Data | awk 'NR==2 {print $3}')\n" \
    "echo \"Freed $FREED MB inside macOS (Data volume now uses $USED).\"\n"

static const char shrink_script[] =
    "#!/bin/sh\n"
    TRILITH_SHRINK_BODY
    "echo 'Tip: run curl -s http://" HV_SHARE_ADDR "/.trilith/shrink-compact | sh to punch sparse holes on Android storage.'\n";

static const char shrink_compact_script[] =
    "#!/bin/sh\n"
    TRILITH_SHRINK_BODY
    "if [ \"$HAVE_SUDO\" = 1 ]; then\n"
    "  AVAIL_MB=$(df -m /System/Volumes/Data 2>/dev/null | awk 'NR==2 {print $4}')\n"
    "  case \"$AVAIL_MB\" in \"\"|*[!0-9]*) AVAIL_MB=0 ;; esac\n"
    "  if [ \"$AVAIL_MB\" -gt 768 ]; then\n"
    "    COUNT=$(( (AVAIL_MB - 512) / 4 ))\n"
    "    if [ \"$COUNT\" -gt 0 ]; then\n"
    "      echo \"Zeroing free space ($((COUNT * 4)) MB, leaving 512 MB headroom)...\"\n"
    "      sudo dd if=/dev/zero of=/private/var/tmp/trilith-zero bs=4m count=\"$COUNT\" </dev/null 2>/dev/null || true\n"
    "      sync\n"
    "      sudo rm -f /private/var/tmp/trilith-zero\n"
    "      sync\n"
    "      echo 'Sparse disk compaction complete.'\n"
    "    fi\n"
    "  else\n"
    "    echo 'Not enough free headroom (>768 MB required) for safe zero-fill compaction.'\n"
    "  fi\n"
    "fi\n";

/* Installs .app, .dmg, .pkg/.mpkg, .zip, .xip, or .tar* from the shared folder or given paths,
   with Gatekeeper/xattr/codesign/Xcode fixups (adapted from mxhm11cr/WSM wsm-install.sh, Apache-2.0). */
static const char install_app_script[] =
    "#!/bin/sh\n"
    "WORK=$(mktemp -d /tmp/trilith-install.XXXXXX) || exit 1\n"
    "MOUNTS_FILE=\"$WORK/.mounts\"\n"
    "INSTALLED_FILE=\"$WORK/.installed\"\n"
    "MARKER=\"$WORK/.marker\"\n"
    ": > \"$MOUNTS_FILE\"\n"
    ": > \"$INSTALLED_FILE\"\n"
    "touch \"$MARKER\"\n"
    "sleep 1\n"
    "cleanup() {\n"
    "  while IFS= read -r m; do\n"
    "    [ -n \"$m\" ] && hdiutil detach \"$m\" -force -quiet </dev/null >/dev/null 2>&1 || true\n"
    "  done < \"$MOUNTS_FILE\"\n"
    "  rm -rf \"$WORK\"\n"
    "}\n"
    "trap cleanup EXIT INT TERM\n"
    "stage() { printf '==> %s\\n' \"$*\"; }\n"
    "fail() { printf 'Error: %s\\n' \"$*\" >&2; exit 1; }\n"
    "HAVE_SUDO=0\n"
    "if sudo -n true </dev/null >/dev/null 2>&1; then\n"
    "  HAVE_SUDO=1\n"
    "elif [ -r /dev/tty ]; then\n"
    "  echo 'Optional: enter Mac password to install into /Applications (or press Enter 3x to skip):'\n"
    "  if sudo -v </dev/tty 2>/dev/null; then HAVE_SUDO=1; fi\n"
    "fi\n"
    "run_priv() {\n"
    "  if [ \"$HAVE_SUDO\" = 1 ]; then sudo \"$@\" </dev/null; else \"$@\" </dev/null; fi\n"
    "}\n"
    "fixup_app() {\n"
    "  _app=\"$1\"\n"
    "  _plist=\"$_app/Contents/Info.plist\"\n"
    "  [ -f \"$_plist\" ] || return 0\n"
    "  run_priv xattr -dr com.apple.quarantine \"$_app\" >/dev/null 2>&1 || true\n"
    "  run_priv xattr -dr com.apple.provenance \"$_app\" >/dev/null 2>&1 || true\n"
    "  _exe=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' \"$_plist\" 2>/dev/null || true)\n"
    "  _bin=\"$_app/Contents/MacOS/$_exe\"\n"
    "  if [ -n \"$_exe\" ] && [ -f \"$_bin\" ]; then\n"
    "    [ -x \"$_bin\" ] || run_priv chmod -R a+rX,u+w \"$_app\" >/dev/null 2>&1 || true\n"
    "    [ -x \"$_bin\" ] || run_priv chmod a+x \"$_app\"/Contents/MacOS/* >/dev/null 2>&1 || true\n"
    "    _archs=$(lipo -archs \"$_bin\" 2>/dev/null || true)\n"
    "    case \" $_archs \" in\n"
    "      *\" arm64 \"*|\"  \") ;;\n"
    "      *) echo \"Note: $(basename \"$_app\" .app) is built for $_archs (requires Rosetta 2 for x86_64 binaries).\" ;;\n"
    "    esac\n"
    "  fi\n"
    "  _bid=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' \"$_plist\" 2>/dev/null || true)\n"
    "  case \"$_bid\" in\n"
    "    com.apple.*) ;;\n"
    "    *)\n"
    "      if ! codesign --verify --deep --strict \"$_app\" </dev/null >/dev/null 2>&1; then\n"
    "        stage \"Repairing signature of $(basename \"$_app\" .app)\"\n"
    "        run_priv codesign --force --deep --sign - \"$_app\" >/dev/null 2>&1 || true\n"
    "      fi\n"
    "      ;;\n"
    "  esac\n"
    "  if [ \"$_bid\" = \"com.apple.dt.Xcode\" ]; then\n"
    "    stage 'Preparing Xcode for first launch'\n"
    "    _dev=\"$_app/Contents/Developer\"\n"
    "    run_priv xcode-select -s \"$_dev\" >/dev/null 2>&1 || true\n"
    "    run_priv \"$_dev/usr/bin/xcodebuild\" -license accept >/dev/null 2>&1 || true\n"
    "    run_priv \"$_dev/usr/bin/xcodebuild\" -runFirstLaunch || true\n"
    "    run_priv /usr/sbin/DevToolsSecurity -enable >/dev/null 2>&1 || true\n"
    "  fi\n"
    "  /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f \"$_app\" </dev/null >/dev/null 2>&1 &\n"
    "  return 0\n"
    "}\n"
    "install_app() {\n"
    "  _src=\"${1%/}\"\n"
    "  _name=$(basename \"$_src\")\n"
    "  _dst=\"/Applications/$_name\"\n"
    "  if [ \"$_src\" = \"$_dst\" ]; then\n"
    "    printf '%s\\n' \"$_dst\" >> \"$INSTALLED_FILE\"\n"
    "    return 0\n"
    "  fi\n"
    "  stage \"Installing $_name\"\n"
    "  run_priv rm -rf \"$_dst\" || true\n"
    "  run_priv ditto \"$_src\" \"$_dst\" || fail \"couldn't copy $_name\"\n"
    "  run_priv xattr -dr com.apple.quarantine \"$_dst\" >/dev/null 2>&1 || true\n"
    "  printf '%s\\n' \"$_dst\" >> \"$INSTALLED_FILE\"\n"
    "}\n"
    "install_pkg() {\n"
    "  _pkg=\"$1\"\n"
    "  stage \"Running installer for $(basename \"$_pkg\")\"\n"
    "  [ \"$HAVE_SUDO\" = 1 ] || fail \"sudo is required to install packages ($(basename \"$_pkg\"))\"\n"
    "  sudo installer -pkg \"$_pkg\" -target / </dev/null || fail \"package installer failed for $(basename \"$_pkg\")\"\n"
    "  find /Applications -maxdepth 2 -name '*.app' -newer \"$MARKER\" 2>/dev/null >> \"$INSTALLED_FILE\" || true\n"
    "}\n"
    "handle_dir() {\n"
    "  _dir=\"$1\"\n"
    "  _found=0\n"
    "  for _a in \"$_dir\"/*.app \"$_dir\"/*/*.app; do\n"
    "    [ -e \"$_a\" ] || continue\n"
    "    [ -L \"$_a\" ] && continue\n"
    "    install_app \"$_a\"\n"
    "    _found=1\n"
    "  done\n"
    "  [ \"$_found\" = 1 ] && return 0\n"
    "  for _p in \"$_dir\"/*.pkg \"$_dir\"/*.mpkg \"$_dir\"/*/*.pkg \"$_dir\"/*/*.mpkg; do\n"
    "    [ -e \"$_p\" ] || continue\n"
    "    [ -L \"$_p\" ] && continue\n"
    "    install_pkg \"$_p\"\n"
    "    _found=1\n"
    "  done\n"
    "  [ \"$_found\" = 1 ] && return 0\n"
    "  for _sub in \"$_dir\"/*.dmg \"$_dir\"/*.zip; do\n"
    "    [ -e \"$_sub\" ] || continue\n"
    "    handle_file \"$_sub\"\n"
    "    _found=1\n"
    "  done\n"
    "  [ \"$_found\" = 1 ] || fail \"no Mac app or package found inside $_dir\"\n"
    "}\n"
    "MNT_IDX=0\n"
    "handle_file() {\n"
    "  _x=\"${1%/}\"\n"
    "  _low=$(printf '%s' \"$_x\" | tr '[:upper:]' '[:lower:]')\n"
    "  case \"$_low\" in\n"
    "    *.app)\n"
    "      install_app \"$_x\"\n"
    "      ;;\n"
    "    *.pkg|*.mpkg)\n"
    "      install_pkg \"$_x\"\n"
    "      ;;\n"
    "    *.dmg)\n"
    "      stage \"Opening $(basename \"$_x\")\"\n"
    "      MNT_IDX=$((MNT_IDX + 1))\n"
    "      _mp=\"$WORK/mnt$MNT_IDX\"\n"
    "      mkdir -p \"$_mp\"\n"
    "      yes | hdiutil attach -nobrowse -readonly -noautoopen -noverify -mountpoint \"$_mp\" \"$_x\" >/dev/null 2>&1 || fail \"couldn't mount $(basename \"$_x\")\"\n"
    "      printf '%s\\n' \"$_mp\" >> \"$MOUNTS_FILE\"\n"
    "      handle_dir \"$_mp\"\n"
    "      ;;\n"
    "    *.zip)\n"
    "      stage \"Unpacking $(basename \"$_x\")\"\n"
    "      _out=$(mktemp -d \"$WORK/zip.XXXXXX\")\n"
    "      ditto -x -k \"$_x\" \"$_out\" </dev/null || fail \"couldn't unpack $(basename \"$_x\")\"\n"
    "      rm -rf \"$_out/__MACOSX\"\n"
    "      handle_dir \"$_out\"\n"
    "      ;;\n"
    "    *.xip)\n"
    "      stage \"Unpacking $(basename \"$_x\")\"\n"
    "      _out=$(mktemp -d \"$WORK/xip.XXXXXX\")\n"
    "      (cd \"$_out\" && xip --expand \"$_x\" </dev/null) || fail \"couldn't unpack $(basename \"$_x\")\"\n"
    "      handle_dir \"$_out\"\n"
    "      ;;\n"
    "    *.tar|*.tar.gz|*.tgz|*.tar.bz2|*.tar.xz)\n"
    "      stage \"Unpacking $(basename \"$_x\")\"\n"
    "      _out=$(mktemp -d \"$WORK/tar.XXXXXX\")\n"
    "      tar -xf \"$_x\" -C \"$_out\" </dev/null || fail \"couldn't unpack $(basename \"$_x\")\"\n"
    "      handle_dir \"$_out\"\n"
    "      ;;\n"
    "    *)\n"
    "      if [ -d \"$_x\" ]; then\n"
    "        handle_dir \"$_x\"\n"
    "      else\n"
    "        fail \"unsupported item: $_x\"\n"
    "      fi\n"
    "      ;;\n"
    "  esac\n"
    "}\n"
    "if [ \"$#\" -gt 0 ]; then\n"
    "  for _arg in \"$@\"; do\n"
    "    [ -e \"$_arg\" ] || fail \"not found: $_arg\"\n"
    "    handle_file \"$_arg\"\n"
    "  done\n"
    "else\n"
    "  SHARE_VOL=\"\"\n"
    "  for _v in /Volumes/" HV_SHARE_ADDR "*; do\n"
    "    [ -d \"$_v\" ] && { SHARE_VOL=\"$_v\"; break; }\n"
    "  done\n"
    "  if [ -z \"$SHARE_VOL\" ]; then\n"
    "    stage 'Mounting shared folder http://" HV_SHARE_ADDR "/'\n"
    "    osascript -e 'mount volume \"http://" HV_SHARE_ADDR "/\"' </dev/null >/dev/null 2>&1 || true\n"
    "    sleep 1\n"
    "    for _v in /Volumes/" HV_SHARE_ADDR "*; do\n"
    "      [ -d \"$_v\" ] && { SHARE_VOL=\"$_v\"; break; }\n"
    "    done\n"
    "  fi\n"
    "  [ -n \"$SHARE_VOL\" ] || fail \"shared folder http://" HV_SHARE_ADDR "/ is not mounted\"\n"
    "  _any=0\n"
    "  for _item in \"$SHARE_VOL\"/*.app \"$SHARE_VOL\"/*.dmg \"$SHARE_VOL\"/*.pkg \"$SHARE_VOL\"/*.mpkg \"$SHARE_VOL\"/*.zip; do\n"
    "    [ -e \"$_item\" ] || continue\n"
    "    handle_file \"$_item\"\n"
    "    _any=1\n"
    "  done\n"
    "  [ \"$_any\" = 1 ] || fail \"no .app, .dmg, .pkg, or .zip found in $SHARE_VOL\"\n"
    "fi\n"
    "[ -s \"$INSTALLED_FILE\" ] || fail 'nothing was installed'\n"
    "stage 'Finishing'\n"
    "sort -u \"$INSTALLED_FILE\" | while IFS= read -r _app; do\n"
    "  [ -d \"$_app\" ] || continue\n"
    "  fixup_app \"$_app\"\n"
    "  echo \"Installed: $_app\"\n"
    "done\n";

static int serve_agent(Conn *c, Request *r) {
    if (body_discard(c, r) != 0) return -1;
    int fd = agent_path[0] ? open(agent_path, O_RDONLY) : -1;
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        if (fd >= 0) close(fd);
        return respond_empty(c, r, 404, "Not Found");
    }
    char *data = malloc((size_t)st.st_size);
    ssize_t got = data ? pread(fd, data, (size_t)st.st_size, 0) : -1;
    close(fd);
    int rc = got == st.st_size ? respond(c, r, 200, "OK", "Content-Type: application/octet-stream\r\n", data, (size_t)got)
                               : respond_empty(c, r, 500, "Internal Server Error");
    free(data);
    return rc;
}

/* GET ?since=N waits up to 25 s for a newer clipboard than N. */
static int clipboard_get(Conn *c, Request *r) {
    if (body_discard(c, r) != 0) return -1;
    unsigned long since = 0;
    const char *q = strstr(r->query, "since=");
    if (q) since = strtoul(q + 6, NULL, 10);
    struct timespec until;
    struct timeval now;
    gettimeofday(&now, NULL);
    until.tv_sec = now.tv_sec + 25;
    until.tv_nsec = now.tv_usec * 1000;
    pthread_mutex_lock(&clip_mu);
    agent_seen = time(NULL);
    while (device_seq <= since && pthread_cond_timedwait(&clip_cond, &clip_mu, &until) != ETIMEDOUT) {}
    agent_seen = time(NULL);
    unsigned long seq = device_seq;
    char *text = seq > since && device_clip ? strdup(device_clip) : NULL;
    pthread_mutex_unlock(&clip_mu);
    char headers[64];
    snprintf(headers, sizeof headers, "X-Trilith-Seq: %lu\r\n", seq);
    int rc = text ? respond(c, r, 200, "OK", headers, text, strlen(text)) : respond(c, r, 204, "No Content", headers, NULL, 0);
    free(text);
    return rc;
}

static int clipboard_put(Conn *c, Request *r) {
    size_t len = 0;
    char *text = body_small(c, r, &len);
    if (!text) return -1;
    pthread_mutex_lock(&clip_mu);
    free(guest_clip);
    guest_clip = text;
    agent_seen = time(NULL);
    pthread_mutex_unlock(&clip_mu);
    return respond_empty(c, r, 204, "No Content");
}

static int serve_trilith(Conn *c, Request *r) {
    const char *what = r->path + strlen("/.trilith/");
    if (!strcmp(r->method, "GET")) {
        const char *inst = agent_path[0] ? install_script : install_clipboard_script;
        size_t inst_len = agent_path[0] ? sizeof install_script - 1 : sizeof install_clipboard_script - 1;
        static const struct {
            const char *name;
            const char *body;
            size_t len;
        } scripts[] = {
            {"lighten", lighten_script, sizeof lighten_script - 1},
            {"unlighten", unlighten_script, sizeof unlighten_script - 1},
            {"shrink", shrink_script, sizeof shrink_script - 1},
            {"shrink-compact", shrink_compact_script, sizeof shrink_compact_script - 1},
            {"install-app", install_app_script, sizeof install_app_script - 1},
        };
        if (!strcmp(what, "install")) {
            if (body_discard(c, r) != 0) return -1;
            return respond(c, r, 200, "OK", "Content-Type: text/plain\r\n", inst, inst_len);
        }
        for (size_t i = 0; i < sizeof scripts / sizeof scripts[0]; i++) {
            if (!strcmp(what, scripts[i].name)) {
                if (body_discard(c, r) != 0) return -1;
                return respond(c, r, 200, "OK", "Content-Type: text/plain\r\n", scripts[i].body, scripts[i].len);
            }
        }
    }
    if (!strcmp(what, "agent") && !strcmp(r->method, "GET")) return serve_agent(c, r);
    if (!strcmp(what, "clipboard") && !strcmp(r->method, "GET")) return clipboard_get(c, r);
    if (!strcmp(what, "clipboard") && !strcmp(r->method, "PUT")) return clipboard_put(c, r);
    if (body_discard(c, r) != 0) return -1;
    return respond_empty(c, r, 404, "Not Found");
}

/* ---- requests ---- */

static int header_is(const char *line, const char *name, const char **value) {
    size_t n = strlen(name);
    if (strncasecmp(line, name, n) != 0 || line[n] != ':') return 0;
    const char *v = line + n + 1;
    while (*v == ' ' || *v == '\t') v++;
    *value = v;
    return 1;
}

/* 1 with a request, 0 when the client is done, -1 on a malformed one. */
static int read_request(Conn *c, Request *r) {
    static __thread char head[HEAD_MAX];
    size_t n = 0;
    for (;;) {
        char ch;
        ssize_t got = conn_read(c, &ch, 1);
        if (got <= 0) return n ? -1 : 0;
        if (n + 1 >= sizeof head) return -1;
        head[n++] = ch;
        if (n >= 4 && !memcmp(head + n - 4, "\r\n\r\n", 4)) break;
        if (n == 2 && !memcmp(head, "\r\n", 2)) n = 0; /* blank lines between requests */
    }
    head[n] = 0;
    memset(r, 0, sizeof *r);
    r->range_from = r->range_to = -1;
    r->overwrite = 1;
    r->depth = 1;
    char *line = head, *eol = strstr(line, "\r\n");
    *eol = 0;
    char version[16];
    if (sscanf(line, "%15s %32767s %15s", r->method, r->target, version) != 3) return -1;
    char *query = strchr(r->target, '?');
    if (query) {
        *query++ = 0;
        snprintf(r->query, sizeof r->query, "%s", query);
    }
    /* A client may send the whole URL. */
    if (!strncasecmp(r->target, "http://", 7)) {
        char *p = strchr(r->target + 7, '/');
        memmove(r->target, p ? p : "/", strlen(p ? p : "/") + 1);
    }
    if (decode_path(r->target, r->path, sizeof r->path) != 0) return -1;
    if (!strcmp(version, "HTTP/1.0")) r->close = 1;
    for (line = eol + 2; *line; line = eol + 2) {
        eol = strstr(line, "\r\n");
        if (!eol) break;
        *eol = 0;
        const char *v;
        if (header_is(line, "Content-Length", &v)) r->length = strtoll(v, NULL, 10);
        else if (header_is(line, "Transfer-Encoding", &v)) r->chunked = strcasestr(v, "chunked") != NULL;
        else if (header_is(line, "Expect", &v)) r->expect_continue = strcasestr(v, "100-continue") != NULL;
        else if (header_is(line, "Connection", &v)) r->close = strcasestr(v, "close") != NULL || r->close;
        else if (header_is(line, "Depth", &v)) r->depth = v[0] == '0' ? 0 : 1;
        else if (header_is(line, "Overwrite", &v)) r->overwrite = v[0] != 'F' && v[0] != 'f';
        else if (header_is(line, "If", &v)) snprintf(r->if_header, sizeof r->if_header, "%s", v);
        else if (header_is(line, "Destination", &v)) {
            const char *p = v;
            if (!strncasecmp(p, "http://", 7) || !strncasecmp(p, "https://", 8)) {
                p = strchr(strstr(p, "//") + 2, '/');
                if (!p) p = "/";
            }
            if (decode_path(p, r->destination, sizeof r->destination) != 0) r->destination[0] = 0;
        } else if (header_is(line, "Range", &v) && !strncasecmp(v, "bytes=", 6)) {
            long long a = -1, b = -1;
            const char *s = v + 6;
            if (*s == '-') b = strtoll(s + 1, NULL, 10);
            else {
                char *end;
                a = strtoll(s, &end, 10);
                if (*end == '-' && end[1]) b = strtoll(end + 1, NULL, 10);
            }
            r->range_from = a, r->range_to = b;
        }
    }
    return 1;
}

static int handle(Conn *c, Request *r) {
    if (!strncmp(r->path, "/.trilith/", 10)) return serve_trilith(c, r);
    const char *m = r->method;
    if (!strcmp(m, "OPTIONS")) {
        if (body_discard(c, r) != 0) return -1;
        return respond(c, r, 200, "OK",
                       "DAV: 1, 2\r\nMS-Author-Via: DAV\r\nAllow: OPTIONS, GET, HEAD, PUT, DELETE, MKCOL, PROPFIND, PROPPATCH, MOVE, COPY, LOCK, UNLOCK\r\n", NULL, 0);
    }
    if (!strcmp(m, "PROPFIND")) return do_propfind(c, r);
    if (!strcmp(m, "PROPPATCH")) return do_proppatch(c, r);
    if (!strcmp(m, "GET") || !strcmp(m, "HEAD")) return do_get(c, r);
    if (!strcmp(m, "PUT")) return do_put(c, r);
    if (!strcmp(m, "DELETE")) return do_delete(c, r);
    if (!strcmp(m, "MKCOL")) return do_mkcol(c, r);
    if (!strcmp(m, "MOVE")) return do_move_copy(c, r, 1);
    if (!strcmp(m, "COPY")) return do_move_copy(c, r, 0);
    if (!strcmp(m, "LOCK")) return do_lock(c, r);
    if (!strcmp(m, "UNLOCK")) {
        if (body_discard(c, r) != 0) return -1;
        return respond_empty(c, r, 204, "No Content");
    }
    if (body_discard(c, r) != 0) return -1;
    return respond_empty(c, r, 405, "Method Not Allowed");
}

static void *connection(void *arg) {
    Conn *c = arg;
    Request *r = malloc(sizeof *r);
    if (!r) {
        close(c->fd);
        free(c);
        return NULL;
    }
    for (;;) {
        int got = read_request(c, r);
        if (got <= 0) {
            if (got < 0) {
                memset(r, 0, sizeof *r);
                strcpy(r->method, "GET");
                r->close = 1;
                respond_empty(c, r, 400, "Bad Request");
            }
            break;
        }
        if (getenv("HV_SHARE_LOG")) fprintf(stderr, "share: %s %s\n", r->method, r->path);
        if (handle(c, r) != 0 || r->close) break;
    }
    close(c->fd);
    free(r);
    free(c);
    return NULL;
}

static void *listener(void *arg) {
    int server = (int)(intptr_t)arg;
    for (;;) {
        int fd = accept(server, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR || errno == ECONNABORTED) continue;
            usleep(100000);
            continue;
        }
        int on = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
        Conn *c = calloc(1, sizeof *c);
        if (!c) {
            close(fd);
            continue;
        }
        c->fd = fd;
        pthread_t t;
        pthread_attr_t a;
        pthread_attr_init(&a);
        pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&t, &a, connection, c) != 0) {
            close(fd);
            free(c);
        }
        pthread_attr_destroy(&a);
    }
    return NULL;
}

int hv_share_start(const char *folder, const char *socket_path, const char *agent) {
    static int started;
    if (started) return 0;
    if (!realpath(folder, root)) return -1;
    if (agent) snprintf(agent_path, sizeof agent_path, "%s", agent);
    struct sockaddr_un addr = {.sun_family = AF_UNIX};
    if (strlen(socket_path) >= sizeof addr.sun_path) {
        fprintf(stderr, "trilithvm: share: socket path too long: %s\n", socket_path);
        return -1;
    }
    strcpy(addr.sun_path, socket_path);
    unlink(socket_path);
    int server = socket(AF_UNIX, SOCK_STREAM, 0);
    if (server < 0 || bind(server, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(server, 16) != 0) {
        fprintf(stderr, "trilithvm: share: %s: %s\n", socket_path, strerror(errno));
        if (server >= 0) close(server);
        return -1;
    }
    chmod(socket_path, 0600);
    pthread_t t;
    pthread_create(&t, NULL, listener, (void *)(intptr_t)server);
    pthread_detach(t);
    started = 1;
    return 0;
}

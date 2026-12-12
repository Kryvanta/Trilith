#include <fcntl.h>
#include <errno.h>
#include "../core/machine.h"
#include "disk.h"

#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DISK_IO_CHUNK (128u << 20)

int hv_disk_open(HvDisk *d, const char *path, uint64_t offset, int readonly) {
    d->wfd = -1;
    d->fd = open(path, readonly ? O_RDONLY : O_RDWR);
    if (d->fd < 0) return -1;
    struct stat st;
    if (fstat(d->fd, &st) != 0 || (uint64_t)st.st_size < offset) {
        close(d->fd);
        d->fd = -1;
        return -1;
    }
    d->offset = offset;
    d->size = (uint64_t)st.st_size - offset;
    d->readonly = readonly;
    d->no_punch = 0;
    /* HV_WRITE_CACHE=0: writes skip the host's cache (F_NOCACHE), so a long run of them cannot pile up
       gigabytes of dirty pages; reads stay cached, and the kernel keeps the two coherent. Off by default:
       on the Mac bench big writes took 2-3x as long that way (2 GB + sync 4-6 s -> 9-17 s) and everyday
       work was no faster. The phone's installer turns it on for the restore, which writes ~15 GB at once. */
    const char *wc = getenv("HV_WRITE_CACHE");
    if (!readonly && wc && !atoi(wc)) {
        d->wfd = open(path, O_RDWR);
        if (d->wfd >= 0 && fcntl(d->wfd, F_NOCACHE, 1) == -1) {
            close(d->wfd);
            d->wfd = -1;
        }
    }
    return 0;
}

void hv_disk_close(HvDisk *d) {
    if (d->fd >= 0) close(d->fd);
    if (d->wfd >= 0) close(d->wfd);
    d->fd = d->wfd = -1;
}

int hv_disk_read(HvDisk *d, uint64_t off, void *buf, uint64_t len) {
    if (off > d->size || len > d->size - off) return -1;
    uint8_t *p = buf;
    while (len) {
        size_t count = len > DISK_IO_CHUNK ? DISK_IO_CHUNK : (size_t)len;
        ssize_t n = pread(d->fd, p, count, (off_t)(d->offset + off));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        off += (uint64_t)n;
        len -= (uint64_t)n;
    }
    return 0;
}

static int is_all_zero(const uint8_t *buf, size_t len) {
    size_t i = 0;
    if (len >= sizeof(uint64_t)) {
        uint64_t first;
        memcpy(&first, buf, sizeof first);
        if (first != 0) return 0;
        i = sizeof(uint64_t);
    }
    for (; i + 4 * sizeof(uint64_t) <= len; i += 4 * sizeof(uint64_t)) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, buf + i, sizeof w0);
        memcpy(&w1, buf + i + sizeof(uint64_t), sizeof w1);
        memcpy(&w2, buf + i + 2 * sizeof(uint64_t), sizeof w2);
        memcpy(&w3, buf + i + 3 * sizeof(uint64_t), sizeof w3);
        if ((w0 | w1 | w2 | w3) != 0) return 0;
    }
    for (; i + sizeof(uint64_t) <= len; i += sizeof(uint64_t)) {
        uint64_t w;
        memcpy(&w, buf + i, sizeof w);
        if (w != 0) return 0;
    }
    for (; i < len; i++) {
        if (buf[i] != 0) return 0;
    }
    return 1;
}

int hv_disk_write(HvDisk *d, uint64_t off, const void *buf, uint64_t len) {
    if (d->readonly || off > d->size || len > d->size - off) return -1;
    const uint8_t *p = buf;
    int fd = d->wfd >= 0 ? d->wfd : d->fd;
    while (len) {
        size_t count = len > DISK_IO_CHUNK ? DISK_IO_CHUNK : (size_t)len;
#ifdef F_PUNCHHOLE
        uint64_t file_off = d->offset + off;
        if (!__atomic_load_n(&d->no_punch, __ATOMIC_RELAXED) && count >= 4096 &&
            (file_off & 4095u) == 0 && (count & 4095u) == 0 && is_all_zero(p, count)) {
            struct fpunchhole ph = {.fp_flags = 0, .reserved = 0, .fp_offset = (off_t)file_off, .fp_length = (off_t)count};
            if (fcntl(fd, F_PUNCHHOLE, &ph) == 0) {
                p += count;
                off += (uint64_t)count;
                len -= (uint64_t)count;
                continue;
            }
            if (errno == EOPNOTSUPP || errno == ENOSYS || errno == ENOTTY || errno == EINVAL) {
                __atomic_store_n(&d->no_punch, 1, __ATOMIC_RELAXED);
            }
        }
#endif
        ssize_t n = pwrite(fd, p, count, (off_t)(d->offset + off));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        off += (uint64_t)n;
        len -= (uint64_t)n;
    }
    return 0;
}

/* HV_FLUSH: 0 fsync; 1 nothing here, what was written is safe in the host's cache as long as the
   host runs; 2 fcntl(F_BARRIERFSYNC). */
int hv_disk_flush(HvDisk *d) {
    if (d->readonly) return 0;
    switch (hv_knob[HV_K_FLUSH]) {
    case 1: return 0;
    case 2: return fcntl(d->fd, F_BARRIERFSYNC) == -1 ? -1 : 0;
    default:
#ifdef __ANDROID__
        return fdatasync(d->fd);
#else
        return fsync(d->fd);
#endif
    }
}

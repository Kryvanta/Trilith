/* Trilith: the out-of-line half of trilith_compat.h.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#include "trilith_compat.h"

#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "CommonCrypto/CommonCryptor.h"
#include "CommonCrypto/CommonDigest.h"
#include "mbedtls/aes.h"
#include "mbedtls/sha256.h"

/* Time: the Arm generic timer at 24 MHz
   Phones run the counter at 19.2 MHz, 24 MHz, 25 MHz or (Armv9.6 / FEAT_ECV) 1 GHz. The engine's guest is told
   24 MHz, so ticks are rescaled; 24 MHz phones take the fast path. */
static uint64_t counter_freq;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v)::"memory");
    return v;
}

uint64_t trilith_absolute_time(void) {
    uint64_t f = __atomic_load_n(&counter_freq, __ATOMIC_RELAXED);
    if (!f) {
        __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
        if (!f) f = 24000000;
        __atomic_store_n(&counter_freq, f, __ATOMIC_RELAXED);
    }
    uint64_t t = read_cntvct();
    switch (f) {
    case 24000000u:
        return t;
    case 19200000u:
        if (t <= UINT64_MAX - (t >> 2)) return t + (t >> 2);
        break;
    case 13000000u:
        if (t <= UINT64_MAX / 24u) return (t * 24u) / 13u;
        break;
    case 25000000u:
        if (t <= UINT64_MAX / 24u) return (t * 24u) / 25u;
        break;
    case 26000000u:
        if (t <= UINT64_MAX / 12u) return (t * 12u) / 13u;
        break;
    case 1000000000u:
        if (t <= UINT64_MAX / 3u) return (t * 3u) / 125u;
        break;
    default:
        break;
    }
    return (uint64_t)(((unsigned __int128)t * 24000000u) / f);
}

uint64_t trilith_counter_freq(void) {
    (void)trilith_absolute_time();
    return counter_freq;
}

/* Darwin's commpage, the two words the translator reads
   core/translate.c inlines guest counter reads the way libsystem does: it reads the timebase type
   (0xfffffc090: 0 = ask the kernel, 1 = ISB + CNTVCT_EL0, 2 = CNTVCTSS_EL0, else Apple's ACNTVCT) once
   at translation, and the generated code adds the offset at 0xfffffc088 to every read. Linux has no
   page there, so the first counter read crashed. This maps one at the same address:
   - a 24 MHz counter: type 1, offset 0, so guest reads stay inline and match mach_absolute_time above;
   - any other frequency: type 0, so every read goes through the engine's helper (hv_counter), which rescales.
   The address is in the user range of every Android kernel (39-bit VA and up). */
#define COMMPAGE_BASE 0xfffffc000ull
#define COMMPAGE_TIMEBASE_OFFSET 0xfffffc088ull
#define COMMPAGE_TIMEBASE_TYPE 0xfffffc090ull
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

int trilith_commpage_type = -1; /* what the translator will see; -1: no page */

__attribute__((constructor)) static void trilith_commpage(void) {
    size_t len = (size_t)sysconf(_SC_PAGESIZE);
    if (len < 4096) len = 4096;
    uintptr_t base = (uintptr_t)(COMMPAGE_TIMEBASE_TYPE & ~(uint64_t)(len - 1));
    void *p = mmap((void *)base, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED || (uintptr_t)p != base) {
        if (p != MAP_FAILED) munmap(p, len);
        return; /* the translator will fault on its first counter read; trilith_commpage_type says why */
    }
    /* TRILITH_COUNTER_HELPER=1 forces the helper path, to test it where the counter is 24 MHz. */
    const char *force = getenv("TRILITH_COUNTER_HELPER");
    int type = trilith_counter_freq() == 24000000 && !(force && *force == '1') ? 1 : 0;
    *(volatile uint64_t *)(uintptr_t)COMMPAGE_TIMEBASE_OFFSET = 0;
    *(volatile uint8_t *)(uintptr_t)COMMPAGE_TIMEBASE_TYPE = (uint8_t)type;
    mprotect(p, len, PROT_READ);
    trilith_commpage_type = type;
}

/* __ulock on futexes
   the engine uses UL_COMPARE_AND_WAIT (operation 1) on a 32-bit word, with ULF_WAKE_ALL (0x100) on wake and
   ULF_NO_ERRNO (0x1000000) everywhere. timeout_us 0 means forever. */
#define UL_WAKE_ALL 0x100u
#define UL_NO_ERRNO 0x1000000u

int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout_us) {
    struct timespec ts, *tp = NULL;
    if (timeout_us) {
        ts.tv_sec = timeout_us / 1000000u;
        ts.tv_nsec = (long)(timeout_us % 1000000u) * 1000;
        tp = &ts;
    }
    long r = syscall(SYS_futex, addr, FUTEX_WAIT_PRIVATE, (uint32_t)value, tp, NULL, 0);
    if (r < 0) return (operation & UL_NO_ERRNO) ? -errno : -1;
    return 0;
}

int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value) {
    (void)wake_value;
    long r = syscall(SYS_futex, addr, FUTEX_WAKE_PRIVATE, (operation & UL_WAKE_ALL) ? INT_MAX : 1, NULL, NULL, 0);
    if (r < 0) return (operation & UL_NO_ERRNO) ? -errno : -1;
    return 0;
}

/* CommonCrypto on Mbed TLS */
unsigned char *CC_SHA256(const void *data, CC_LONG len, unsigned char *md) {
    mbedtls_sha256((const unsigned char *)data, len, md, 0);
    return md;
}

CCCryptorStatus CCCrypt(CCOperation op, CCAlgorithm alg, CCOptions options, const void *key, size_t keyLength,
                        const void *iv, const void *dataIn, size_t dataInLength, void *dataOut, size_t dataOutAvailable,
                        size_t *dataOutMoved) {
    if (alg != kCCAlgorithmAES || (options & kCCOptionPKCS7Padding)) return kCCUnimplemented;
    if (dataInLength % 16 || dataOutAvailable < dataInLength) return kCCParamError;
    mbedtls_aes_context ctx;
    mbedtls_aes_init(&ctx);
    int r = op == kCCEncrypt ? mbedtls_aes_setkey_enc(&ctx, key, (unsigned)keyLength * 8)
                             : mbedtls_aes_setkey_dec(&ctx, key, (unsigned)keyLength * 8);
    int mode = op == kCCEncrypt ? MBEDTLS_AES_ENCRYPT : MBEDTLS_AES_DECRYPT;
    if (!r && (options & kCCOptionECBMode)) {
        for (size_t i = 0; !r && i < dataInLength; i += 16)
            r = mbedtls_aes_crypt_ecb(&ctx, mode, (const unsigned char *)dataIn + i, (unsigned char *)dataOut + i);
    } else if (!r) {
        unsigned char ivc[16] = {0};
        if (iv) memcpy(ivc, iv, 16);
        r = mbedtls_aes_crypt_cbc(&ctx, mode, dataInLength, ivc, dataIn, dataOut);
    }
    mbedtls_aes_free(&ctx);
    if (r) return kCCParamError;
    if (dataOutMoved) *dataOutMoved = dataInLength;
    return kCCSuccess;
}

/* fcntl's Darwin commands (trilith_force.h) */
#include <linux/falloc.h>
#include <stdarg.h>
#undef fcntl
#include "trilith_force.h"
#undef fcntl

int trilith_fcntl(int fd, int cmd, ...) {
    va_list ap;
    va_start(ap, cmd);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    switch (cmd) {
    case F_NOCACHE: errno = ENOTSUP; return -1;
    case F_BARRIERFSYNC: return fdatasync(fd);
    case F_PUNCHHOLE: {
        const struct fpunchhole *ph = arg;
        return fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, ph->fp_offset, ph->fp_length);
    }
    default: return fcntl(fd, cmd, arg);
    }
}

/* task_threads: the entries of /proc/self/task */
#include <dirent.h>
#include <stdio.h>
#include <sys/stat.h>

#include "copyfile.h"
#include "removefile.h"

kern_return_t task_threads(mach_port_t task, thread_act_array_t *list, mach_msg_type_number_t *count) {
    (void)task;
    DIR *d = opendir("/proc/self/task");
    if (!d) return KERN_FAILURE;
    unsigned n = 0;
    for (struct dirent *e; (e = readdir(d));)
        if (e->d_name[0] != '.') n++;
    closedir(d);
    void *p = mmap(NULL, n ? n * sizeof(thread_t) : 1, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return KERN_FAILURE;
    *list = p;
    *count = n;
    return KERN_SUCCESS;
}

/* removefile(3) and copyfile(3) for engine/host/share.c */
static int remove_recursive(const char *path, int depth) {
    if (depth > 64) {
        errno = ELOOP;
        return -1;
    }
    struct stat st;
    if (lstat(path, &st) != 0) return -1;
    if (!S_ISDIR(st.st_mode)) return unlink(path);
    DIR *d = opendir(path);
    if (!d) return -1;
    struct dirent *e;
    int rc = 0;
    while (rc == 0 && (e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char child[PATH_MAX];
        int n = snprintf(child, sizeof child, "%s/%s", path, e->d_name);
        if (n < 0 || (size_t)n >= sizeof child) {
            errno = ENAMETOOLONG;
            rc = -1;
            break;
        }
        rc = remove_recursive(child, depth + 1);
    }
    closedir(d);
    if (rc != 0) return -1;
    return rmdir(path);
}

int removefile(const char *path, removefile_state_t state, removefile_flags_t flags) {
    (void)state;
    if (!path) {
        errno = EINVAL;
        return -1;
    }
    if (flags & REMOVEFILE_RECURSIVE) return remove_recursive(path, 0);
    struct stat st;
    if (lstat(path, &st) != 0) return -1;
    return S_ISDIR(st.st_mode) ? rmdir(path) : unlink(path);
}

static int copy_single_file(const char *from, const char *to, const struct stat *st) {
    int in_fd = open(from, O_RDONLY);
    if (in_fd < 0) return -1;
    mode_t mode = st->st_mode & 0777;
    int out_fd = open(to, O_WRONLY | O_CREAT | O_TRUNC, mode ? mode : 0644);
    if (out_fd < 0) {
        close(in_fd);
        return -1;
    }
    char buf[65536];
    int rc = 0;
    for (;;) {
        ssize_t n = read(in_fd, buf, sizeof buf);
        if (n < 0) {
            if (errno == EINTR) continue;
            rc = -1;
            break;
        }
        if (n == 0) break;
        ssize_t off = 0;
        while (off < n) {
            ssize_t w = write(out_fd, buf + off, (size_t)(n - off));
            if (w < 0) {
                if (errno == EINTR) continue;
                rc = -1;
                break;
            }
            off += w;
        }
        if (rc != 0) break;
    }
    if (close(out_fd) != 0) rc = -1;
    close(in_fd);
    return rc;
}

static int copy_recursive(const char *from, const char *to, copyfile_flags_t flags, int depth) {
    if (depth > 64) {
        errno = ELOOP;
        return -1;
    }
    struct stat st;
    if (lstat(from, &st) != 0) return -1;
    if (S_ISLNK(st.st_mode)) {
        char target[PATH_MAX];
        ssize_t len = readlink(from, target, sizeof target - 1);
        if (len < 0) return -1;
        target[len] = 0;
        unlink(to);
        return symlink(target, to);
    }
    if (!S_ISDIR(st.st_mode)) return copy_single_file(from, to, &st);
    if (!(flags & COPYFILE_RECURSIVE)) {
        errno = EISDIR;
        return -1;
    }
    mode_t mode = st.st_mode & 0777;
    if (mkdir(to, mode ? mode : 0755) != 0 && errno != EEXIST) return -1;
    DIR *d = opendir(from);
    if (!d) return -1;
    struct dirent *e;
    int rc = 0;
    while (rc == 0 && (e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char src_child[PATH_MAX], dst_child[PATH_MAX];
        int sn = snprintf(src_child, sizeof src_child, "%s/%s", from, e->d_name);
        int dn = snprintf(dst_child, sizeof dst_child, "%s/%s", to, e->d_name);
        if (sn < 0 || (size_t)sn >= sizeof src_child || dn < 0 || (size_t)dn >= sizeof dst_child) {
            errno = ENAMETOOLONG;
            rc = -1;
            break;
        }
        rc = copy_recursive(src_child, dst_child, flags, depth + 1);
    }
    closedir(d);
    return rc;
}

int copyfile(const char *from, const char *to, copyfile_state_t state, copyfile_flags_t flags) {
    (void)state;
    if (!from || !to) {
        errno = EINVAL;
        return -1;
    }
    return copy_recursive(from, to, flags, 0);
}

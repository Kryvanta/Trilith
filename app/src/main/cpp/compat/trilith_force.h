/* Trilith: included before every the engine source file (-include), for the Darwin calls that
 * sit in headers the engine shares with Linux (<fcntl.h>, <sys/mman.h>, <pthread.h>), so no shim header
 * can stand in for them.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef TRILITH_FORCE_H
#define TRILITH_FORCE_H
#ifndef __ASSEMBLER__

#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/vfs.h>
#include <time.h>

/* fcntl's Darwin-only commands (values outside Linux's range):
   F_PUNCHHOLE -> fallocate(PUNCH_HOLE | KEEP_SIZE), F_BARRIERFSYNC -> fdatasync,
   F_NOCACHE -> refused, so the engine keeps using the cached descriptor. */
#define F_NOCACHE 0x4801
#define F_PUNCHHOLE 0x4802
#define F_BARRIERFSYNC 0x4803
struct fpunchhole {
    unsigned int fp_flags, reserved;
    off_t fp_offset, fp_length;
};
int trilith_fcntl(int fd, int cmd, ...);
#define fcntl(...) trilith_fcntl(__VA_ARGS__)

/* Giving pages back (the balloon): Linux drops anonymous pages at once with MADV_DONTNEED and they read as
   zero afterwards, which is what the guest expects of a page it gave up; taking them back needs nothing. */
#define MADV_FREE_REUSABLE MADV_DONTNEED
#define MADV_FREE_REUSE MADV_NORMAL

/* Darwin's relative timed wait, on bionic's absolute one. */
static inline int pthread_cond_timedwait_relative_np(pthread_cond_t *cv, pthread_mutex_t *mu, const struct timespec *rel) {
    struct timespec abs;
    clock_gettime(CLOCK_REALTIME, &abs);
    abs.tv_sec += rel->tv_sec;
    abs.tv_nsec += rel->tv_nsec;
    if (abs.tv_nsec >= 1000000000L) abs.tv_sec++, abs.tv_nsec -= 1000000000L;
    return pthread_cond_timedwait(cv, mu, &abs);
}

/* struct stat's Darwin name for timestamps. */
#define st_mtimespec st_mtim
#define st_atimespec st_atim
#define st_ctimespec st_ctim
#define st_birthtimespec st_ctim

/* Linux/Android ignores SO_NOSIGPIPE; process-wide SIGPIPE is ignored in JNI startup. */
#ifndef SO_NOSIGPIPE
#define SO_NOSIGPIPE 0
#endif

/* mincore: Darwin also reports pages that were paged out; Linux only says "resident", so a guest page
   Android has moved to zram would look untouched and the snapshot would leave it out. The engine then reads
   every page (and still skips the zero ones), which is slower but loses nothing. */
#include <errno.h>
#define MINCORE_INCORE 0x1
#define MINCORE_PAGED_OUT 0x20
static inline int trilith_no_mincore(void *addr, size_t len, char *vec) {
    (void)addr, (void)len, (void)vec;
    errno = ENOSYS;
    return -1;
}
#define mincore(addr, len, vec) trilith_no_mincore((addr), (len), (vec))

#endif
#endif

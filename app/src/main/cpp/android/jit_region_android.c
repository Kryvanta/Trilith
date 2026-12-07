/* Trilith: the JIT region (host/jit_region.h) on Android memfd.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * Based on the engine's host/jit_region.c.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * Android lets an app make executable memory itself (untrusted_app may execmem: it is how
 * WebView's V8 and ART's own JIT work), so no debugger is needed. Two shapes, like iOS's:
 *  - split (default): one memfd mapped twice, R-X where code runs and RW- where it is written,
 *    the same shape as the engine's iOS build (rw_diff != 0). Nothing is ever writable and executable
 *    at one address.
 *  - rwx (TRILITH_JIT_RWX=1, or when memfd is refused): one anonymous RWX mapping, rw_diff 0.
 */
#include "jit_region.h"

#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

void trilith_pin_big_cores(void) {
    /* Let Android balance sustained VM work across cores as the phone warms up.
       Pinning remains available for short performance experiments. */
    const char *pin = getenv("TRILITH_PIN_BIG_CORES");
    if (!pin || *pin != '1') return;
    int cap[64], max = 0, n = 0;
    for (; n < 64; n++) {
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", n);
        FILE *f = fopen(path, "r");
        if (!f) break;
        if (fscanf(f, "%d", &cap[n]) != 1) cap[n] = 0;
        fclose(f);
        if (cap[n] > max) max = cap[n];
    }
    if (!n || !max) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    int big = 0;
    for (int i = 0; i < n; i++)
        if (cap[i] * 2 >= max) {
            CPU_SET(i, &set);
            big++;
        }
    if (big && big < n) sched_setaffinity(0, sizeof set, &set);
}

#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 1u
#endif

int trilith_jit_mode; /* 0 none yet, 1 split (memfd), 2 rwx */

static int open_split(HvJitRegion *region, size_t bytes) {
    int fd = (int)syscall(__NR_memfd_create, "trilith-jit", MFD_CLOEXEC);
    if (fd < 0) return -1;
    if (ftruncate(fd, (off_t)bytes) != 0) {
        close(fd);
        return -1;
    }
    void *rx = mmap(NULL, bytes, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
    void *rw = rx == MAP_FAILED ? MAP_FAILED : mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (rx == MAP_FAILED || rw == MAP_FAILED) {
        if (rx != MAP_FAILED) munmap(rx, bytes);
        return -1;
    }
    if (hv_jit_region_attach(region, rx, rw, bytes) != 0) {
        munmap(rw, bytes);
        munmap(rx, bytes);
        return -1;
    }
    region->owned = 1;
    trilith_jit_mode = 1;
    return 0;
}

static int open_rwx(HvJitRegion *region, size_t bytes) {
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return -1;
    memset(region, 0, sizeof *region);
    region->base = p;
    region->capacity = bytes / sizeof(uint32_t);
    region->owned = 1;
    trilith_jit_mode = 2;
    return 0;
}

int hv_jit_region_open(HvJitRegion *region, size_t bytes) {
    memset(region, 0, sizeof *region);
    const char *rwx = getenv("TRILITH_JIT_RWX");
    if (!(rwx && *rwx == '1') && open_split(region, bytes) == 0) return 0;
    return open_rwx(region, bytes);
}

int hv_jit_region_attach(HvJitRegion *region, void *rx, void *rw, size_t bytes) {
    memset(region, 0, sizeof *region);
    if (!rx || !rw || bytes < 4096) return -1;
    region->base = rx;
    region->rw_diff = (intptr_t)((uint8_t *)rw - (uint8_t *)rx);
    region->capacity = bytes / sizeof(uint32_t);
    return 0;
}

void hv_jit_region_close(HvJitRegion *region) {
    if (region->owned && region->base) {
        size_t bytes = region->capacity * sizeof(uint32_t);
        if (region->rw_diff) munmap((uint8_t *)region->base + region->rw_diff, bytes);
        munmap(region->base, bytes);
    }
    memset(region, 0, sizeof *region);
}

void hv_jit_write(HvJitRegion *region, uint32_t *start, const void *src, size_t bytes) {
    /* A single word is stored atomically: another CPU may be running the branch being rewritten. */
    if (bytes == 4) {
        uint32_t word;
        memcpy(&word, src, 4);
        __atomic_store_n((uint32_t *)((uint8_t *)start + region->rw_diff), word, __ATOMIC_RELEASE);
        return;
    }
    memcpy((uint8_t *)start + region->rw_diff, src, bytes);
}

/* The data cache is cleaned at the writable alias and the instruction cache invalidated at the
   executable address: with two mappings, cleaning only one VA is not enough on a VIPT D-cache. */
static void clean_lines(const HvJitRegion *region, uint32_t *start, size_t words) {
    if (!start || !words) return;
    uintptr_t a = ((uintptr_t)start + (uintptr_t)region->rw_diff) & ~(uintptr_t)63;
    uintptr_t end = (uintptr_t)(start + words) + (uintptr_t)region->rw_diff;
    for (; a < end; a += 64) __asm__ volatile("dc cvau, %0" ::"r"(a) : "memory");
}

static void ic_lines(uint32_t *start, size_t words) {
    if (!start || !words) return;
    uintptr_t a = (uintptr_t)start & ~(uintptr_t)63, end = (uintptr_t)(start + words);
    for (; a < end; a += 64) __asm__ volatile("ic ivau, %0" ::"r"(a) : "memory");
}

void hv_jit_finish(HvJitRegion *region, uint32_t *start, size_t words) {
    hv_jit_finish2(region, start, words, NULL, 0);
}

void hv_jit_finish2(HvJitRegion *region, uint32_t *a, size_t na, uint32_t *b, size_t nb) {
    clean_lines(region, a, na);
    clean_lines(region, b, nb);
    __asm__ volatile("dsb ish" ::: "memory");
    ic_lines(a, na);
    ic_lines(b, nb);
    __asm__ volatile("dsb ish\n\tisb" ::: "memory");
}

void hv_jit_finish_branch(HvJitRegion *region, uint32_t *word) {
    uintptr_t w = (uintptr_t)word & ~(uintptr_t)63;
    __asm__ volatile("dc cvau, %0\n\tdsb ish\n\tic ivau, %1" ::"r"(w + (uintptr_t)region->rw_diff), "r"(w) : "memory");
}

uint32_t *hv_jit_reserve(HvJitRegion *region, size_t words) {
    words = (words + 1) & ~(size_t)1;
    size_t at = __atomic_fetch_add(&region->used, words, __ATOMIC_RELAXED);
    size_t cap = region->limit && region->limit < region->capacity ? region->limit : region->capacity;
    if (at + words > cap) return NULL;
    return region->base + at;
}

void hv_jit_reset(HvJitRegion *region) {
    region->used = 0;
}

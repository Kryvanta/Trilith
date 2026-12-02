/* Trilith: what native/trilith-vm.c asks of the JIT layer (trilith-ios-jit.h),
 * without a debugger: one memfd mapped twice, R-X and RW-, made once per launch.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "trilith-ios-jit.h"
#include "os/proc.h"

static TrilithDualMapping mapping;

TrilithDualMapping trilith_ios_jit_allocate(size_t bytes) {
    TrilithDualMapping m = {0};
    int fd = (int)syscall(__NR_memfd_create, "trilith-jit", 1u /* MFD_CLOEXEC */);
    if (fd < 0) return m;
    if (ftruncate(fd, (off_t)bytes) == 0) {
        void *rx = mmap(NULL, bytes, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
        void *rw = rx == MAP_FAILED ? MAP_FAILED : mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (rx != MAP_FAILED && rw != MAP_FAILED) {
            m.rx_addr = rx, m.rw_addr = rw, m.size = bytes;
        } else if (rx != MAP_FAILED) {
            munmap(rx, bytes);
        }
    }
    close(fd);
    return m;
}

void trilith_ios_jit_release(TrilithDualMapping *m) {
    if (!m || !m->size) return;
    munmap(m->rx_addr, m->size);
    munmap(m->rw_addr, m->size);
    memset(m, 0, sizeof *m);
}

bool trilith_ios_jit_prewarm(size_t bytes) {
    if (mapping.size >= bytes) return true;
    trilith_ios_jit_release(&mapping);
    mapping = trilith_ios_jit_allocate(bytes);
    if (!mapping.size) fprintf(stderr, "trilith: no %zu MB JIT region\n", bytes >> 20);
    return mapping.size != 0;
}
bool trilith_ios_jit_prewarm_self(size_t bytes) { return trilith_ios_jit_prewarm(bytes); }
TrilithDualMapping *trilith_ios_jit_get_mapping(void) { return mapping.size ? &mapping : NULL; }
bool trilith_ios_jit_is_available(void) { return true; }
bool trilith_ios_jit_mapjit_works(void) { return false; }
const char *trilith_ios_jit_self_route(void) { return "android-memfd"; }
void trilith_ios_jit_install_trap_handler(void) {}
void trilith_ios_jit_detach(void) {}
bool trilith_ios_jit_reserve_bottom(size_t end) { (void)end; return true; }
int trilith_ios_take_high_room(void **base, size_t *bytes) { (void)base, (void)bytes; return -1; }
void trilith_ios_jit_log_footprint(const char *tag) { (void)tag; }
size_t trilith_ios_available_memory(void) { return os_proc_available_memory(); }

/* host/prof_ios.c samples threads with Mach calls; not on Android yet. */
void hv_prof_ios_start(void) {}

/* ---- The guest's CPU threads on the phone's big cores ----
   Phones mix big and little cores (the Snapdragon 8 Gen 2: one X3, four A715/A710, three A510); a guest CPU
   on an A510 runs at about half the speed. The engine calls hv_prof_register on each thread that runs guest code
   (host/vm.c), so that is where the thread is pinned. TRILITH_ANY_CORE=1: no pinning. */
extern void (*hv_prof_register)(void);
extern void trilith_pin_big_cores(void);

__attribute__((constructor)) static void trilith_pinning(void) { hv_prof_register = trilith_pin_big_cores; }

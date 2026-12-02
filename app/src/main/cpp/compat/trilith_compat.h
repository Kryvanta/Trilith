/* Trilith: the Darwin pieces the engine's portable engine uses, on Linux/bionic.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * Every shim header in this folder (mach/mach.h, os/lock.h, ...) includes this one, so
 * The engine's sources compile unchanged. What is here:
 *  - mach_absolute_time: the Arm generic timer, scaled to the 24 MHz the engine assumes
 *    (Apple silicon's timebase; the guest's CNTFRQ is 24 MHz too).
 *  - thread_info / mach ports: report "unknown", which the engine's statistics already handle.
 *  - vm_allocate / vm_deallocate: mmap. Mach memory entries fail, so the engine falls back to
 *    plain RAM (the iOS "outside the footprint" trick has no Android equivalent).
 *  - os_unfair_lock: a small spin-then-yield lock.
 *  - __ulock_wait / __ulock_wake: futexes (trilith_compat.c).
 */
#ifndef TRILITH_COMPAT_H
#define TRILITH_COMPAT_H

#include <pthread.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Time ---- */
uint64_t trilith_absolute_time(void); /* 24 MHz ticks */
static inline uint64_t mach_absolute_time(void) { return trilith_absolute_time(); }
typedef struct { uint32_t numer, denom; } mach_timebase_info_data_t;
typedef mach_timebase_info_data_t *mach_timebase_info_t;
/* 24 MHz: 125/3 ns a tick, as on Apple silicon. */
static inline int mach_timebase_info(mach_timebase_info_t info) { info->numer = 125; info->denom = 3; return 0; }

/* ---- Mach types and results ---- */
typedef int kern_return_t;
typedef uint32_t mach_port_t;
typedef mach_port_t task_t;
typedef mach_port_t thread_t;
typedef uint32_t mach_msg_type_number_t;
typedef int vm_prot_t;
typedef unsigned vm_inherit_t;
typedef uintptr_t vm_address_t;
typedef uintptr_t vm_size_t;
typedef uint64_t memory_object_size_t;
typedef int boolean_t;
typedef int *thread_info_t;
#define KERN_SUCCESS 0
#define KERN_FAILURE 5
#define MACH_PORT_NULL 0u
#define TASK_NULL 0u
#define VM_FLAGS_ANYWHERE 1
#define VM_FLAGS_OVERWRITE 0x4000
#define VM_PROT_READ 1
#define VM_PROT_WRITE 2
#define VM_PROT_EXECUTE 4
#define VM_INHERIT_NONE 2u
#ifndef FALSE
#define FALSE 0
#endif
#ifndef TRUE
#define TRUE 1
#endif

static inline mach_port_t mach_task_self(void) { return 1; }
static inline mach_port_t mach_thread_self(void) { return 0; } /* 0: "no thread known" to the engine */
static inline kern_return_t mach_port_deallocate(mach_port_t task, mach_port_t name) { (void)task, (void)name; return KERN_SUCCESS; }
static inline const char *mach_error_string(kern_return_t kr) { return kr == KERN_SUCCESS ? "success" : "not on Android"; }

/* thread_info: only THREAD_BASIC_INFO is asked for; Android answers "unknown". */
typedef struct { int seconds, microseconds; } time_value_t;
typedef struct {
    time_value_t user_time, system_time;
    int cpu_usage, policy, run_state, flags, suspend_count, sleep_time;
} thread_basic_info_data_t;
#define THREAD_BASIC_INFO 3
#define THREAD_BASIC_INFO_COUNT ((mach_msg_type_number_t)(sizeof(thread_basic_info_data_t) / sizeof(int)))
#define TH_STATE_RUNNING 1
static inline kern_return_t thread_info(thread_t t, int flavor, thread_info_t out, mach_msg_type_number_t *cnt) {
    (void)t, (void)flavor, (void)out, (void)cnt;
    return KERN_FAILURE;
}

/* Thread and port lists (the engine's lifecycle test counts them for leaks): threads from /proc/self/task,
   and no ports, as Android has none. Lists are mmap'd, as vm_deallocate frees them. */
typedef thread_t *thread_act_array_t;
typedef mach_port_t *mach_port_name_array_t;
typedef uint32_t *mach_port_type_array_t;
#define MACH_PORT_TYPE_DEAD_NAME 0x100000u
kern_return_t task_threads(mach_port_t task, thread_act_array_t *list, mach_msg_type_number_t *count);
static inline kern_return_t mach_port_names(mach_port_t task, mach_port_name_array_t *names, mach_msg_type_number_t *n,
                                            mach_port_type_array_t *types, mach_msg_type_number_t *nt) {
    (void)task;
    *names = NULL, *types = NULL, *n = 0, *nt = 0;
    return KERN_SUCCESS;
}

/* ---- Virtual memory ---- */
static inline kern_return_t vm_allocate(mach_port_t task, vm_address_t *addr, vm_size_t size, int flags) {
    (void)task, (void)flags;
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return KERN_FAILURE;
    *addr = (vm_address_t)p;
    return KERN_SUCCESS;
}
static inline kern_return_t vm_deallocate(mach_port_t task, vm_address_t addr, vm_size_t size) {
    (void)task;
    if (!addr || !size) return KERN_SUCCESS;
    return munmap((void *)addr, size) == 0 ? KERN_SUCCESS : KERN_FAILURE;
}
static inline kern_return_t mach_make_memory_entry_64(mach_port_t task, memory_object_size_t *size, uint64_t offset, int perm,
                                                      mach_port_t *entry, mach_port_t parent) {
    (void)task, (void)size, (void)offset, (void)perm, (void)parent;
    *entry = MACH_PORT_NULL;
    return KERN_FAILURE;
}
static inline kern_return_t mach_memory_entry_ownership(mach_port_t entry, task_t owner, int tag, int flags) {
    (void)entry, (void)owner, (void)tag, (void)flags;
    return KERN_FAILURE;
}
static inline kern_return_t vm_map(mach_port_t task, vm_address_t *addr, vm_size_t size, vm_address_t mask, int flags,
                                   mach_port_t object, uint64_t offset, boolean_t copy, vm_prot_t cur, vm_prot_t max,
                                   vm_inherit_t inherit) {
    (void)task, (void)addr, (void)size, (void)mask, (void)flags, (void)object, (void)offset, (void)copy, (void)cur, (void)max,
        (void)inherit;
    return KERN_FAILURE;
}

/* ---- Instruction cache ---- */
static inline void sys_icache_invalidate(void *start, size_t len) {
    __builtin___clear_cache((char *)start, (char *)start + len);
}

/* ---- Locks and threads ---- */
typedef struct { uint32_t v; } os_unfair_lock;
#define OS_UNFAIR_LOCK_INIT ((os_unfair_lock){0})
static inline void os_unfair_lock_lock(os_unfair_lock *l) {
    for (unsigned spins = 0; __atomic_exchange_n(&l->v, 1, __ATOMIC_ACQUIRE); spins++)
        if (spins > 64) sched_yield();
}
static inline int os_unfair_lock_trylock(os_unfair_lock *l) { return !__atomic_exchange_n(&l->v, 1, __ATOMIC_ACQUIRE); }
static inline void os_unfair_lock_unlock(os_unfair_lock *l) { __atomic_store_n(&l->v, 0, __ATOMIC_RELEASE); }

typedef enum {
    QOS_CLASS_USER_INTERACTIVE = 0x21, QOS_CLASS_USER_INITIATED = 0x19, QOS_CLASS_DEFAULT = 0x15,
    QOS_CLASS_UTILITY = 0x11, QOS_CLASS_BACKGROUND = 0x09, QOS_CLASS_UNSPECIFIED = 0
} qos_class_t;
/* Later: setpriority() per thread, and pinning CPU threads to the big cores. */
static inline int pthread_set_qos_class_self_np(qos_class_t q, int rel) { (void)q, (void)rel; return 0; }

/* ---- Futex-backed ulock (trilith_compat.c) ---- */
int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout_us);
int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);

#ifdef __cplusplus
}
#endif

#endif

/* Trilith: the part of GCD (libdispatch) the engine's host code uses, on pthreads.
 * Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * Global queues run each item on a thread of its own (the engine sends them a few long jobs: snapshot
 * chunks, a delayed link change); serial queues have one worker thread and run items in order.
 * Blocks are copied with the runtime in blocks_runtime.c. */
#ifndef TRILITH_DISPATCH_SHIM_H
#define TRILITH_DISPATCH_SHIM_H
#include <stddef.h>
#include <stdint.h>
#include "trilith_compat.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct trilith_dispatch_queue *dispatch_queue_t;
typedef struct trilith_dispatch_group *dispatch_group_t;
typedef uint64_t dispatch_time_t;
typedef long dispatch_once_t;
typedef void (*dispatch_function_t)(void *);
typedef void (^dispatch_block_t)(void);
typedef struct trilith_dispatch_queue_attr *dispatch_queue_attr_t;

#define DISPATCH_TIME_NOW 0ull
#define DISPATCH_TIME_FOREVER (~0ull)
#define DISPATCH_QUEUE_SERIAL ((dispatch_queue_attr_t)0)
#define DISPATCH_QUEUE_CONCURRENT ((dispatch_queue_attr_t)1)
#ifndef NSEC_PER_SEC
#define NSEC_PER_SEC 1000000000ull
#define NSEC_PER_MSEC 1000000ull
#define USEC_PER_SEC 1000000ull
#define NSEC_PER_USEC 1000ull
#endif

dispatch_time_t dispatch_time(dispatch_time_t when, int64_t delta);
dispatch_queue_t dispatch_get_global_queue(long priority, unsigned long flags);
dispatch_queue_t dispatch_queue_create(const char *label, dispatch_queue_attr_t attr);
void dispatch_async_f(dispatch_queue_t q, void *ctx, dispatch_function_t fn);
void dispatch_sync_f(dispatch_queue_t q, void *ctx, dispatch_function_t fn);
void dispatch_after_f(dispatch_time_t when, dispatch_queue_t q, void *ctx, dispatch_function_t fn);
void dispatch_apply_f(size_t n, dispatch_queue_t q, void *ctx, void (*fn)(void *, size_t));
dispatch_group_t dispatch_group_create(void);
void dispatch_group_async_f(dispatch_group_t g, dispatch_queue_t q, void *ctx, dispatch_function_t fn);
long dispatch_group_wait(dispatch_group_t g, dispatch_time_t timeout);
void dispatch_once_f(dispatch_once_t *pred, void *ctx, dispatch_function_t fn);
void dispatch_release(void *object);

#if __BLOCKS__
void dispatch_async(dispatch_queue_t q, dispatch_block_t b);
void dispatch_sync(dispatch_queue_t q, dispatch_block_t b);
void dispatch_after(dispatch_time_t when, dispatch_queue_t q, dispatch_block_t b);
void dispatch_apply(size_t n, dispatch_queue_t q, void (^b)(size_t));
void dispatch_group_async(dispatch_group_t g, dispatch_queue_t q, dispatch_block_t b);
void dispatch_once(dispatch_once_t *pred, dispatch_block_t b);
#endif

#ifdef __cplusplus
}
#endif
#endif

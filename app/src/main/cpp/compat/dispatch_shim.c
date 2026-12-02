/* Trilith: GCD on pthreads (dispatch/dispatch.h).
 * Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later */
#include "dispatch/dispatch.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

void *_Block_copy(const void *);
void _Block_release(const void *);

typedef struct Item {
    struct Item *next;
    dispatch_function_t fn;
    void *ctx;
    dispatch_group_t group;
} Item;

struct trilith_dispatch_queue {
    int serial;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    Item *head, *tail;
    int started;
    pthread_t worker;
};

struct trilith_dispatch_group {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    long pending;
};

static struct trilith_dispatch_queue global_queue = {.serial = 0};

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * NSEC_PER_SEC + (uint64_t)ts.tv_nsec;
}

dispatch_time_t dispatch_time(dispatch_time_t when, int64_t delta) {
    if (when == DISPATCH_TIME_FOREVER) return when;
    uint64_t base = when == DISPATCH_TIME_NOW ? now_ns() : when;
    return delta < 0 && (uint64_t)-delta > base ? 1 : base + (uint64_t)delta;
}

dispatch_queue_t dispatch_get_global_queue(long priority, unsigned long flags) {
    (void)priority, (void)flags;
    return &global_queue;
}

static void group_leave(dispatch_group_t g) {
    if (!g) return;
    pthread_mutex_lock(&g->mu);
    if (--g->pending == 0) pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
}

static void *serial_worker(void *arg) {
    dispatch_queue_t q = arg;
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (!q->head) pthread_cond_wait(&q->cv, &q->mu);
        Item *it = q->head;
        q->head = it->next;
        if (!q->head) q->tail = NULL;
        pthread_mutex_unlock(&q->mu);
        it->fn(it->ctx);
        group_leave(it->group);
        free(it);
    }
    return NULL;
}

dispatch_queue_t dispatch_queue_create(const char *label, dispatch_queue_attr_t attr) {
    (void)label;
    if (attr == DISPATCH_QUEUE_CONCURRENT) return &global_queue;
    dispatch_queue_t q = calloc(1, sizeof *q);
    if (!q) return NULL;
    q->serial = 1;
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv, NULL);
    return q;
}

static void *one_shot(void *arg) {
    Item *it = arg;
    it->fn(it->ctx);
    group_leave(it->group);
    free(it);
    return NULL;
}

static void enqueue(dispatch_queue_t q, Item *it) {
    if (!q || !q->serial) {
        pthread_t t;
        pthread_attr_t a;
        pthread_attr_init(&a);
        pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&t, &a, one_shot, it) != 0) one_shot(it); /* no thread: run it here */
        pthread_attr_destroy(&a);
        return;
    }
    pthread_mutex_lock(&q->mu);
    if (!q->started) {
        q->started = pthread_create(&q->worker, NULL, serial_worker, q) == 0;
        if (q->started) pthread_detach(q->worker);
    }
    if (q->tail) q->tail->next = it;
    else q->head = it;
    q->tail = it;
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static Item *item(dispatch_function_t fn, void *ctx, dispatch_group_t g) {
    Item *it = calloc(1, sizeof *it);
    if (!it) abort();
    it->fn = fn, it->ctx = ctx, it->group = g;
    return it;
}

void dispatch_async_f(dispatch_queue_t q, void *ctx, dispatch_function_t fn) { enqueue(q, item(fn, ctx, NULL)); }

typedef struct {
    dispatch_function_t fn;
    void *ctx;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int done;
} SyncCall;

static void sync_trampoline(void *arg) {
    SyncCall *s = arg;
    s->fn(s->ctx);
    pthread_mutex_lock(&s->mu);
    s->done = 1;
    pthread_cond_signal(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

void dispatch_sync_f(dispatch_queue_t q, void *ctx, dispatch_function_t fn) {
    if (!q || !q->serial || (q->started && pthread_equal(q->worker, pthread_self()))) {
        fn(ctx);
        return;
    }
    SyncCall s = {.fn = fn, .ctx = ctx};
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.cv, NULL);
    enqueue(q, item(sync_trampoline, &s, NULL));
    pthread_mutex_lock(&s.mu);
    while (!s.done) pthread_cond_wait(&s.cv, &s.mu);
    pthread_mutex_unlock(&s.mu);
    pthread_mutex_destroy(&s.mu);
    pthread_cond_destroy(&s.cv);
}

typedef struct {
    dispatch_time_t when;
    dispatch_queue_t q;
    dispatch_function_t fn;
    void *ctx;
} After;

static void *after_thread(void *arg) {
    After *a = arg;
    for (;;) {
        uint64_t now = now_ns();
        if (now >= a->when) break;
        uint64_t d = a->when - now;
        struct timespec ts = {(time_t)(d / NSEC_PER_SEC), (long)(d % NSEC_PER_SEC)};
        nanosleep(&ts, NULL);
    }
    if (a->q && a->q->serial) dispatch_async_f(a->q, a->ctx, a->fn);
    else a->fn(a->ctx);
    free(a);
    return NULL;
}

void dispatch_after_f(dispatch_time_t when, dispatch_queue_t q, void *ctx, dispatch_function_t fn) {
    if (when == DISPATCH_TIME_FOREVER) return;
    After *a = malloc(sizeof *a);
    if (!a) abort();
    *a = (After){when, q, fn, ctx};
    pthread_t t;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&t, &at, after_thread, a) != 0) after_thread(a);
    pthread_attr_destroy(&at);
}

/* dispatch_apply: n calls spread over up to one thread per online core, the caller taking part. */
typedef struct {
    void (*fn)(void *, size_t);
    void *ctx;
    size_t n;
    size_t next;
} Apply;

static void *apply_worker(void *arg) {
    Apply *a = arg;
    for (size_t i; (i = __atomic_fetch_add(&a->next, 1, __ATOMIC_RELAXED)) < a->n;) a->fn(a->ctx, i);
    return NULL;
}

void dispatch_apply_f(size_t n, dispatch_queue_t q, void *ctx, void (*fn)(void *, size_t)) {
    if (!n) return;
    Apply a = {fn, ctx, n, 0};
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    size_t extra = (q && q->serial) ? 0 : (size_t)(cores > 1 ? cores - 1 : 0);
    if (extra > n - 1) extra = n - 1;
    if (extra > 16) extra = 16;
    pthread_t t[16];
    size_t started = 0;
    for (; started < extra; started++)
        if (pthread_create(&t[started], NULL, apply_worker, &a) != 0) break;
    apply_worker(&a);
    for (size_t i = 0; i < started; i++) pthread_join(t[i], NULL);
}

dispatch_group_t dispatch_group_create(void) {
    dispatch_group_t g = calloc(1, sizeof *g);
    if (!g) return NULL;
    pthread_mutex_init(&g->mu, NULL);
    pthread_cond_init(&g->cv, NULL);
    return g;
}

void dispatch_group_async_f(dispatch_group_t g, dispatch_queue_t q, void *ctx, dispatch_function_t fn) {
    pthread_mutex_lock(&g->mu);
    g->pending++;
    pthread_mutex_unlock(&g->mu);
    enqueue(q, item(fn, ctx, g));
}

long dispatch_group_wait(dispatch_group_t g, dispatch_time_t timeout) {
    pthread_mutex_lock(&g->mu);
    int r = 0;
    if (timeout == DISPATCH_TIME_FOREVER) {
        while (g->pending) pthread_cond_wait(&g->cv, &g->mu);
    } else {
        uint64_t mono = timeout == DISPATCH_TIME_NOW ? now_ns() : timeout;
        struct timespec real;
        clock_gettime(CLOCK_REALTIME, &real); /* the condition variable's clock */
        uint64_t left = mono > now_ns() ? mono - now_ns() : 0;
        uint64_t abs_ns = (uint64_t)real.tv_sec * NSEC_PER_SEC + (uint64_t)real.tv_nsec + left;
        struct timespec ts = {(time_t)(abs_ns / NSEC_PER_SEC), (long)(abs_ns % NSEC_PER_SEC)};
        while (g->pending && r != ETIMEDOUT) r = pthread_cond_timedwait(&g->cv, &g->mu, &ts);
    }
    long left = g->pending;
    pthread_mutex_unlock(&g->mu);
    return left ? 1 : 0;
}

void dispatch_once_f(dispatch_once_t *pred, void *ctx, dispatch_function_t fn) {
    static pthread_mutex_t once_mu = PTHREAD_MUTEX_INITIALIZER;
    if (__atomic_load_n(pred, __ATOMIC_ACQUIRE) == ~0l) return;
    pthread_mutex_lock(&once_mu);
    if (*pred != ~0l) {
        fn(ctx);
        __atomic_store_n(pred, ~0l, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&once_mu);
}

void dispatch_release(void *object) { (void)object; } /* queues and groups live as long as the process */

/* ---- The block forms: a copied block run once, then released ---- */
static void run_block(void *b) {
    ((dispatch_block_t)b)();
    _Block_release(b);
}
static void run_block_keep(void *b) { ((dispatch_block_t)b)(); }
static void run_apply_block(void *b, size_t i) { ((void (^)(size_t))b)(i); }

void dispatch_async(dispatch_queue_t q, dispatch_block_t b) { dispatch_async_f(q, _Block_copy(b), run_block); }
void dispatch_sync(dispatch_queue_t q, dispatch_block_t b) { dispatch_sync_f(q, (void *)b, run_block_keep); }
void dispatch_after(dispatch_time_t when, dispatch_queue_t q, dispatch_block_t b) {
    dispatch_after_f(when, q, _Block_copy(b), run_block);
}
void dispatch_apply(size_t n, dispatch_queue_t q, void (^b)(size_t)) { dispatch_apply_f(n, q, (void *)b, run_apply_block); }
void dispatch_group_async(dispatch_group_t g, dispatch_queue_t q, dispatch_block_t b) {
    dispatch_group_async_f(g, q, _Block_copy(b), run_block);
}
void dispatch_once(dispatch_once_t *pred, dispatch_block_t b) { dispatch_once_f(pred, (void *)b, run_block_keep); }

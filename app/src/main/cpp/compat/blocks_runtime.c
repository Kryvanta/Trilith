/* Trilith: a small runtime for clang's blocks (^{ ... }), which the engine's host code passes
 * to GCD. Android's NDK has the compiler side (-fblocks) but no runtime.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * Written from clang's published block ABI (clang/docs/Block-ABI-Apple.rst): copying a stack block
 * to the heap with its copy helper, __block variables moved to the heap once and shared, reference
 * counts, and the dispose helpers. There are no Objective-C objects on Android, so captured
 * "objects" are plain pointers.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* What the compiler references. */
void *_NSConcreteStackBlock[32];
void *_NSConcreteGlobalBlock[32];
void *_NSConcreteMallocBlock[32];

enum {
    BLOCK_REFCOUNT_MASK = 0xfffe,
    BLOCK_NEEDS_FREE = 1 << 24,
    BLOCK_HAS_COPY_DISPOSE = 1 << 25,
    BLOCK_IS_GLOBAL = 1 << 28,
};
enum {
    BLOCK_FIELD_IS_OBJECT = 3,
    BLOCK_FIELD_IS_BLOCK = 7,
    BLOCK_FIELD_IS_BYREF = 8,
    BLOCK_FIELD_IS_WEAK = 16,
    BLOCK_BYREF_CALLER = 128,
};

struct Block_descriptor {
    unsigned long reserved, size;
    void (*copy)(void *dst, const void *src);  /* if BLOCK_HAS_COPY_DISPOSE */
    void (*dispose)(const void *);
};

struct Block_layout {
    void *isa;
    volatile int32_t flags;
    int32_t reserved;
    void (*invoke)(void *, ...);
    struct Block_descriptor *descriptor;
};

struct Block_byref {
    void *isa;
    struct Block_byref *forwarding;
    volatile int32_t flags; /* refcount in the low bits, as for blocks */
    uint32_t size;
    void (*keep)(struct Block_byref *dst, struct Block_byref *src); /* if BLOCK_HAS_COPY_DISPOSE */
    void (*destroy)(struct Block_byref *);
};

/* +2 per reference: bit 0 is the "deallocating" bit in Apple's runtime. */
static void retain(volatile int32_t *flags) { __atomic_add_fetch(flags, 2, __ATOMIC_RELAXED); }
static int release(volatile int32_t *flags) {
    return (__atomic_sub_fetch(flags, 2, __ATOMIC_ACQ_REL) & BLOCK_REFCOUNT_MASK) == 0;
}

void *_Block_copy(const void *arg) {
    struct Block_layout *b = (struct Block_layout *)arg;
    if (!b) return NULL;
    if (b->flags & BLOCK_IS_GLOBAL) return b;
    if (b->flags & BLOCK_NEEDS_FREE) {
        retain(&b->flags);
        return b;
    }
    struct Block_layout *c = malloc(b->descriptor->size);
    if (!c) return NULL;
    memcpy(c, b, b->descriptor->size);
    c->isa = _NSConcreteMallocBlock;
    c->flags = (b->flags & ~BLOCK_REFCOUNT_MASK) | BLOCK_NEEDS_FREE | 2;
    if (b->flags & BLOCK_HAS_COPY_DISPOSE) b->descriptor->copy(c, b);
    return c;
}

void _Block_release(const void *arg) {
    struct Block_layout *b = (struct Block_layout *)arg;
    if (!b || !(b->flags & BLOCK_NEEDS_FREE)) return;
    if (!release(&b->flags)) return;
    if (b->flags & BLOCK_HAS_COPY_DISPOSE) b->descriptor->dispose(b);
    free(b);
}

static struct Block_byref *byref_copy(struct Block_byref *src) {
    struct Block_byref *fwd = src->forwarding;
    if (fwd->flags & BLOCK_NEEDS_FREE) { /* already on the heap: share it */
        retain(&fwd->flags);
        return fwd;
    }
    struct Block_byref *c = malloc(src->size);
    if (!c) abort();
    memcpy(c, src, src->size);
    /* Two references: the heap copy's own, and the one the stack original now forwards through. */
    c->flags = (src->flags & ~BLOCK_REFCOUNT_MASK) | BLOCK_NEEDS_FREE | 4;
    c->forwarding = c;
    src->forwarding = c;
    if (src->flags & BLOCK_HAS_COPY_DISPOSE) src->keep(c, src);
    return c;
}

static void byref_release(struct Block_byref *b) {
    b = b->forwarding;
    if (!(b->flags & BLOCK_NEEDS_FREE)) return;
    if (!release(&b->flags)) return;
    if (b->flags & BLOCK_HAS_COPY_DISPOSE) b->destroy(b);
    free(b);
}

void _Block_object_assign(void *dest, const void *object, const int flags) {
    void **d = dest;
    if (flags & BLOCK_BYREF_CALLER) { /* from a __block variable's own keep helper */
        *d = (flags & BLOCK_FIELD_IS_BLOCK) == BLOCK_FIELD_IS_BLOCK ? _Block_copy(object) : (void *)object;
        return;
    }
    switch (flags & ~BLOCK_FIELD_IS_WEAK) {
    case BLOCK_FIELD_IS_BYREF: *d = byref_copy((struct Block_byref *)object); break;
    case BLOCK_FIELD_IS_BLOCK: *d = _Block_copy(object); break;
    default: *d = (void *)object; break; /* an "object": a plain pointer here */
    }
}

void _Block_object_dispose(const void *object, const int flags) {
    if (flags & BLOCK_BYREF_CALLER) {
        if ((flags & BLOCK_FIELD_IS_BLOCK) == BLOCK_FIELD_IS_BLOCK) _Block_release(object);
        return;
    }
    switch (flags & ~BLOCK_FIELD_IS_WEAK) {
    case BLOCK_FIELD_IS_BYREF: byref_release((struct Block_byref *)object); break;
    case BLOCK_FIELD_IS_BLOCK: _Block_release(object); break;
    default: break;
    }
}

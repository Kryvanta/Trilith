/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * Trilith - Dual-mapped JIT memory interface (writable alias + executable alias).
 */

#ifndef TRILITH_IOS_JIT_H
#define TRILITH_IOS_JIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRILITH_EXPORT __attribute__((visibility("default")))

typedef struct TrilithDualMapping {
    uint8_t *rw_addr;   /* writable alias - emit code here    */
    uint8_t *rx_addr;   /* executable alias - branch here     */
    size_t   size;
} TrilithDualMapping;

/* Install trap handlers before any JIT allocation. */
TRILITH_EXPORT void trilith_ios_jit_install_trap_handler(void);

/* Allocate one dual-mapped region of `bytes` (rw_addr is NULL on failure). */
TrilithDualMapping trilith_ios_jit_allocate(size_t bytes);

/* Pre-allocate and hold the primary JIT region at launch. */
TRILITH_EXPORT bool trilith_ios_jit_prewarm(size_t bytes);

/* High address blocks held for large guest reservations into base[3]/bytes[3]. */
int trilith_ios_take_high_room(void **base, size_t *bytes);
TRILITH_EXPORT bool trilith_ios_jit_prewarm_self(size_t bytes);

/* Reserve `end` bytes at the bottom of the shared prewarmed region. */
TRILITH_EXPORT bool trilith_ios_jit_reserve_bottom(size_t end);

/* Release a mapping obtained from trilith_ios_jit_allocate(). */
void trilith_ios_jit_release(TrilithDualMapping *m);

/* Detach external JIT helper if present; existing RX mappings stay valid. */
TRILITH_EXPORT void trilith_ios_jit_detach(void);

/* True once a dual-mapped JIT allocation is live. */
TRILITH_EXPORT bool trilith_ios_jit_is_available(void);

/* True when the process can execute memory through a direct W^X mapping. */
TRILITH_EXPORT bool trilith_ios_jit_mapjit_works(void);

/* Route name when allocated directly by the process, or NULL otherwise. */
TRILITH_EXPORT const char *trilith_ios_jit_self_route(void);

/* Log the process memory footprint with `tag`. */
TRILITH_EXPORT void trilith_ios_jit_log_footprint(const char *tag);

/* Bytes this process may still allocate safely for guest RAM. */
TRILITH_EXPORT size_t trilith_ios_available_memory(void);

#ifdef __cplusplus
}
#endif

#endif /* TRILITH_IOS_JIT_H */

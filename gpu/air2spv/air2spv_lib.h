/* Trilith: in-process Metal library (.metallib) to Vulkan 1.3 SPIR-V compiler.
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef TRILITH_AIR2SPV_LIB_H
#define TRILITH_AIR2SPV_LIB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compiles a raw Metal library (MTLB container) directly in memory to a validated Vulkan 1.3 SPIR-V
 * binary at `spv_path` and reflection metadata at `refl_path`.
 * Returns 0 on success, non-zero on error (writing a short diagnostic into `err_buf`). */
int trilith_air2spv_compile(const uint8_t *mtlb, size_t mtlb_len, const char *spv_path, const char *refl_path,
                            char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif

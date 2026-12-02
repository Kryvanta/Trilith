/* Trilith: Apple's libcompression buffer API on zlib (the NDK's libz).
 * Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * The engine's instant resume (host/snapshot.c) packs guest RAM in chunks with COMPRESSION_LZ4. Android has no
 * libcompression, so every algorithm here is raw deflate at level 1: a saved Mac is only ever read back
 * on the device that wrote it, so the format need not match iOS's. LZ4 itself would be faster (later). */
#ifndef TRILITH_COMPRESSION_SHIM_H
#define TRILITH_COMPRESSION_SHIM_H
#include <stddef.h>
#include <stdint.h>
typedef enum {
    COMPRESSION_LZ4 = 0x100, COMPRESSION_ZLIB = 0x205, COMPRESSION_LZMA = 0x306, COMPRESSION_LZ4_RAW = 0x101,
    COMPRESSION_LZFSE = 0x801,
} compression_algorithm;
size_t compression_encode_scratch_buffer_size(compression_algorithm a);
size_t compression_decode_scratch_buffer_size(compression_algorithm a);
size_t compression_encode_buffer(uint8_t *dst, size_t dst_size, const uint8_t *src, size_t src_size, void *scratch,
                                 compression_algorithm a);
size_t compression_decode_buffer(uint8_t *dst, size_t dst_size, const uint8_t *src, size_t src_size, void *scratch,
                                 compression_algorithm a);
#endif

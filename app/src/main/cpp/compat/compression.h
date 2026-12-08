/* Trilith: Apple libcompression buffer API shim backed by zlib raw deflate (level 1) on Android.
 * Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later */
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

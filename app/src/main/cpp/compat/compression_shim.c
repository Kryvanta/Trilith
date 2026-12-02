/* Trilith: compression.h on zlib. SPDX-License-Identifier: AGPL-3.0-or-later */
#include "compression.h"

#include <zlib.h>

size_t compression_encode_scratch_buffer_size(compression_algorithm a) { (void)a; return 1; }
size_t compression_decode_scratch_buffer_size(compression_algorithm a) { (void)a; return 1; }

size_t compression_encode_buffer(uint8_t *dst, size_t dst_size, const uint8_t *src, size_t src_size, void *scratch,
                                 compression_algorithm a) {
    (void)scratch, (void)a;
    z_stream z = {0};
    if (deflateInit2(&z, 1, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) return 0;
    z.next_in = (Bytef *)src, z.avail_in = (uInt)src_size;
    z.next_out = dst, z.avail_out = (uInt)dst_size;
    int r = deflate(&z, Z_FINISH);
    size_t out = r == Z_STREAM_END ? z.total_out : 0; /* 0: did not fit, as libcompression says it */
    deflateEnd(&z);
    return out;
}

size_t compression_decode_buffer(uint8_t *dst, size_t dst_size, const uint8_t *src, size_t src_size, void *scratch,
                                 compression_algorithm a) {
    (void)scratch, (void)a;
    z_stream z = {0};
    if (inflateInit2(&z, -15) != Z_OK) return 0;
    z.next_in = (Bytef *)src, z.avail_in = (uInt)src_size;
    z.next_out = dst, z.avail_out = (uInt)dst_size;
    int r = inflate(&z, Z_FINISH);
    size_t out = (r == Z_STREAM_END || r == Z_BUF_ERROR || r == Z_OK) ? z.total_out : 0;
    inflateEnd(&z);
    return out;
}

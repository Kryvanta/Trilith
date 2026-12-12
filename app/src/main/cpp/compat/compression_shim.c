/* Trilith: compression.h on zlib. SPDX-License-Identifier: AGPL-3.0-or-later */
#include "compression.h"

#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

typedef struct {
    z_stream def;
    z_stream inf;
    int def_ready;
    int inf_ready;
} ZCache;

static pthread_key_t zcache_key;
static pthread_once_t zcache_once = PTHREAD_ONCE_INIT;
static int zcache_key_ok;

static void zcache_destroy(void *ptr) {
    ZCache *zc = ptr;
    if (!zc) return;
    if (zc->def_ready) deflateEnd(&zc->def);
    if (zc->inf_ready) inflateEnd(&zc->inf);
    free(zc);
}

static void zcache_make_key(void) {
    zcache_key_ok = (pthread_key_create(&zcache_key, zcache_destroy) == 0);
}

static ZCache *zcache_get(void) {
    pthread_once(&zcache_once, zcache_make_key);
    if (!zcache_key_ok) return NULL;
    ZCache *zc = pthread_getspecific(zcache_key);
    if (zc) return zc;
    zc = calloc(1, sizeof *zc);
    if (zc && pthread_setspecific(zcache_key, zc) != 0) {
        free(zc);
        return NULL;
    }
    return zc;
}

size_t compression_encode_scratch_buffer_size(compression_algorithm a) { (void)a; return 1; }
size_t compression_decode_scratch_buffer_size(compression_algorithm a) { (void)a; return 1; }

size_t compression_encode_buffer(uint8_t *dst, size_t dst_size, const uint8_t *src, size_t src_size, void *scratch,
                                 compression_algorithm a) {
    (void)scratch, (void)a;
    if (src_size > UINT_MAX || dst_size > UINT_MAX) return 0;
    ZCache *zc = zcache_get();
    if (zc) {
        if (!zc->def_ready) {
            if (deflateInit2(&zc->def, 1, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) == Z_OK) {
                zc->def_ready = 1;
            }
        } else if (deflateReset(&zc->def) != Z_OK) {
            deflateEnd(&zc->def);
            zc->def_ready = 0;
            memset(&zc->def, 0, sizeof zc->def);
        }
        if (zc->def_ready) {
            zc->def.next_in = (Bytef *)src;
            zc->def.avail_in = (uInt)src_size;
            zc->def.next_out = dst;
            zc->def.avail_out = (uInt)dst_size;
            int r = deflate(&zc->def, Z_FINISH);
            return r == Z_STREAM_END ? zc->def.total_out : 0;
        }
    }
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
    if (src_size > UINT_MAX || dst_size > UINT_MAX) return 0;
    ZCache *zc = zcache_get();
    if (zc) {
        if (!zc->inf_ready) {
            if (inflateInit2(&zc->inf, -15) == Z_OK) {
                zc->inf_ready = 1;
            }
        } else if (inflateReset(&zc->inf) != Z_OK) {
            inflateEnd(&zc->inf);
            zc->inf_ready = 0;
            memset(&zc->inf, 0, sizeof zc->inf);
        }
        if (zc->inf_ready) {
            zc->inf.next_in = (Bytef *)src;
            zc->inf.avail_in = (uInt)src_size;
            zc->inf.next_out = dst;
            zc->inf.avail_out = (uInt)dst_size;
            int r = inflate(&zc->inf, Z_FINISH);
            return (r == Z_STREAM_END || r == Z_BUF_ERROR || r == Z_OK) ? zc->inf.total_out : 0;
        }
    }
    z_stream z = {0};
    if (inflateInit2(&z, -15) != Z_OK) return 0;
    z.next_in = (Bytef *)src, z.avail_in = (uInt)src_size;
    z.next_out = dst, z.avail_out = (uInt)dst_size;
    int r = inflate(&z, Z_FINISH);
    size_t out = (r == Z_STREAM_END || r == Z_BUF_ERROR || r == Z_OK) ? z.total_out : 0;
    inflateEnd(&z);
    return out;
}

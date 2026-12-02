/* Trilith: Apple's serialized Metal descriptors (mtl_descriptor.h).
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * Render pipeline (tag 0xe), as recorded from macOS 15's driver:
 *   top properties: 0 sections present (bit mask; 0x1f with a vertex descriptor, 0x19 without),
 *     1 vertex function ref, 2 fragment function ref, 3 offset of the vertex descriptor,
 *     8 offset of the colour attachments (offsets from the start of the data)
 *   label, NUL-terminated
 *   vertex descriptor: properties {0 offset of the attributes table, 1 offset of the layouts table}
 *     (from the descriptor's start); attributes {0 index, 1 format, 2 offset, 3 buffer};
 *     layouts {0 step function, 3 stride, (1 step rate)}, in buffer order
 *   colour attachments: {0 index, 1 pixel format, 2 blending, 3 src rgb, 4 dst rgb, 5 rgb op,
 *     6 src alpha, 7 dst alpha, 8 alpha op, 9 write mask}
 * Tile pipeline (0x33): top {0 sections, 1 tile function ref, 3 offset of the attachments}, label,
 *   attachments {0 index, 1 pixel format}. Compute (0xb): top {0 compute function ref}.
 * The tables are found where the offsets say, and also by shape (a count and increasing offsets), so a
 * key this has not seen yet does not lose the rest.
 */
#include "mtl_descriptor.h"

#include <stdio.h>
#include <string.h>

typedef struct {
    const uint8_t *d;
    size_t len;
} Buf;

typedef struct {
    uint32_t n;
    uint8_t key[64];
    uint64_t val[64];
} Props;

static int u32_at(Buf b, size_t p, uint32_t *v) {
    if (p + 4 > b.len) return -1;
    memcpy(v, b.d + p, 4);
    return 0;
}

/* A property list at p: u8 count, then {u8 key, u8 length, value}. Returns the end, or 0 if it runs out. */
static size_t props_at(Buf b, size_t p, Props *out) {
    if (p >= b.len) return 0;
    out->n = b.d[p++];
    if (out->n > 64) return 0;
    for (uint32_t i = 0; i < out->n; i++) {
        if (p + 2 > b.len) return 0;
        uint8_t k = b.d[p], l = b.d[p + 1];
        if (p + 2 + l > b.len || l > 8) return 0;
        uint64_t v = 0;
        memcpy(&v, b.d + p + 2, l);
        out->key[i] = k, out->val[i] = v;
        p += 2 + l;
    }
    return p;
}

static uint64_t get(const Props *p, uint8_t key, uint64_t def) {
    for (uint32_t i = 0; i < p->n; i++)
        if (p->key[i] == key) return p->val[i];
    return def;
}

static void note_unknown(char *out, size_t cap, const char *where, const Props *p, const char *known) {
    for (uint32_t i = 0; i < p->n; i++) {
        if (strchr(known, (char)('a' + p->key[i])) && p->key[i] < 26) continue;
        size_t used = strlen(out);
        snprintf(out + used, cap - used, "%s%s:%u=%llu", used ? " " : "", where, p->key[i], (unsigned long long)p->val[i]);
    }
}

/* A table at p: u32 count, then u32 offsets from p, each to a property list. */
static int table_at(Buf b, size_t p, uint32_t max, Props *items, uint32_t *n) {
    uint32_t count;
    if (u32_at(b, p, &count) || count > max) return -1;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t off;
        if (u32_at(b, p + 4 + 4ull * i, &off) || !props_at(b, p + off, &items[i])) return -1;
    }
    *n = count;
    return 0;
}

static int looks_like_table(Buf b, size_t p) {
    uint32_t count, first, prev = 0;
    if (u32_at(b, p, &count) || count == 0 || count > 64 || u32_at(b, p + 4, &first) || first != 4 + 4 * count) return 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t off;
        if (u32_at(b, p + 4 + 4ull * i, &off) || off <= prev || p + off >= b.len) return 0;
        prev = off;
    }
    return 1;
}

static void attachments_from(const Props *items, uint32_t n, MtldPipeline *o) {
    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = (uint32_t)get(&items[i], 0, i);
        if (idx >= MTLD_MAX_ATTACHMENTS) continue;
        MtldAttachment *a = &o->attachments[idx];
        a->pixel_format = (uint32_t)get(&items[i], 1, 0);
        a->blending = (uint32_t)get(&items[i], 2, 0);
        a->src_rgb = (uint32_t)get(&items[i], 3, 1), a->dst_rgb = (uint32_t)get(&items[i], 4, 0);
        a->rgb_op = (uint32_t)get(&items[i], 5, 0);
        a->src_alpha = (uint32_t)get(&items[i], 6, 1), a->dst_alpha = (uint32_t)get(&items[i], 7, 0);
        a->alpha_op = (uint32_t)get(&items[i], 8, 0);
        a->write_mask = (uint32_t)get(&items[i], 9, 0xf);
        if (idx + 1 > o->nattachments) o->nattachments = idx + 1;
        char where[8];
        snprintf(where, sizeof where, "ca%u", idx);
        note_unknown(o->unknown, sizeof o->unknown, where, &items[i], "abcdefghij");
    }
}

int mtld_pipeline(const uint8_t *blob, size_t len, MtldPipeline *o, char *err, size_t errlen) {
    memset(o, 0, sizeof *o);
    uint32_t hdr[4];
    if (len < 16) return snprintf(err, errlen, "%zu bytes", len), -1;
    memcpy(hdr, blob, 16);
    o->tag = hdr[0], o->ref = hdr[2];
    if (hdr[0] != MTLD_RENDER && hdr[0] != MTLD_TILE && hdr[0] != MTLD_COMPUTE) return snprintf(err, errlen, "tag %u", hdr[0]), -1;
    if (16ull + hdr[3] > len) return snprintf(err, errlen, "data of %u bytes in %zu", hdr[3], len), -1;
    Buf b = {blob + 16, hdr[3]};
    Props top;
    size_t p = props_at(b, 0, &top);
    if (!p) return snprintf(err, errlen, "top properties"), -1;
    if (o->tag == MTLD_COMPUTE) {
        o->compute_function = (uint32_t)get(&top, 0, 0);
        note_unknown(o->unknown, sizeof o->unknown, "top", &top, "a");
        return 0;
    }
    if (o->tag == MTLD_RENDER) {
        o->vertex_function = (uint32_t)get(&top, 1, 0), o->fragment_function = (uint32_t)get(&top, 2, 0);
        note_unknown(o->unknown, sizeof o->unknown, "top", &top, "abcdi");
    } else {
        o->tile_function = (uint32_t)get(&top, 1, 0);
        note_unknown(o->unknown, sizeof o->unknown, "top", &top, "abd");
    }
    if (p < b.len && b.d[p] >= 'a' && b.d[p] <= 'z') { /* the label */
        size_t z = p;
        while (z < b.len && b.d[z]) z++;
        size_t n = z - p < sizeof o->label - 1 ? z - p : sizeof o->label - 1;
        memcpy(o->label, b.d + p, n);
        p = z + 1;
    }
    Props items[64];
    uint32_t n;
    /* The vertex descriptor: where key 3 says (render pipelines with bit 1 in key 0). */
    uint64_t vd = o->tag == MTLD_RENDER ? get(&top, 3, 0) : 0;
    if (vd && vd < b.len) {
        Props vprops;
        if (props_at(b, vd, &vprops)) {
            uint64_t at = get(&vprops, 0, 0), lt = get(&vprops, 1, 0);
            if (at && !table_at(b, vd + at, MTLD_MAX_ATTRIBUTES, items, &n)) {
                for (uint32_t i = 0; i < n; i++) {
                    MtldAttribute *a = &o->attributes[o->nattributes++];
                    a->index = (uint32_t)get(&items[i], 0, i), a->format = (uint32_t)get(&items[i], 1, 0);
                    a->offset = (uint32_t)get(&items[i], 2, 0), a->buffer = (uint32_t)get(&items[i], 3, 0);
                    note_unknown(o->unknown, sizeof o->unknown, "attr", &items[i], "abcd");
                }
            }
            if (lt && !table_at(b, vd + lt, MTLD_MAX_LAYOUTS, items, &n)) {
                for (uint32_t i = 0; i < n; i++) {
                    MtldLayout *l = &o->layouts[o->nlayouts++];
                    l->step_function = (uint32_t)get(&items[i], 0, 1), l->step_rate = (uint32_t)get(&items[i], 1, 1);
                    l->stride = (uint32_t)get(&items[i], 3, 0);
                    note_unknown(o->unknown, sizeof o->unknown, "layout", &items[i], "abd");
                }
            }
        }
    }
    /* The colour attachments: where key 8 says (render), or the last table (tile, and as a fallback). */
    uint64_t ca = o->tag == MTLD_RENDER ? get(&top, 8, 0) : 0;
    if (!(ca && ca < b.len && looks_like_table(b, ca))) {
        ca = 0;
        for (size_t q = (p + 3) & ~(size_t)3; q + 8 <= b.len; q += 4)
            if (looks_like_table(b, q)) ca = q;
    }
    if (ca && !table_at(b, ca, MTLD_MAX_ATTACHMENTS, items, &n)) attachments_from(items, n, o);
    return 0;
}

int mtld_sampler(const uint8_t *blob, size_t len, MtldSampler *o) {
    memset(o, 0, sizeof *o);
    uint32_t w[7];
    if (len < sizeof w) return -1;
    memcpy(w, blob, sizeof w);
    if (w[0] != MTLD_SAMPLER) return -1;
    uint64_t bits = (uint64_t)w[4] << 32 | w[3];
    o->min_filter = bits & 3, o->mag_filter = (bits >> 2) & 3, o->lod_average = (bits >> 4) & 1;
    o->compare = (bits >> 5) & 7;
    o->s_address = (bits >> 8) & 15, o->t_address = (bits >> 12) & 15, o->r_address = (bits >> 16) & 15;
    o->border = (bits >> 20) & 15, o->mip_filter = (bits >> 24) & 3;
    uint32_t aniso = (bits >> 26) & 31;
    o->max_anisotropy = aniso ? aniso : 1;
    o->normalized = (bits >> 31) & 1;
    memcpy(&o->lod_min, &w[5], 4);
    memcpy(&o->lod_max, &w[6], 4);
    return 0;
}

int mtld_depth_stencil(const uint8_t *blob, size_t len, MtldDepthStencil *o) {
    memset(o, 0, sizeof *o);
    uint32_t w[10];
    if (len < sizeof w) return -1;
    memcpy(w, blob, sizeof w);
    if (w[0] != MTLD_DEPTH_STENCIL) return -1;
    uint32_t f = w[3];
    o->depth_compare = f & 7, o->depth_write = (f >> 3) & 1;
    o->stencil_front = (f >> 4) & 1, o->stencil_back = (f >> 5) & 1;
    for (int s = 0; s < 2; s++) {
        const uint32_t *t = w + 4 + s * 3;
        o->side[s].compare = t[0] & 7, o->side[s].fail = (t[0] >> 3) & 7;
        o->side[s].depth_fail = (t[0] >> 6) & 7, o->side[s].pass = (t[0] >> 9) & 7;
        o->side[s].read_mask = t[1], o->side[s].write_mask = t[2];
    }
    return 0;
}

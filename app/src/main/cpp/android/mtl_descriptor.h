/* Trilith: Apple's serialized Metal descriptors, as the guest's GPU driver sends them
 * (OBJ_SERIALIZED objects), read without Metal. The engine's iOS build hands pipelines to private Metal SPI;
 * the layout here was worked out from recorded samples, and the sampler and
 * depth/stencil layouts are the engine's own (devices/pvg_metal.m).
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * Every object is {u32 tag, u32 size, u32 ref, u32 length or data...}. Pipelines (tags 0xe render,
 * 0x33 tile, 0xb compute) are property lists: u8 count, then count x {u8 key, u8 length, value}, keys left
 * out holding Metal's default; a label string; and tables {u32 count, u32 offsets from the table} of
 * further property lists (vertex attributes, vertex buffer layouts, colour attachments).
 */
#ifndef TRILITH_MTL_DESCRIPTOR_H
#define TRILITH_MTL_DESCRIPTOR_H

#include <stddef.h>
#include <stdint.h>

enum { MTLD_RENDER = 0xe, MTLD_TILE = 0x33, MTLD_COMPUTE = 0xb, MTLD_SAMPLER = 3, MTLD_DEPTH_STENCIL = 4 };
enum { MTLD_MAX_ATTACHMENTS = 8, MTLD_MAX_ATTRIBUTES = 31, MTLD_MAX_LAYOUTS = 31 };

/* MTLRenderPipelineColorAttachmentDescriptor, with Metal's enum values. */
typedef struct {
    uint32_t pixel_format;            /* MTLPixelFormat: 80 BGRA8Unorm, 115 RGBA16Float, 0 none */
    uint32_t blending;
    uint32_t src_rgb, dst_rgb, rgb_op; /* MTLBlendFactor (0 Zero, 1 One, 5 OneMinusSourceAlpha...), MTLBlendOperation */
    uint32_t src_alpha, dst_alpha, alpha_op;
    uint32_t write_mask;              /* MTLColorWriteMask: 0xf all, 0 none */
} MtldAttachment;

typedef struct {
    uint32_t index, format, offset, buffer; /* MTLVertexFormat (31 Float4, 29 Float2, 27 Half4...) */
} MtldAttribute;

typedef struct {
    uint32_t step_function, stride, step_rate;
} MtldLayout;

typedef struct {
    uint32_t tag, ref;
    char label[128];
    uint32_t vertex_function, fragment_function; /* task object refs (render); tile_function for tile */
    uint32_t tile_function, compute_function;
    uint32_t nattachments;
    MtldAttachment attachments[MTLD_MAX_ATTACHMENTS];
    uint32_t nattributes, nlayouts;
    MtldAttribute attributes[MTLD_MAX_ATTRIBUTES];
    MtldLayout layouts[MTLD_MAX_LAYOUTS];
    char unknown[256];                /* keys not understood yet, for logging: "top:9=1 ca1:10=2" */
} MtldPipeline;

typedef struct {
    uint32_t min_filter, mag_filter, mip_filter, compare, s_address, t_address, r_address, border, max_anisotropy;
    uint32_t normalized, lod_average;
    float lod_min, lod_max;
} MtldSampler;

typedef struct {
    uint32_t depth_compare, depth_write, stencil_front, stencil_back;
    struct { uint32_t compare, fail, depth_fail, pass, read_mask, write_mask; } side[2];
} MtldDepthStencil;

/* 0 if `blob` (the whole object, header included) is a pipeline this reads; -1 with a reason in err. */
int mtld_pipeline(const uint8_t *blob, size_t len, MtldPipeline *out, char *err, size_t errlen);
int mtld_sampler(const uint8_t *blob, size_t len, MtldSampler *out);
int mtld_depth_stencil(const uint8_t *blob, size_t len, MtldDepthStencil *out);

#endif

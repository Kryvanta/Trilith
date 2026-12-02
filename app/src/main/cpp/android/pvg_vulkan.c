/* Trilith: the GPU side of devices/pvg_lite.c on Vulkan.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * The command and object layouts follow the engine's devices/pvg_metal.m;
 * pipelines are read by mtl_descriptor.c and shaders come from gpu/air2spv.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * This file owns hv_pvg_metal_* (the functions pvg_lite.c calls for its GPU side) and picks what stands
 * behind them:
 *   TRILITH_PVG_VULKAN=1    this replay (shaders from TRILITH_SPIRV_DIR: lib-HASH.spv and .refl, as
 *                         libair2spv writes them for the libraries the recorder kept)
 *   TRILITH_PVG_RECORD=DIR  the recorder (pvg_record.c)
 *   neither               no GPU side: pvg_lite completes every command itself, drawing nothing
 *
 * The first version of the replay, for the first frames:
 *  - an ordered worker waits for each Vulkan submission and signals its guest stamp on completion;
 *  - every image in VK_IMAGE_LAYOUT_GENERAL, a full barrier between passes and copies;
 *  - guest memory copied: buffers to host-visible Vulkan buffers when the guest wrote them, surfaces
 *    (the IOSurfaces windows and the screen live in) to images when the guest wrote them and back to guest
 *    memory when the GPU did, so the guest - and TRILITH_SHOT-style dumps - see what was drawn;
 *  - render pipelines and draws; tile and compute work is skipped (counted), as are private textures'
 *    contents in guest memory.
 */
#include <dlfcn.h>
#include <dispatch/dispatch.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdint.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

extern void trilith_pin_big_cores(void);

#include "mtl_descriptor.h"
#include "pvg_lite.h"
#include "pvg_record.h"
#include "vm.h"
#include "vmapple.h"

enum { OBJ_BUFFER = 1, OBJ_TEXTURE = 2, OBJ_FUNCTION = 6, OBJ_SERIALIZED = 7, OBJ_LINEAR_TEXTURE = 8, OBJ_MAPPED_TEXTURE = 0xb };
enum { MAX_TASKS = 512, FRAG_BASE = 300, SURFACE_X420_RGB = 4 };

/* ---- Objects ---- */
typedef struct Surf {
    uint64_t mapping;
    uint32_t w, h, fourcc, bpp, plane;
    uint64_t first;
    uint64_t row, alloc, length;
    VkFormat format;
    VkImage image;
    VkDeviceMemory memory;
    VkBuffer staging;
    VkDeviceMemory staging_memory;
    void *staging_map;
    uint64_t staging_upload_seq;
    int uploaded;
    uint64_t hash;        /* of the guest's bytes when last copied either way */
    int drawn;            /* a render target in the exec being replayed */
    int refs, unmapped;   /* textures over it; the guest let it go */
    int gpu_owned;        /* the GPU has drawn it: its bytes live in the image, not in guest memory */
    uint64_t gpu_gen;     /* incremented whenever image contents change */
    int shown;            /* swapped to the display at least once: one of WindowServer's screen buffers */
    uint64_t gen_at_swap; /* gpu_gen when it was last shown or brought up to date */
    uint32_t first_phys;
    int writeback_needed;
    uint64_t checked_exec;
    uint32_t boot_signature;
    int boot_signature_valid;
    struct Surf *next;
} Surf;

typedef struct Pipe Pipe;

typedef struct Obj {
    uint32_t entry[3];
    int kind; /* 0 nothing, 1 buffer, 2 image, 3 sampler, 4 render pipeline, 5 function, 6 other, 7 compute pipeline,
                 8 depth/stencil state */
    /* buffer */
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *map;
    uint64_t length;
    uint32_t vpage, uploaded;
    /* image */
    VkImage image;
    VkImageView view;
    VkFormat format;
    uint32_t w, h, mips, base_mip;
    Surf *surf;           /* over a surface */
    struct Obj *over;     /* over a buffer: copied from it */
    uint64_t over_offset, over_row;
    int own_image;
    VkDeviceMemory image_memory;
    int img_refs;          /* an own image: itself and the views made from it */
    struct Obj *img_parent; /* a view: whose image */
    /* a private texture's copy in guest memory: {length, page}, mips, slices, base, stride, block height, the mip
       table (36 bytes each: offset, row at 0x10, width/height/depth at 0x18..0x20) */
    uint32_t tex_mips, tex_slices, tex_block_h;
    uint64_t tex_base, tex_stride;
    uint8_t *tex_layout;
    VkBuffer guest_buf;
    VkDeviceMemory guest_mem;
    void *guest_map;
    int gpu_wrote, host_valid;
    uint64_t copied_exec;  /* a buffer: the exec its bytes were last brought from guest memory in */
    MtldDepthStencil *ds;  /* a depth/stencil state (kind 8) */
    VkImageView ds_view;   /* a depth/stencil texture: its view as an attachment, both aspects */
    int host_stale;        /* the guest invalidated our copy (command 0x34): bring it from guest memory at next use */
    uint32_t samples;      /* a multisampled texture's sample count (Metal's sampleCount); 0 or 1: one */
    int a8;                /* Metal's A8Unorm, kept as R8: sampled through a view that moves R to alpha (and 0 to RGB) */
    VkImageView a8_view;
    VkComponentMapping sample_components;
    int guest_stale;       /* guest memory's copy is out of date (0x34's guest-invalid, or this GPU wrote it): never upload it */
    uint64_t tex_copied_exec; /* a texture over a buffer: the exec its image was last copied from the buffer in */
    uint64_t version;      /* a buffer: counts the times its bytes came from guest memory */
    uint64_t copied_version; /* a texture over a buffer: the buffer's version its image has (an image the GPU drew is
                                newer than its buffer: copying the buffer over it again put black over windows) */
    uint64_t gpu_use_seq;  /* submit_seq of the most recent batch referencing this buffer */
    /* sampler */
    VkSampler sampler;
    int unnorm_sampler;
    /* pipeline */
    Pipe *pipe;
    /* function */
    uint64_t lib_hash;
    struct Obj *next_retired;
} Obj;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *map;
    VkDeviceSize capacity;
} ScanoutBuffer;

static dispatch_queue_t gpu_queue;
static pthread_once_t gpu_queue_once = PTHREAD_ONCE_INIT;

static void init_gpu_queue(void) {
    gpu_queue = dispatch_queue_create("trilith.vulkan", DISPATCH_QUEUE_SERIAL);
}

static void gpu_queue_barrier(void *unused) { (void)unused; }

typedef struct {
    Obj **refs;
    uint32_t n;
} Task;

/* A pipeline variant is made per set of attachment formats a pass has. */
typedef struct Variant {
    VkFormat formats[MTLD_MAX_ATTACHMENTS];
    uint32_t count;
    int lines; /* the topology class: Vulkan fixes it in the pipeline, the exact topology is dynamic */
    VkFormat depth_format, stencil_format;
    uint32_t samples;
    uint32_t spec[48]; /* the configuration words it is specialized on (Pipe.spec_words of them), then swap + unnorm flags */
    VkPipeline pipeline;
    struct Variant *next;
} Variant;

enum { DIM_2D, DIM_1D, DIM_1D_ARRAY, DIM_2D_ARRAY, DIM_3D, DIM_CUBE, DIM_CUBE_ARRAY, DIM_COUNT };

typedef struct {
    int binding;
    VkDescriptorType type;
    int dim; /* DIM_*: images are only made 2D, so another kind gets a stand-in of its own */
    int writable;
} Binding;

struct Pipe {
    MtldPipeline d;
    VkShaderModule vs, fs;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    Binding bindings[96];
    uint32_t nbindings;
    char fname[64];      /* the fragment function's name, for logs */
    int swap_rb[8];      /* write textures' bindings with a red/blue swap constant (2000 + binding) */
    uint32_t nswap;
    int unnorm_samp[8];  /* sampler bindings with a coordinate-normalization constant (4000 + binding) */
    uint32_t nunnorm;
    int spec_buffer;     /* air2spv's "specialize BINDING WORDS": the fragment buffer whose first words are */
    uint32_t spec_words; /* specialization constants 1000.. (CoreAnimation's FragmentShaderConfig) */
    Variant *variants;
    int compute;         /* a compute pipeline: vs is the kernel's module */
    int has_rw_buf;      /* binds a writable storage buffer */
    int broken;
    char why[160];
};

enum { EXEC_SLOTS = 6 };

typedef struct {
    VkCommandBuffer cb;
    VkFence fence;
    VkDescriptorPool dpool;
    VkBuffer arena;
    VkDeviceMemory arena_memory;
    uint8_t *arena_map;
    struct { int type; uint64_t h; } grave[2048];
    uint32_t ngrave;
    int in_flight;
    uint32_t channel, completion_stamp;
    uint64_t sequence;
} ExecSlot;

typedef struct {
    uint32_t slot;
    HvPvgLite *lite;
} CompleteItem;

typedef struct HvVulkan {
    HvPvgLite *lite;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkFence fence;
    VkDescriptorPool dpool;
    ExecSlot slots[EXEC_SLOTS];
    uint32_t cur_slot;
    CompleteItem comp_q[32];
    uint32_t comp_head, comp_tail, comp_count;
    int comp_stop, comp_started;
    int any_rw_render_pipe, cur_exec_wrote_buf;
    pthread_t comp_thread;
    pthread_mutex_t comp_lock;
    pthread_cond_t comp_cv;
    uint64_t submit_seq;
    _Atomic uint64_t completed_seq;
    uint8_t *cmd_scratch;
    size_t cmd_scratch_cap;
    int host_cached;
    VkPhysicalDeviceMemoryProperties memprops;
    VkDeviceSize ssbo_align;
    Task tasks[MAX_TASKS];
    Obj *retired_objects;
    Surf *surfaces;
    /* stand-ins for what is not bound */
    Obj dummy_buffer, dummy_image;
    VkImage dummy_images[DIM_COUNT];
    VkDeviceMemory dummy_image_memory[DIM_COUNT];
    VkImageView dummy_view[DIM_COUNT]; /* 1x1 transparent black stand-ins, one per kind */
    char isolate[128]; /* SPIRV_DIR/isolate: submit each draw whose pipeline label has this alone, and log the one that hangs */
    uint32_t isolated_ok;
    char dummy_tex_for[128]; /* SPIRV_DIR/dummy-tex: pipelines whose label has this get no textures, and with a leading + no buffers either (for finding faults) */
    int no_dest; /* TRILITH_VK_NO_DEST: do not copy render targets for shaders that read them */
    VkSampler default_sampler;
    /* per-exec ring for the shaders' buffer-offset tables */
    VkBuffer arena;
    uint8_t *arena_map;
    VkDeviceSize arena_size, arena_used;
    char spirv_dir[512], shot_dir[512];
    /* compiled pipelines kept across boots (SPIRV_DIR/pipeline-cache.bin): Adreno takes seconds for the
       big CoreAnimation shaders */
    VkPipelineCache cache;
    /* the render pass instance being recorded, to pause it for work Vulkan forbids inside one (barriers,
       clears, copies: a texture made or uploaded mid-pass) and resume it with LOAD */
    int rendering, paused, nest;
    VkRenderingInfo resume;
    VkRenderingAttachmentInfo resume_ca[MTLD_MAX_ATTACHMENTS], resume_da, resume_sa;
    /* copies of render targets for shaders that read the pixel they draw over (Metal's programmable
       blending, air.render_target arguments): one per format and size */
    struct { VkFormat format, view_format; uint32_t w, h, slot; VkImage image; VkDeviceMemory memory; VkImageView view; } dest[12];
    struct { VkFormat format, view_format; uint32_t w, h; VkImage image; VkDeviceMemory memory; VkImageView view; } zero_dest[8];
    uint64_t dest_copies, dest_bytes, feedback_draws, spec_unread, spec_variants, writes_lost, cpu_redraws;
    VkImageView dummy_storage_view; /* where a write texture goes when its image cannot be a storage image */
    uint64_t cache_saved_at; /* v->pipelines when last saved */
    int recording; /* v->cb is between begin and end */
    /* Clean BGRA frame and a copy with the guest's hardware cursor composited over it. */
    uint8_t *frame[2];
    uint32_t frame_w, frame_h;
    _Atomic int frame_ready; /* -1 none, else the index of the finished buffer */
    uint64_t frame_generation;
    uint8_t *cursor;
    uint32_t cursor_w, cursor_h, cursor_stride;
    uint16_t cursor_hot_x, cursor_hot_y;
    int cursor_shown;
    int cursor_x, cursor_y, cursor_draw_w, cursor_draw_h;
    uint32_t cursor_at;
    int cursor_dirty;
    pthread_mutex_t scanout_lock;
    ScanoutBuffer scanout[3];
    unsigned scanout_index;
    int presenting_index;
    uint32_t scanout_w, scanout_h, scanout_bpp;
    uint64_t scanout_last_mapping, scanout_last_gen;
    uint32_t scanout_last_hash;
    VkImage scanout_blit_img;
    VkDeviceMemory scanout_blit_mem;
    uint32_t scanout_blit_w, scanout_blit_h;
    int scanout_blit_ok;
    int scanout_pending;
    int direct_pending, direct_cursor_dirty;
    uint32_t direct_cursor_at;
    _Atomic uint64_t direct_generation;
    int scanout_log;
    uint32_t scanout_detail, scanout_coverage[4];
    uint64_t scanout_ms;
    int scanout_interactive;
    char last_scanout_pipe[128];
    /* counters */
    uint64_t screen_syncs;
    uint64_t screen_sync_mapping, screen_sync_gen;
    /* a swapped frame the checks in capture_scanout held back: shown anyway once nothing newer came for a while, or a
       page that stops changing (Setup Assistant after a slide) stays on the frame before it */
    uint64_t held_mapping, held_ms, held_shown;
    int forcing_scanout;
    int nan_pass_left, nan_pass_told; /* debugging: render passes still to check for NaN output, and found */
    int nan_left;                 /* debugging (SPIRV_DIR/dispatchlog at boot): dispatches still to check for NaN output */
    struct NanCheck { VkBuffer buf; VkDeviceMemory mem; void *map; uint64_t seq, serial; uint32_t w, h, bpp; VkFormat f; int quiet; char name[240]; } nan_check[16];
    uint32_t nan_pending;
    uint64_t exec_summaries, written_back;
    pthread_mutex_t gpu_lock;  /* the GPU side's work (submits) against the frame poll */
    uint64_t task_execs[16];
    uint32_t task_channel[16];
    char sum_ring[24][300];
    uint64_t exec_serial, over_refreshes, invalidated, synchronized, info_answered, info_unanswered;
    uint64_t dispatches, dispatches_skipped, compute_pipelines;
    uint64_t compiled_on_device, failed_libs[128];
    uint32_t nfailed_libs;
    Obj *dump_obj; /* debugging: a texture to write out once this exec is done */
    struct { uint32_t op, ch, len, stamp; uint64_t ms; } last_ops[32]; /* debugging: the last commands, for a stall */
    uint32_t nlast;
    uint64_t last_submit_ms;
    int stall_told;
    int dumped;
    double compile_ms;
    uint64_t execs, passes, draws, draws_skipped, pipelines, pipeline_failures, skipped_encoders;
    _Atomic uint64_t swaps;
    uint64_t skip_why[6]; /* no pass, no pipeline, broken pipeline, no variant, points/lines, no index buffer */
    int trace_left;
    uint64_t prims[8], drawn_to[8], objects_replaced, buffer_bytes, surfaces_unmapped, blits, blits_skipped;
    time_t started, last_log, last_shot;
} HvVulkan;

/* Vulkan 1.3 calls: libvulkan.so for API 29 does not export them, the device gives them. */
static PFN_vkCmdBeginRendering cmd_begin_rendering;
static PFN_vkCmdEndRendering cmd_end_rendering;
static PFN_vkCmdSetPrimitiveTopology cmd_set_topology;
static PFN_vkCmdSetCullMode cmd_set_cull;
static PFN_vkCmdSetFrontFace cmd_set_front;
static PFN_vkCmdSetDepthTestEnable cmd_depth_test;
static PFN_vkCmdSetDepthWriteEnable cmd_depth_write;
static PFN_vkCmdSetDepthCompareOp cmd_depth_compare;
static PFN_vkCmdSetStencilTestEnable cmd_stencil_test;
static PFN_vkCmdSetStencilOp cmd_stencil_op;
static VkFormat s8_format = VK_FORMAT_D32_SFLOAT_S8_UINT, d24s8_format = VK_FORMAT_D32_SFLOAT_S8_UINT;

static void say(HvVulkan *v, const char *fmt, ...) {
    (void)v;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "trilith: vulkan: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

static uint32_t memtype(HvVulkan *v, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < v->memprops.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (v->memprops.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
}

static int make_buffer(HvVulkan *v, VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *b, VkDeviceMemory *m, void **map) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size ? size : 16, .usage = usage};
    if (vkCreateBuffer(v->dev, &bi, NULL, b) != VK_SUCCESS) return -1;
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(v->dev, *b, &r);
    uint32_t t = memtype(v, r.memoryTypeBits,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (t == UINT32_MAX) t = memtype(v, r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size, .memoryTypeIndex = t};
    if (t == UINT32_MAX || vkAllocateMemory(v->dev, &ai, NULL, m) != VK_SUCCESS) {
        vkDestroyBuffer(v->dev, *b, NULL);
        *b = VK_NULL_HANDLE;
        return -1;
    }
    if (vkBindBufferMemory(v->dev, *b, *m, 0) != VK_SUCCESS ||
        (map && vkMapMemory(v->dev, *m, 0, VK_WHOLE_SIZE, 0, map) != VK_SUCCESS)) {
        vkDestroyBuffer(v->dev, *b, NULL);
        vkFreeMemory(v->dev, *m, NULL);
        *b = VK_NULL_HANDLE;
        *m = VK_NULL_HANDLE;
        return -1;
    }
    return 0;
}

static VkFormat vk_format(uint32_t mtl) {
    switch (mtl) {
    case 1: case 10: return VK_FORMAT_R8_UNORM; /* A8 reads as R8 */
    case 11: return VK_FORMAT_R8_SRGB;
    case 30: return VK_FORMAT_R8G8_UNORM;
    case 70: return VK_FORMAT_R8G8B8A8_UNORM;
    case 71: return VK_FORMAT_R8G8B8A8_SRGB;
    case 80: return VK_FORMAT_B8G8R8A8_UNORM;
    case 81: return VK_FORMAT_B8G8R8A8_SRGB;
    case 20: return VK_FORMAT_R16_UNORM;
    case 25: return VK_FORMAT_R16_SFLOAT;
    case 60: return VK_FORMAT_R16G16_UNORM;
    case 65: return VK_FORMAT_R16G16_SFLOAT;
    case 110: return VK_FORMAT_R16G16B16A16_UNORM;
    case 115: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 55: return VK_FORMAT_R32_SFLOAT;
    case 53: return VK_FORMAT_R32_UINT;
    case 105: return VK_FORMAT_R32G32_SFLOAT;
    case 125: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 90: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 94: case 552: case 554: return VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    case 553: case 555: return VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    case 92: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 252: return VK_FORMAT_D32_SFLOAT;
    case 260: case 261: return VK_FORMAT_D32_SFLOAT_S8_UINT; /* Depth32Float_Stencil8, X32_Stencil8 */
    case 250: return VK_FORMAT_D16_UNORM;
    case 253: return s8_format; /* Stencil8: S8 where the GPU has it, else D32S8 */
    case 255: case 262: return d24s8_format; /* Depth24Unorm_Stencil8, X24_Stencil8 */
    default: return VK_FORMAT_UNDEFINED;
    }
}

static uint32_t format_bytes(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SRGB: return 1;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SFLOAT: return 2;
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
    default: return 4;
    }
}

static int has_depth(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D24_UNORM_S8_UINT;
}
static int has_stencil(VkFormat f) { return f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT; }
static int is_depth(VkFormat f) { return has_depth(f) || has_stencil(f); } /* a depth and/or stencil format */
static VkImageAspectFlags ds_aspect(VkFormat f) {
    return (has_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (has_stencil(f) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
}

static int storage_ok(HvVulkan *v, VkFormat f) { /* the format can be a storage image (Metal's write textures) */
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(v->phys, f, &fp);
    return !!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
}

/* The format a write texture is stored through: itself, or for BGRA8 (which Adreno cannot store to) RGBA8,
   the same bits with red and blue swapped, which the shader undoes (air2spv's swap_rb). */
static VkFormat storage_format(HvVulkan *v, VkFormat f) {
    if (storage_ok(v, f)) return f;
    if ((f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB) && storage_ok(v, VK_FORMAT_R8G8B8A8_UNORM)) return VK_FORMAT_R8G8B8A8_UNORM;
    return VK_FORMAT_UNDEFINED;
}

static int make_image_samples(HvVulkan *v, VkFormat f, uint32_t w, uint32_t h, uint32_t mips, uint32_t samples, VkImage *img,
                              VkDeviceMemory *mem);
static int make_image(HvVulkan *v, VkFormat f, uint32_t w, uint32_t h, uint32_t mips, VkImage *img, VkDeviceMemory *mem) {
    return make_image_samples(v, f, w, h, mips, 1, img, mem);
}
static int make_image_samples(HvVulkan *v, VkFormat f, uint32_t w, uint32_t h, uint32_t mips, uint32_t samples, VkImage *img,
                              VkDeviceMemory *mem) {
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f,
                            .extent = {w ? w : 1, h ? h : 1, 1}, .mipLevels = samples > 1 ? 1 : mips ? mips : 1, .arrayLayers = 1,
                            .samples = samples > 1 ? (VkSampleCountFlagBits)samples : VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                     (samples <= 1 && !is_depth(f) && !storage_ok(v, f) && storage_format(v, f) ? VK_IMAGE_CREATE_EXTENDED_USAGE_BIT : 0),
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                     (is_depth(f) ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                                     (samples <= 1 && !is_depth(f) && storage_format(v, f) ? VK_IMAGE_USAGE_STORAGE_BIT : 0),
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    if (vkCreateImage(v->dev, &ii, NULL, img) != VK_SUCCESS) return -1;
    VkMemoryRequirements r;
    vkGetImageMemoryRequirements(v->dev, *img, &r);
    uint32_t t = memtype(v, r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size, .memoryTypeIndex = t};
    if (t == UINT32_MAX || vkAllocateMemory(v->dev, &ai, NULL, mem) != VK_SUCCESS) {
        vkDestroyImage(v->dev, *img, NULL);
        return -1;
    }
    vkBindImageMemory(v->dev, *img, *mem, 0);
    return 0;
}

/* storage: a view for a write texture (the image and this format must both allow storage); otherwise the view
   leaves storage out, which the image may have and this format may not */
static VkImageView make_view_for(HvVulkan *v, VkImage img, VkFormat f, uint32_t level, int storage) {
    VkImageViewUsageCreateInfo uci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                      .usage = storage ? VK_IMAGE_USAGE_STORAGE_BIT
                                                       : VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                                             (is_depth(f) ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)};
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .pNext = &uci, .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                .format = f,
                                .subresourceRange = {has_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : has_stencil(f) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
                                                     level, 1, 0, 1}};
    VkImageView view = VK_NULL_HANDLE;
    vkCreateImageView(v->dev, &vi, NULL, &view);
    return view;
}
static VkImageView make_view(HvVulkan *v, VkImage img, VkFormat f, uint32_t level) { return make_view_for(v, img, f, level, 0); }

/* The view a shader samples: an A8 texture's moves its one channel to alpha (Metal reads A8 as (0, 0, 0, a);
   as plain R8 it read (a, 0, 0, 1), and text came out as black boxes). */
static VkImageView sampled_view(HvVulkan *v, struct Obj *o);

/* Synchronize GPU stages (graphics, compute, transfer) without stalling host/top-of-pipe unnecessarily. */
static void barrier(HvVulkan *v) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                         VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDEX_READ_BIT};
    vkCmdPipelineBarrier(v->cb,
                         VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

static void rendering_begin(HvVulkan *v, const VkRenderingInfo *ri) {
    v->resume = *ri;
    memcpy(v->resume_ca, ri->pColorAttachments, ri->colorAttachmentCount * sizeof *v->resume_ca);
    for (uint32_t i = 0; i < ri->colorAttachmentCount; i++)
        if (v->resume_ca[i].imageView) v->resume_ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    v->resume.pColorAttachments = v->resume_ca;
    if (ri->pDepthAttachment) v->resume_da = *ri->pDepthAttachment, v->resume_da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, v->resume.pDepthAttachment = &v->resume_da;
    if (ri->pStencilAttachment)
        v->resume_sa = *ri->pStencilAttachment, v->resume_sa.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, v->resume.pStencilAttachment = &v->resume_sa;
    cmd_begin_rendering(v->cb, ri);
    v->rendering = 1;
}
static void rendering_end(HvVulkan *v) {
    if (v->rendering) cmd_end_rendering(v->cb);
    v->rendering = 0;
}
static void rendering_resume(HvVulkan *v) {
    cmd_begin_rendering(v->cb, &v->resume);
    v->rendering = 1;
}

static void drain_in_flight(HvVulkan *v);
static void bind_slot(HvVulkan *v, uint32_t idx);

static void oneshot_begin(HvVulkan *v, int *was) {
    *was = v->recording;
    if (*was) {
        v->nest++;
        if (v->rendering) rendering_end(v), v->paused = 1; /* resumed by the outermost oneshot_end */
        return;
    }
    drain_in_flight(v);
    bind_slot(v, v->cur_slot);
    vkResetCommandBuffer(v->cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(v->cb, &bi);
    v->recording = 1;
}
static VkResult oneshot_end(HvVulkan *v, int was) {
    if (was) {
        if (--v->nest == 0 && v->paused) barrier(v), rendering_resume(v), v->paused = 0;
        return VK_SUCCESS;
    }
    vkEndCommandBuffer(v->cb);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->cb};
    vkResetFences(v->dev, 1, &v->fence);
    VkResult result = vkQueueSubmit(v->queue, 1, &si, v->fence);
    if (result == VK_SUCCESS) result = vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, 2000000000ull);
    v->recording = 0;
    return result;
}

/* An image's first use: from UNDEFINED to GENERAL, where it then stays; colour images start cleared. */
static void to_general(HvVulkan *v, VkImage img, VkFormat f) {
    int was;
    oneshot_begin(v, &was);
    VkImageMemoryBarrier ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = 0,
                               .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img,
                               .subresourceRange = {is_depth(f) ? ds_aspect(f) : VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                                    VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    vkCmdPipelineBarrier(v->cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &ib);
    if (!is_depth(f)) {
        VkClearColorValue zero = {{0, 0, 0, 0}};
        VkImageSubresourceRange rr = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        vkCmdClearColorImage(v->cb, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rr);
        barrier(v);
    } else {
        VkClearDepthStencilValue ds = {1.0f, 0};
        VkImageSubresourceRange rr = {ds_aspect(f), 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        vkCmdClearDepthStencilImage(v->cb, img, VK_IMAGE_LAYOUT_GENERAL, &ds, 1, &rr);
        barrier(v);
    }
    oneshot_end(v, was);
}

/* ---- Freeing, once the GPU no longer uses them ---- */
enum { G_IMAGE, G_VIEW, G_BUFFER, G_MEMORY, G_SAMPLER, G_PIPE };

static void destroy_pipe(HvVulkan *v, Pipe *p) {
    while (p->variants) {
        Variant *x = p->variants;
        p->variants = x->next;
        if (x->pipeline) vkDestroyPipeline(v->dev, x->pipeline, NULL);
        free(x);
    }
    if (p->layout) vkDestroyPipelineLayout(v->dev, p->layout, NULL);
    if (p->set_layout) vkDestroyDescriptorSetLayout(v->dev, p->set_layout, NULL);
    if (p->fs) vkDestroyShaderModule(v->dev, p->fs, NULL);
    if (p->vs) vkDestroyShaderModule(v->dev, p->vs, NULL);
    free(p);
}
static void bury(HvVulkan *v, int type, uint64_t h) {
    if (!h) return;
    ExecSlot *slot = &v->slots[v->cur_slot];
    if (slot->ngrave == sizeof slot->grave / sizeof slot->grave[0]) return; /* full: leaked rather than freed in use */
    slot->grave[slot->ngrave].type = type, slot->grave[slot->ngrave].h = h;
    slot->ngrave++;
}
static void dig_slot(HvVulkan *v, ExecSlot *slot) { /* after fence wait, or when slot is idle */
    for (uint32_t i = 0; i < slot->ngrave; i++) {
        uint64_t h = slot->grave[i].h;
        switch (slot->grave[i].type) {
        case G_IMAGE: vkDestroyImage(v->dev, (VkImage)h, NULL); break;
        case G_VIEW: vkDestroyImageView(v->dev, (VkImageView)h, NULL); break;
        case G_BUFFER: vkDestroyBuffer(v->dev, (VkBuffer)h, NULL); break;
        case G_MEMORY: vkFreeMemory(v->dev, (VkDeviceMemory)h, NULL); break;
        case G_SAMPLER: vkDestroySampler(v->dev, (VkSampler)h, NULL); break;
        case G_PIPE: destroy_pipe(v, (Pipe *)h); break;
        }
    }
    slot->ngrave = 0;
}
static void dig(HvVulkan *v) {
    dig_slot(v, &v->slots[v->cur_slot]);
}
static void bind_slot(HvVulkan *v, uint32_t idx) {
    v->cur_slot = idx;
    ExecSlot *slot = &v->slots[idx];
    v->cb = slot->cb;
    v->fence = slot->fence;
    v->dpool = slot->dpool;
    v->arena = slot->arena;
    v->arena_map = slot->arena_map;
    v->arena_used = 0;
}
static void wait_slot(HvVulkan *v, uint32_t idx) {
    pthread_mutex_lock(&v->comp_lock);
    while (v->slots[idx].in_flight) pthread_cond_wait(&v->comp_cv, &v->comp_lock);
    pthread_mutex_unlock(&v->comp_lock);
}
static void drain_in_flight(HvVulkan *v) {
    pthread_mutex_lock(&v->comp_lock);
    while (v->comp_count > 0) pthread_cond_wait(&v->comp_cv, &v->comp_lock);
    pthread_mutex_unlock(&v->comp_lock);
}
static void wait_for_seq(HvVulkan *v, uint64_t target_seq) {
    if (atomic_load_explicit(&v->completed_seq, memory_order_acquire) >= target_seq) return;
    pthread_mutex_lock(&v->comp_lock);
    while (atomic_load_explicit(&v->completed_seq, memory_order_acquire) < target_seq && v->comp_count > 0)
        pthread_cond_wait(&v->comp_cv, &v->comp_lock);
    pthread_mutex_unlock(&v->comp_lock);
}
/* A synchronous command can finish replay while an earlier exec on its channel
   is still on the GPU. Publish its stamp with that exec's fence. */
static void complete_in_channel_order(HvVulkan *v, HvPvgLite *lite, uint32_t ch, uint32_t stamp) {
    pthread_mutex_lock(&v->comp_lock);
    ExecSlot *latest = NULL;
    for (uint32_t i = 0; i < EXEC_SLOTS; i++) {
        ExecSlot *slot = &v->slots[i];
        if (slot->in_flight && slot->channel == ch && (!latest || slot->sequence > latest->sequence))
            latest = slot;
    }
    if (latest) {
        if ((int32_t)(stamp - latest->completion_stamp) > 0) latest->completion_stamp = stamp;
    } else {
        hv_pvg_lite_complete(lite, ch, stamp);
    }
    pthread_mutex_unlock(&v->comp_lock);
}

static void *comp_worker(void *opaque) {
    HvVulkan *v = opaque;
    for (;;) {
        pthread_mutex_lock(&v->comp_lock);
        while (v->comp_count == 0 && !v->comp_stop) pthread_cond_wait(&v->comp_cv, &v->comp_lock);
        if (v->comp_count == 0 && v->comp_stop) {
            pthread_mutex_unlock(&v->comp_lock);
            break;
        }
        CompleteItem item = v->comp_q[v->comp_head];
        v->comp_head = (v->comp_head + 1) % 32;
        pthread_mutex_unlock(&v->comp_lock);
        ExecSlot *slot = &v->slots[item.slot];
        VkResult r = vkWaitForFences(v->dev, 1, &slot->fence, VK_TRUE, 5000000000ull);
        if (r != VK_SUCCESS) {
            static int told;
            if (told++ < 10) say(v, "async wait: %d", r);
        }
        dig_slot(v, slot);
        pthread_mutex_lock(&v->comp_lock);
        hv_pvg_lite_complete(item.lite, slot->channel, slot->completion_stamp);
        atomic_store_explicit(&v->completed_seq, slot->sequence, memory_order_release);
        slot->in_flight = 0;
        v->comp_count--;
        pthread_cond_broadcast(&v->comp_cv);
        pthread_mutex_unlock(&v->comp_lock);
    }
    return NULL;
}

static void surf_free(HvVulkan *v, Surf *s) {
    bury(v, G_IMAGE, (uint64_t)s->image), bury(v, G_MEMORY, (uint64_t)s->memory);
    bury(v, G_BUFFER, (uint64_t)s->staging), bury(v, G_MEMORY, (uint64_t)s->staging_memory);
    free(s);
}
static void surf_release(HvVulkan *v, Surf *s) {
    if (--s->refs <= 0 && s->unmapped) surf_free(v, s);
}

static void synchronize(HvVulkan *v, const uint32_t *a, uint32_t n);
static uint32_t mip_extent(uint32_t size, uint32_t level) {
    return level >= 32 || !(size >> level) ? 1 : size >> level;
}

static VkImageView sampled_view(HvVulkan *v, Obj *o) {
    VkComponentMapping map = o->sample_components;
    if (o->a8 && o->format == VK_FORMAT_R8_UNORM)
        map = (VkComponentMapping){VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO,
                                   VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_R};
    if (!o->image || (o->mips <= 1 && !(map.r | map.g | map.b | map.a))) return o->view;
    if (!o->a8_view) {
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = o->image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                    .format = o->format, .components = map,
                                    .subresourceRange = {has_depth(o->format) ? VK_IMAGE_ASPECT_DEPTH_BIT : has_stencil(o->format) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
                                                         o->base_mip, o->mips ? o->mips : 1, 0, 1}};
        VkImageViewUsageCreateInfo uci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
        vi.pNext = &uci;
        if (vkCreateImageView(v->dev, &vi, NULL, &o->a8_view) != VK_SUCCESS) o->a8_view = VK_NULL_HANDLE;
    }
    return o->a8_view ? o->a8_view : o->view;
}

static VkComponentMapping texture_swizzle(const uint8_t *s) {
    static const VkComponentSwizzle channels[] = {
        VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_R,
        VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A,
    };
    if (!(s[0] | s[1] | s[2] | s[3]) || s[0] > 5 || s[1] > 5 || s[2] > 5 || s[3] > 5 ||
        (s[0] == 2 && s[1] == 3 && s[2] == 4 && s[3] == 5)) return (VkComponentMapping){0};
    return (VkComponentMapping){channels[s[0]], channels[s[1]], channels[s[2]], channels[s[3]]};
}

static int g_win_seen; /* debugging the stall: the window has been drawn */

/* ---- Guest memory ---- */
static void guest_buffer_copy(HvVulkan *v, uint32_t task, Obj *o, int to_guest) {
    int changed = 0;
    int waited = 0;
    uint64_t wait_seq = o->gpu_use_seq > v->submit_seq ? v->submit_seq : o->gpu_use_seq;
    if (!to_guest && o->gpu_wrote) {
        wait_for_seq(v, wait_seq);
        waited = 1;
    }
    uint64_t n = (o->length + 0x3fff) >> 14;
    uint32_t stack[256], *pages = n <= 256 ? stack : malloc(n * 4);
    if (!pages) return;
    hv_pvg_lite_task_pages(v->lite, task, o->vpage, n, pages);
    for (uint64_t i = 0; i < n; i++) {
        uint8_t *src = pages[i] ? hv_pvg_lite_page(v->lite, pages[i]) : NULL;
        uint64_t len = o->length - (i << 14) < 0x4000 ? o->length - (i << 14) : 0x4000;
        if (!src) {
            if (!to_guest && !o->uploaded) memset((uint8_t *)o->map + (i << 14), 0, len);
            continue;
        }
        if (to_guest) memcpy(src, (uint8_t *)o->map + (i << 14), len);
        else {
            uint8_t *dst = (uint8_t *)o->map + (i << 14);
            if (!o->uploaded) {
                memcpy(dst, src, len);
                changed = 1;
            } else if (memcmp(dst, src, len) != 0) {
                if (!waited) {
                    wait_for_seq(v, wait_seq);
                    waited = 1;
                }
                memcpy(dst, src, len);
                changed = 1;
            }
        }
    }
    if (!to_guest && changed) o->version++;
    if (pages != stack) free(pages);
}

/* Shared guest buffers (uniforms, matrices, vertices) are written by the guest CPU without
   always setting resource flag 1 (on Apple Silicon they map guest RAM directly). */
/* Debugging (SPIRV_DIR/stalecheck): when a buffer about to be used is not brought from guest memory, does our copy
   differ from it (a draw from stale bytes)? Counted by reason, logged every 15 s. */
static uint64_t stale_count[3], stale_checked[3], stale_bytes[3];
static int stale_on = -1;
static void stale_check(HvVulkan *v, uint32_t task, Obj *o, int why) {
    if (stale_on < 0) {
        char f[600];
        snprintf(f, sizeof f, "%s/stalecheck", v->spirv_dir);
        stale_on = access(f, F_OK) == 0;
    }
    if (!stale_on || !o->vpage) return;
    uint64_t n = (o->length + 0x3fff) >> 14;
    uint32_t stack[256], *pages = n <= 256 ? stack : malloc(n * 4);
    if (!pages) return;
    hv_pvg_lite_task_pages(v->lite, task, o->vpage, n, pages);
    uint64_t diff = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint8_t *src = pages[i] ? hv_pvg_lite_page(v->lite, pages[i]) : NULL;
        uint64_t len = o->length - (i << 14) < 0x4000 ? o->length - (i << 14) : 0x4000;
        if (src && memcmp((uint8_t *)o->map + (i << 14), src, len)) diff += len;
    }
    if (pages != stack) free(pages);
    stale_checked[why]++;
    if (diff) stale_count[why]++, stale_bytes[why] += diff;
}

static void refresh_buffer(HvVulkan *v, uint32_t task, Obj *o, int force) {
    if (!o || o->kind != 1 || !o->map) return;
    if (!force && o->copied_exec != v->exec_serial && (o->gpu_wrote || o->length > (4u << 20)))
        stale_check(v, task, o, o->gpu_wrote ? 0 : 1);
    if (!force && (o->gpu_wrote || o->copied_exec == v->exec_serial || o->length > (4u << 20))) return;
    guest_buffer_copy(v, task, o, 0);
    o->copied_exec = v->exec_serial;
    o->host_stale = 0;
    if (force) o->gpu_wrote = 0;
}

/* Copy one row of guest surface memory across 16 KB guest pages into/out of a host buffer. */
static void surface_row_copy(HvVulkan *v, const uint32_t *pages, uint64_t at, uint64_t row_bytes, uint8_t *host, int to_guest) {
    uint64_t done = 0;
    while (done < row_bytes) {
        uint64_t g = at + done, in_page = 0x4000 - (g & 0x3fff), k = row_bytes - done < in_page ? row_bytes - done : in_page;
        uint32_t pg = pages[g >> 14];
        uint8_t *p = (pg & 1) ? hv_pvg_lite_phys(v->lite, ((uint64_t)(pg & ~1u) << 12) + (g & 0x3fff), k) : NULL;
        if (p) {
            if (to_guest) memcpy(p, host + done, k);
            else memcpy(host + done, p, k);
        } else if (!to_guest) {
            memset(host + done, 0, k);
        }
        done += k;
    }
}

/* A surface's bytes between guest memory and its staging buffer. */
static void surface_copy(HvVulkan *v, Surf *s, int to_guest) {
    if (s->plane == SURFACE_X420_RGB) return;
    const uint8_t *desc = hv_pvg_lite_surface(v->lite, (uint32_t)s->mapping);
    if (!desc) return;
    uint32_t list;
    memcpy(&list, desc, 4);
    uint64_t n = s->length >> 14;
    const uint32_t *pages = (list & 1) ? hv_pvg_lite_phys(v->lite, (uint64_t)(list & ~1u) << 12, n * 4) : NULL;
    if (!pages) return;
    uint64_t row_bytes = (uint64_t)s->w * s->bpp;
    for (uint32_t y = 0; y < s->h; y++)
        surface_row_copy(v, pages, s->first + (uint64_t)y * s->row, row_bytes,
                         (uint8_t *)s->staging_map + (uint64_t)y * row_bytes, to_guest);
}

/* A hash of a surface's guest bytes, to see when the CPU drew into it: on Metal the
   surface and the texture over it are the same memory, and the guest does not say. */
static uint64_t surface_hash(HvVulkan *v, Surf *s) {
    const uint8_t *desc = hv_pvg_lite_surface(v->lite, (uint32_t)s->mapping);
    uint32_t list;
    if (!desc) return 0;
    memcpy(&list, desc, 4);
    uint64_t n = s->length >> 14, h = 0xcbf29ce484222325ull;
    const uint32_t *pages = (list & 1) ? hv_pvg_lite_phys(v->lite, (uint64_t)(list & ~1u) << 12, n * 4) : NULL;
    if (!pages) return 0;
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t *pg = (pages[i] & 1) ? hv_pvg_lite_phys(v->lite, (uint64_t)(pages[i] & ~1u) << 12, 0x4000) : NULL;
        if (!pg) continue;
        /* every word of small surfaces (a glyph added to a 512x512 cache is a few bytes), fewer of big ones */
        uint32_t step = s->length <= (1u << 20) ? 1 : s->length <= (8u << 20) ? 16 : 64;
        for (uint32_t k = 0; k < 0x4000 / 4; k += step) h = (h ^ pg[k]) * 0x100000001b3ull;
    }
    return h;
}

/* Different IOSurfaces can share their first page. Only copy between
   mappings when their entire backing and row layout agree. */
static int same_surface_backing(HvVulkan *v, const Surf *a, const Surf *b) {
    if (a->unmapped || b->unmapped || !a->first_phys || a->first_phys != b->first_phys ||
        a->length != b->length || (a->plane == b->plane && a->row != b->row)) return 0;
    const uint8_t *ad = hv_pvg_lite_surface(v->lite, (uint32_t)a->mapping);
    const uint8_t *bd = hv_pvg_lite_surface(v->lite, (uint32_t)b->mapping);
    if (!ad || !bd) return 0;
    uint32_t alist, blist;
    memcpy(&alist, ad, sizeof alist);
    memcpy(&blist, bd, sizeof blist);
    if (!(alist & blist & 1)) return 0;
    size_t bytes = (a->length >> 14) * sizeof(uint32_t);
    const void *ap = hv_pvg_lite_phys(v->lite, (uint64_t)(alist & ~1u) << 12, bytes);
    const void *bp = hv_pvg_lite_phys(v->lite, (uint64_t)(blist & ~1u) << 12, bytes);
    return ap && bp && memcmp(ap, bp, bytes) == 0;
}

static Surf *surface_plane(HvVulkan *v, uint64_t mapping, uint16_t plane) {
    for (Surf *s = v->surfaces; s; s = s->next)
        if (s->mapping == mapping && s->plane == plane) return s;
    const uint8_t *desc = hv_pvg_lite_surface(v->lite, (uint32_t)mapping);
    if (!desc) return NULL;
    Surf *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->mapping = mapping;
    s->plane = plane;
    uint64_t w, h;
    uint32_t first;
    memcpy(&s->fourcc, desc + 4, 4), memcpy(&s->alloc, desc + 0x18, 8), memcpy(&w, desc + 0x20, 8), memcpy(&h, desc + 0x28, 8);
    memcpy(&s->row, desc + 0x30, 8), memcpy(&first, desc + 0x60, 4);
    s->first = first;
    s->length = (s->alloc + s->first + 0x3fff) & ~0x3fffull;
    uint64_t plane0_bpe = 2;
    if (desc[0x3e] >= 2 && !hv_pvg_lite_old_driver(v->lite)) {
        if (plane != SURFACE_X420_RGB && (plane >= desc[0x3e] || plane >= 4)) { free(s); return NULL; }
        const uint8_t *p = desc + 0x80 + (plane == SURFACE_X420_RGB ? 0 : plane) * 0x80;
        uint64_t offset;
        uint16_t bpe;
        memcpy(&offset, p + 8, 8);
        memcpy(&w, p + 0x20, 8), memcpy(&h, p + 0x28, 8);
        memcpy(&s->row, p + 0x30, 8), memcpy(&bpe, p + 0x38, 2);
        if (offset >= s->alloc) { free(s); return NULL; }
        s->first += offset;
        plane0_bpe = bpe ? bpe : 1;
        int chroma = plane == 1;
        if (bpe == 1 && !chroma) s->format = VK_FORMAT_R8_UNORM, s->bpp = 1;
        if (bpe == 2) s->format = chroma ? VK_FORMAT_R8G8_UNORM : VK_FORMAT_R16_UNORM, s->bpp = 2;
        if (bpe == 4 && chroma) s->format = VK_FORMAT_R16G16_UNORM, s->bpp = 4;
        if (plane == SURFACE_X420_RGB) s->format = VK_FORMAT_R8G8B8A8_UNORM, s->bpp = 4;
    } else if (plane) { free(s); return NULL; }
    else if (s->fourcc == 0x52476841) s->format = VK_FORMAT_R16G16B16A16_SFLOAT, s->bpp = 8; /* 'RGhA' */
    else if (s->fourcc == 0x42475241) s->format = VK_FORMAT_B8G8R8A8_UNORM, s->bpp = 4;      /* 'BGRA' */
    else if (s->fourcc == 0x52474241) s->format = VK_FORMAT_R8G8B8A8_UNORM, s->bpp = 4;      /* 'RGBA' */
    else if (s->fourcc == 0x6c313072 || s->fourcc == 0x6c313061) s->format = VK_FORMAT_A2R10G10B10_UNORM_PACK32, s->bpp = 4; /* 'l10r' */
    s->w = (uint32_t)w, s->h = (uint32_t)h;
    if (!s->bpp && desc[0x3e] < 2 && s->w && s->row >= s->w) { /* another format (glyph caches, masks...): by its bytes per pixel; the
                                                textures over it say the exact format through their views */
        uint64_t b = s->row / s->w;
        s->bpp = b == 1 || b == 2 || b == 4 || b == 8 ? (uint32_t)b : 0;
        s->format = b == 1 ? VK_FORMAT_R8_UNORM : b == 2 ? VK_FORMAT_R8G8_UNORM : b == 4 ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R16G16B16A16_SFLOAT;
    }
    uint64_t row_bytes = w * (plane == SURFACE_X420_RGB ? plane0_bpe : s->bpp);
    if (!s->bpp || !w || !h || w > 8192 || h > 8192 ||
        s->row < row_bytes || s->first >= s->length || row_bytes > s->length - s->first ||
        h - 1 > (s->length - s->first - row_bytes) / s->row ||
        make_image(v, s->format, s->w, s->h, 1, &s->image, &s->memory)) {
        say(v, "surface %llu (%ux%u fourcc %08x row %llu) not made", (unsigned long long)mapping, s->w, s->h, s->fourcc, (unsigned long long)s->row);
        free(s);
        return NULL;
    }
    to_general(v, s->image, s->format);
    s->next = v->surfaces, v->surfaces = s;
    {
        uint32_t list = 0;
        memcpy(&list, desc, 4);
        const uint32_t *pages = (list & 1) ? hv_pvg_lite_phys(v->lite, (uint64_t)(list & ~1u) << 12, 4) : NULL;
        uint32_t first_phys = pages ? (pages[0] & ~1u) : 0;
        s->first_phys = first_phys;
        if (first_phys) {
            for (Surf *other = v->surfaces; other; other = other->next) {
                if (other == s || other->plane != s->plane || other->fourcc != s->fourcc ||
                    other->w != s->w || other->h != s->h || other->first != s->first) continue;
                if (same_surface_backing(v, s, other)) {
                    static int told_alias;
                    if (told_alias++ < 16)
                        say(v, "surface %llu shares physical page %x with surface %llu (%ux%u fourcc %08x plane %u)",
                            (unsigned long long)s->mapping, first_phys, (unsigned long long)other->mapping, s->w, s->h, s->fourcc, s->plane);
                    if (other->gpu_owned && other->image && s->image && other->format == s->format) {
                        int was;
                        oneshot_begin(v, &was);
                        barrier(v);
                        VkImageCopy ic = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                          .extent = {s->w, s->h, 1}};
                        vkCmdCopyImage(v->cb, other->image, VK_IMAGE_LAYOUT_GENERAL, s->image, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
                        barrier(v);
                        if (oneshot_end(v, was) == VK_SUCCESS) s->gpu_owned = 1, s->uploaded = 1, s->gpu_gen++;
                    }
                    break;
                }
            }
        }
    }
    say(v, "surface %llu: %ux%u fourcc %c%c%c%c, %u bytes a pixel", (unsigned long long)mapping, s->w, s->h, desc[7], desc[6], desc[5], desc[4], s->bpp);
    if (desc[0x3e] >= 2) say(v, "surface %llu plane %u: %ux%u row %llu, Vulkan format %u",
                              (unsigned long long)mapping, plane, s->w, s->h, (unsigned long long)s->row, s->format);
    return s;
}

static Surf *surface(HvVulkan *v, uint64_t mapping) {
    return surface_plane(v, mapping, 0);
}

static uint8_t surface_plane_count(HvVulkan *v, uint64_t mapping) {
    const uint8_t *desc = hv_pvg_lite_surface(v->lite, (uint32_t)mapping);
    return desc && !hv_pvg_lite_old_driver(v->lite) && desc[0x3e] >= 2 ? desc[0x3e] : 1;
}

static uint16_t texture_plane(HvVulkan *v, uint64_t mapping, uint16_t plane, VkFormat format) {
    if (surface_plane_count(v, mapping) < 2) return 0;
    if (plane) return plane;
    return format == VK_FORMAT_R8G8_UNORM || format == VK_FORMAT_R16G16_UNORM ? 1 : 0;
}

static int is_biplanar_video(uint32_t fourcc) {
    return fourcc == 0x34323076 || fourcc == 0x34323066 || /* 420v, 420f */
           fourcc == 0x78343230 || fourcc == 0x78663230;   /* x420, xf20 */
}

static int video_plane_needs_writeback(const Surf *s) {
    return s->plane < 2 && is_biplanar_video(s->fourcc);
}

static uint8_t video_channel(int value) {
    value = (value + 2048) >> 12;
    return value < 0 ? 0 : value > 255 ? 255 : (uint8_t)value;
}

#ifdef __aarch64__
/* Eight pixels to RGBA, as video_channel does one: y_lo/y_hi the luma already biased and scaled, cb4/cr4 the
   chroma of the four pixel pairs, and the caller's Q12 factors (8-bit or 10-bit, full or video range). */
static inline void video_rgba8(uint8_t *dst, int32x4_t y_lo, int32x4_t y_hi, int32x4_t cb4, int32x4_t cr4,
                               int r_cr, int g_cb, int g_cr, int b_cb) {
    const int32x4_t k2048 = vdupq_n_s32(2048);
    int32x4_t cb_lo = vzip1q_s32(cb4, cb4), cb_hi = vzip2q_s32(cb4, cb4);
    int32x4_t cr_lo = vzip1q_s32(cr4, cr4), cr_hi = vzip2q_s32(cr4, cr4);
    int32x4_t r_lo = vshrq_n_s32(vaddq_s32(vaddq_s32(y_lo, vmulq_n_s32(cr_lo, r_cr)), k2048), 12);
    int32x4_t r_hi = vshrq_n_s32(vaddq_s32(vaddq_s32(y_hi, vmulq_n_s32(cr_hi, r_cr)), k2048), 12);
    int32x4_t g_lo = vshrq_n_s32(vaddq_s32(vsubq_s32(vsubq_s32(y_lo, vmulq_n_s32(cb_lo, g_cb)), vmulq_n_s32(cr_lo, g_cr)), k2048), 12);
    int32x4_t g_hi = vshrq_n_s32(vaddq_s32(vsubq_s32(vsubq_s32(y_hi, vmulq_n_s32(cb_hi, g_cb)), vmulq_n_s32(cr_hi, g_cr)), k2048), 12);
    int32x4_t b_lo = vshrq_n_s32(vaddq_s32(vaddq_s32(y_lo, vmulq_n_s32(cb_lo, b_cb)), k2048), 12);
    int32x4_t b_hi = vshrq_n_s32(vaddq_s32(vaddq_s32(y_hi, vmulq_n_s32(cb_hi, b_cb)), k2048), 12);
    uint8x8x4_t rgba = {{
        vqmovun_s16(vcombine_s16(vqmovn_s32(r_lo), vqmovn_s32(r_hi))),
        vqmovun_s16(vcombine_s16(vqmovn_s32(g_lo), vqmovn_s32(g_hi))),
        vqmovun_s16(vcombine_s16(vqmovn_s32(b_lo), vqmovn_s32(b_hi))),
        vdup_n_u8(255),
    }};
    vst4_u8(dst, rgba);
}
#endif

/* Packed video views sample RGB directly. Supports both 8-bit biplanar NV12 ('420v' video-range,
   '420f' full-range) used by YouTube/Safari H.264/VP9/AV1 and 10-bit biplanar P010 ('x420'/'xf20'). */
static int surface_convert_x420(HvVulkan *v, Surf *s) {
    const uint8_t *desc = hv_pvg_lite_surface(v->lite, (uint32_t)s->mapping);
    if (!desc || hv_pvg_lite_old_driver(v->lite) || desc[0x3e] < 2) return 0;
    uint32_t list = 0, base_first = 0;
    memcpy(&list, desc, 4);
    memcpy(&base_first, desc + 0x60, 4);
    uint64_t n = s->length >> 14;
    const uint32_t *pages = (list & 1) ? hv_pvg_lite_phys(v->lite, (uint64_t)(list & ~1u) << 12, n * 4) : NULL;
    if (!pages) return 0;
    const uint8_t *p0 = desc + 0x80, *p1 = desc + 0x100;
    uint64_t off0, w0, h0, row0, off1, w1, h1, row1;
    uint16_t bpe0, bpe1;
    memcpy(&off0, p0 + 8, 8), memcpy(&w0, p0 + 0x20, 8), memcpy(&h0, p0 + 0x28, 8), memcpy(&row0, p0 + 0x30, 8), memcpy(&bpe0, p0 + 0x38, 2);
    memcpy(&off1, p1 + 8, 8), memcpy(&w1, p1 + 0x20, 8), memcpy(&h1, p1 + 0x28, 8), memcpy(&row1, p1 + 0x30, 8), memcpy(&bpe1, p1 + 0x38, 2);
    int is_8bit = (bpe0 == 1 && bpe1 == 2);
    int is_10bit = (bpe0 == 2 && bpe1 == 4);
    if ((!is_8bit && !is_10bit) || w0 != s->w || h0 != s->h || w1 < (s->w + 1) / 2 || h1 < (s->h + 1) / 2) return 0;

    uint64_t first0 = (uint64_t)base_first + off0, first1 = (uint64_t)base_first + off1;
    uint64_t y_bytes = (uint64_t)s->w * bpe0, uv_bytes = (uint64_t)((s->w + 1) / 2) * bpe1;
    if (off0 >= s->alloc || off1 >= s->alloc || row0 < y_bytes || row1 < uv_bytes ||
        first0 >= s->length || y_bytes > s->length - first0 || (s->h && s->h - 1 > (s->length - first0 - y_bytes) / row0) ||
        first1 >= s->length || uv_bytes > s->length - first1 || (h1 && h1 - 1 > (s->length - first1 - uv_bytes) / row1))
        return 0;
    int full_range = (s->fourcc == 0x34323066 || s->fourcc == 0x78663230); /* '420f' or 'xf20' */
    void *luma_buf = malloc((size_t)y_bytes), *chroma_buf = malloc((size_t)uv_bytes);
    if (!luma_buf || !chroma_buf) { free(luma_buf); free(chroma_buf); return 0; }
    uint32_t last_uv_y = UINT32_MAX;
    uint8_t *dst = s->staging_map;
    if (is_8bit) {
        uint8_t *luma = luma_buf, *chroma = chroma_buf;
        const int y_bias = full_range ? 0 : 16;
        const int y_mul = full_range ? 4096 : 4769;
        const int r_cr = full_range ? 6450 : 7343;
        const int g_cb = full_range ? 767 : 873;
        const int g_cr = full_range ? 1917 : 2183;
        const int b_cb = full_range ? 7601 : 8652;
        for (uint32_t y = 0; y < s->h; y++) {
            surface_row_copy(v, pages, first0 + (uint64_t)y * row0, y_bytes, luma, 0);
            uint32_t uvy = y / 2;
            if (uvy != last_uv_y) {
                surface_row_copy(v, pages, first1 + (uint64_t)uvy * row1, uv_bytes, chroma, 0);
                last_uv_y = uvy;
            }
            uint32_t x = 0;
#ifdef __aarch64__
            const int16x8_t v_ybias = vdupq_n_s16((int16_t)y_bias);
            const int16x4_t v_128 = vdup_n_s16(128);
            for (; x + 8 <= s->w; x += 8, dst += 32) {
                int16x8_t y16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(luma + x))), v_ybias);
                int32x4_t y_lo = vmulq_n_s32(vmovl_s16(vget_low_s16(y16)), y_mul);
                int32x4_t y_hi = vmulq_n_s32(vmovl_high_s16(y16), y_mul);
                uint8x8_t uv_raw = vld1_u8(chroma + x);
                uint8x8x2_t uv_uzp = vuzp_u8(uv_raw, uv_raw);
                int16x4_t cb16 = vsub_s16(vreinterpret_s16_u16(vget_low_u16(vmovl_u8(uv_uzp.val[0]))), v_128);
                int16x4_t cr16 = vsub_s16(vreinterpret_s16_u16(vget_low_u16(vmovl_u8(uv_uzp.val[1]))), v_128);
                int32x4_t cb4 = vmovl_s16(cb16), cr4 = vmovl_s16(cr16);
                video_rgba8(dst, y_lo, y_hi, cb4, cr4, r_cr, g_cb, g_cr, b_cb);
            }
#endif
            for (; x < s->w; x++, dst += 4) {
                int cb = (int)chroma[x & ~1u] - 128;
                int cr = (int)chroma[(x & ~1u) + 1] - 128;
                int yy = ((int)luma[x] - y_bias) * y_mul;
                dst[0] = video_channel(yy + r_cr * cr);
                dst[1] = video_channel(yy - g_cb * cb - g_cr * cr);
                dst[2] = video_channel(yy + b_cb * cb);
                dst[3] = 255;
            }
        }
    } else {
        uint16_t *luma = luma_buf, *chroma = chroma_buf;
        const int y_bias = full_range ? 0 : 64;
        const int y_mul = full_range ? 1024 : 1192;
        const int r_cr = full_range ? 1613 : 1836;
        const int g_cb = full_range ? 192 : 218;
        const int g_cr = full_range ? 479 : 546;
        const int b_cb = full_range ? 1900 : 2163;
        for (uint32_t y = 0; y < s->h; y++) {
            surface_row_copy(v, pages, first0 + (uint64_t)y * row0, y_bytes, (uint8_t *)luma, 0);
            uint32_t uvy = y / 2;
            if (uvy != last_uv_y) {
                surface_row_copy(v, pages, first1 + (uint64_t)uvy * row1, uv_bytes, (uint8_t *)chroma, 0);
                last_uv_y = uvy;
            }
            uint32_t x = 0;
#ifdef __aarch64__
            const int32x4_t k64 = vdupq_n_s32(y_bias), k512 = vdupq_n_s32(512);
            for (; x + 8 <= s->w; x += 8, dst += 32) {
                uint16x8_t y10 = vshrq_n_u16(vld1q_u16(luma + x), 6);
                int32x4_t y_lo = vmulq_n_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y10))), k64), y_mul);
                int32x4_t y_hi = vmulq_n_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_high_u16(y10)), k64), y_mul);
                uint16x4x2_t uv4 = vld2_u16(chroma + x);
                int32x4_t cb4 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vshr_n_u16(uv4.val[0], 6))), k512);
                int32x4_t cr4 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vshr_n_u16(uv4.val[1], 6))), k512);
                video_rgba8(dst, y_lo, y_hi, cb4, cr4, r_cr, g_cb, g_cr, b_cb);
            }
#endif
            for (; x < s->w; x++, dst += 4) {
                int cb = (chroma[x & ~1u] >> 6) - 512;
                int cr = (chroma[(x & ~1u) + 1] >> 6) - 512;
                int yy = ((luma[x] >> 6) - y_bias) * y_mul;
                dst[0] = video_channel(yy + r_cr * cr);
                dst[1] = video_channel(yy - g_cb * cb - g_cr * cr);
                dst[2] = video_channel(yy + b_cb * cb);
                dst[3] = 255;
            }
        }
    }
    free(luma_buf);
    free(chroma_buf);
    return 1;
}

static int surface_staging(HvVulkan *v, Surf *s) {
    if (s->staging) return 1;
    return make_buffer(v, (VkDeviceSize)s->w * s->h * s->bpp,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       &s->staging, &s->staging_memory, &s->staging_map) == 0;
}

static int surface_upload(HvVulkan *v, Surf *s) {
    if (!surface_staging(v, s)) return 0;
    if (v->recording && s->staging_upload_seq == v->submit_seq + 1) return 0;
    wait_for_seq(v, s->staging_upload_seq);
    if (s->plane == SURFACE_X420_RGB) {
        if (!surface_convert_x420(v, s)) return 0;
    } else {
        surface_copy(v, s, 0);
    }
    VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {s->w, s->h, 1}};
    int was;
    oneshot_begin(v, &was);
    barrier(v);
    vkCmdCopyBufferToImage(v->cb, s->staging, s->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    barrier(v);
    if (oneshot_end(v, was) != VK_SUCCESS) return 0;
    if (was) s->staging_upload_seq = v->submit_seq + 1;
    s->uploaded = 1;
    s->gpu_gen++;
    return 1;
}

static void invalidate_surface_aliases(HvVulkan *v, Surf *src) {
    if (!src || !src->first_phys) return;
    for (Surf *other = v->surfaces; other; other = other->next) {
        if (other == src || !same_surface_backing(v, src, other)) continue;
        if (other->plane == SURFACE_X420_RGB ||
            (other->plane == src->plane && other->fourcc == src->fourcc &&
             other->w == src->w && other->h == src->h && other->first == src->first)) {
            other->uploaded = 0;
            other->gpu_owned = 0;
        }
    }
}

static void ensure_surface_uploaded(HvVulkan *v, Surf *sf) {
    if (!sf || sf->gpu_owned || sf->checked_exec == v->exec_serial) return;
    sf->checked_exec = v->exec_serial;
    uint64_t h = surface_hash(v, sf);
    if ((h != sf->hash || !sf->uploaded) && surface_upload(v, sf)) sf->hash = h;
}

/* ---- Shaders ---- */
static uint32_t *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *d = n > 0 ? malloc((size_t)n + 1) : NULL;
    if (d && fread(d, 1, (size_t)n, f) != (size_t)n) free(d), d = NULL;
    fclose(f);
    if (d) ((char *)d)[n] = 0, *len = (size_t)n;
    return d;
}

/* SPIR-V OpName of an id, and the word index of its Location literal, for the varyings. */
typedef struct {
    char name[128];
    uint32_t id;
    long loc_word;
} Var;

static uint32_t find_vars(uint32_t *w, size_t words, const char *prefix, Var *out, uint32_t max) {
    uint32_t n = 0;
    for (size_t i = 5; i < words;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len) break;
        if (op == 5 /* OpName */ && len > 2) {
            const char *s = (const char *)&w[i + 2];
            if (!strncmp(s, prefix, strlen(prefix)) && n < max) {
                snprintf(out[n].name, sizeof out[n].name, "%s", s + strlen(prefix));
                out[n].id = w[i + 1], out[n].loc_word = -1;
                n++;
            }
        }
        if (op == 71 /* OpDecorate */ && len >= 4 && w[i + 2] == 30 /* Location */)
            for (uint32_t k = 0; k < n; k++)
                if (out[k].id == w[i + 1]) out[k].loc_word = (long)(i + 3);
        i += len;
    }
    return n;
}

/* The fragment shader's inputs take the locations of the vertex outputs of the same name; one the vertex
   shader has no output for gets a location of its own (it reads undefined values, as on Metal). */
static void link_varyings(uint32_t *vs, size_t vwords, uint32_t *fs, size_t fwords) {
    Var outs[32], ins[32];
    uint32_t no = find_vars(vs, vwords, "out.", outs, 32), ni = find_vars(fs, fwords, "in.", ins, 32), spare = 31;
    for (uint32_t i = 0; i < ni; i++) {
        if (ins[i].loc_word < 0) continue;
        uint32_t loc = spare--;
        for (uint32_t k = 0; k < no; k++)
            if (!strcmp(outs[k].name, ins[i].name) && outs[k].loc_word >= 0) loc = vs[outs[k].loc_word];
        fs[ins[i].loc_word] = loc;
    }
}

/* The kind of texture a reflection line names: "texture 335 texture1d_array<half, sample> lut". */
static int dim_of(const char *line) {
    char kind[32], type[64];
    int b;
    if (sscanf(line, "%31s %d %63s", kind, &b, type) != 3 || strcmp(kind, "texture")) return DIM_2D;
    int array = strstr(type, "_array") != NULL;
    if (!strncmp(type, "texture1d", 9)) return array ? DIM_1D_ARRAY : DIM_1D;
    if (!strncmp(type, "texture3d", 9)) return DIM_3D;
    if (strstr(type, "cube")) return array ? DIM_CUBE_ARRAY : DIM_CUBE;
    return array ? DIM_2D_ARRAY : DIM_2D;
}

static void add_bindings(Pipe *p, const char *refl) {
    for (const char *l = refl; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
        char kind[32];
        int b;
        if (sscanf(l, "%31s %d", kind, &b) != 2) continue;
        unsigned nw;
        if (!strcmp(kind, "specialize") && sscanf(l, "%*s %*d %u", &nw) == 1) { p->spec_buffer = b - FRAG_BASE, p->spec_words = nw < 32 ? nw : 32; continue; }
        if (!strcmp(kind, "swap_rb")) { if (p->nswap < 8) p->swap_rb[p->nswap++] = b; continue; }
        if (!strcmp(kind, "unnorm_samp")) {
            int seen = 0;
            for (uint32_t i = 0; i < p->nunnorm; i++) seen |= p->unnorm_samp[i] == b;
            if (!seen && p->nunnorm < 8) p->unnorm_samp[p->nunnorm++] = b;
            continue;
        }
        VkDescriptorType t;
        if (!strcmp(kind, "buffer") || !strcmp(kind, "offsets")) t = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (!strcmp(kind, "texture") && (strstr(l, ", write>") || strstr(l, ", read_write>")) &&
                 strstr(l, "write>") < strchrnul(l, '\n')) t = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        else if (!strcmp(kind, "texture") || !strcmp(kind, "dest_read")) t = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        else if (!strcmp(kind, "sampler")) t = VK_DESCRIPTOR_TYPE_SAMPLER;
        else continue;
        int rw = !strcmp(kind, "buffer") && strstr(l, " rw ") && strstr(l, " rw ") < strchrnul(l, '\n');
        if (rw) p->has_rw_buf = 1;
        int dup = 0;
        for (uint32_t i = 0; i < p->nbindings; i++) {
            if (p->bindings[i].binding == b) {
                dup = 1;
                if (rw) p->bindings[i].writable = 1;
            }
        }
        if (!dup && p->nbindings < 96) p->bindings[p->nbindings++] = (Binding){b, t, dim_of(l), rw};
    }
}

typedef int (*Air2SpvCompileFn)(const uint8_t *mtlb, size_t mtlb_len, const char *spv_path, const char *refl_path,
                                char *err_buf, size_t err_cap);
static pthread_once_t air2spv_once = PTHREAD_ONCE_INIT;
static Air2SpvCompileFn air2spv_compile_fn;

static void load_air2spv_once(void) {
    void *h = dlopen("libair2spv.so", RTLD_NOW | RTLD_LOCAL);
    if (h) air2spv_compile_fn = (Air2SpvCompileFn)dlsym(h, "trilith_air2spv_compile");
}

int hv_pvg_air2spv_available(void) {
    pthread_once(&air2spv_once, load_air2spv_once);
    return air2spv_compile_fn != NULL;
}

static int compile_library_on_device(HvVulkan *v, uint64_t hash, const void *lib, size_t len) {
    if (!hv_pvg_air2spv_available() || !lib || !len) return -1;
    for (uint32_t i = 0; i < v->nfailed_libs; i++)
        if (v->failed_libs[i] == hash) return -1;
    char spv_path[700], refl_path[700], err[256] = "";
    snprintf(spv_path, sizeof spv_path, "%s/lib-%016llx.spv", v->spirv_dir, (unsigned long long)hash);
    snprintf(refl_path, sizeof refl_path, "%s/lib-%016llx.refl", v->spirv_dir, (unsigned long long)hash);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = air2spv_compile_fn((const uint8_t *)lib, len, spv_path, refl_path, err, sizeof err);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    if (rc == 0) {
        v->compiled_on_device++;
        say(v, "compiled shader %016llx on device in %.0f ms (%llu total)", (unsigned long long)hash, ms,
            (unsigned long long)v->compiled_on_device);
        return 0;
    }
    if (v->nfailed_libs < sizeof v->failed_libs / sizeof v->failed_libs[0]) v->failed_libs[v->nfailed_libs++] = hash;
    static int told_fail;
    if (told_fail++ < 25) say(v, "shader %016llx not translated on device (%.0f ms): %s", (unsigned long long)hash, ms, err);
    return -1;
}

static VkShaderModule module_of(HvVulkan *v, uint64_t hash, uint32_t **words, size_t *len, char **refl) {
    char path[700];
    snprintf(path, sizeof path, "%s/lib-%016llx.spv", v->spirv_dir, (unsigned long long)hash);
    *words = read_file(path, len);
    if (!*words && hv_pvg_air2spv_available()) {
        char mpath[700];
        size_t mlen = 0;
        snprintf(mpath, sizeof mpath, "%s/new/lib-%016llx.metallib", v->spirv_dir, (unsigned long long)hash);
        void *mlib = read_file(mpath, &mlen);
        if (mlib) {
            if (compile_library_on_device(v, hash, mlib, mlen) == 0) {
                unlink(mpath);
                *words = read_file(path, len);
            }
            free(mlib);
        }
    }
    snprintf(path, sizeof path, "%s/lib-%016llx.refl", v->spirv_dir, (unsigned long long)hash);
    size_t rl;
    *refl = (char *)read_file(path, &rl);
    return *words ? (VkShaderModule)1 : VK_NULL_HANDLE; /* made once linked */
}

static Obj *object(HvVulkan *v, uint32_t ref, uint32_t task);

/* Compile a guest Metal library right on the device when libair2spv.so is present; only fall back to
 * saving SPIRV_DIR/new/lib-HASH.metallib when on-device translation is unavailable or unsupported. */
static void save_new_library(HvVulkan *v, uint64_t hash, const void *lib, size_t len) {
    char path[700];
    snprintf(path, sizeof path, "%s/lib-%016llx.spv", v->spirv_dir, (unsigned long long)hash);
    if (!access(path, F_OK)) return;
    if (compile_library_on_device(v, hash, lib, len) == 0) return;
    snprintf(path, sizeof path, "%s/new", v->spirv_dir);
    mkdir(path, 0755);
    snprintf(path, sizeof path, "%s/new/lib-%016llx.metallib", v->spirv_dir, (unsigned long long)hash);
    if (!access(path, F_OK)) return;
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(lib, 1, len, f);
    fclose(f);
    say(v, "saved shader library %016llx (%zu bytes) for translation", (unsigned long long)hash, len);
}

/* A compute pipeline (serialized tag 0xb): the kernel's module and its bindings; made per workgroup size. */
static Pipe *make_compute_pipe(HvVulkan *v, uint32_t task, const MtldPipeline *d) {
    Pipe *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->d = *d, p->compute = 1;
    Obj *kf = object(v, d->compute_function, task);
    uint32_t *kw = NULL;
    size_t kl = 0;
    char *kr = NULL;
    if (!kf || kf->kind != 5 || !module_of(v, kf->lib_hash, &kw, &kl, &kr)) {
        snprintf(p->why, sizeof p->why, "no SPIR-V for the kernel (lib %016llx)", kf ? (unsigned long long)kf->lib_hash : 0ull);
        p->broken = 1;
    } else {
        VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = kl, .pCode = kw};
        vkCreateShaderModule(v->dev, &mi, NULL, &p->vs);
        add_bindings(p, kr);
        if (kr) sscanf(kr, "stage %*s %63s", p->fname);
        VkDescriptorSetLayoutBinding lb[96];
        for (uint32_t i = 0; i < p->nbindings; i++)
            lb[i] = (VkDescriptorSetLayoutBinding){(uint32_t)p->bindings[i].binding, p->bindings[i].type, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = p->nbindings, .pBindings = lb};
        vkCreateDescriptorSetLayout(v->dev, &li, NULL, &p->set_layout);
        VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &p->set_layout};
        if (vkCreatePipelineLayout(v->dev, &pi, NULL, &p->layout) != VK_SUCCESS || !p->vs) p->broken = 1, snprintf(p->why, sizeof p->why, "layout or module");
    }
    free(kw), free(kr);
    if (p->broken) {
        v->pipeline_failures++;
        static int told;
        if (told++ < 10) say(v, "compute pipeline %s: %s", d->label[0] ? d->label : "(no label)", p->why);
    }
    return p;
}

/* Its VkPipeline for one threadgroup size and set of red/blue swaps (spec[0..2] the size, then the swaps). */
static VkPipeline compute_variant(HvVulkan *v, Pipe *p, const uint32_t *spec) {
    uint32_t n = 3 + p->nswap + p->nunnorm;
    if (n > 24) n = 24;
    for (Variant *x = p->variants; x; x = x->next)
        if (!memcmp(x->spec, spec, n * 4)) return x->pipeline;
    Variant *x = calloc(1, sizeof *x);
    if (!x) return VK_NULL_HANDLE;
    memcpy(x->spec, spec, n * 4);
    VkSpecializationMapEntry me[24];
    for (uint32_t i = 0; i < 3; i++) me[i] = (VkSpecializationMapEntry){3000 + i, 4 * i, 4};
    for (uint32_t i = 0; i < p->nswap && i < 8; i++) me[3 + i] = (VkSpecializationMapEntry){2000 + (uint32_t)p->swap_rb[i], 4 * (3 + i), 4};
    for (uint32_t i = 0; i < p->nunnorm && 3 + p->nswap + i < 24; i++)
        me[3 + p->nswap + i] = (VkSpecializationMapEntry){4000 + (uint32_t)p->unnorm_samp[i], 4 * (3 + p->nswap + i), 4};
    VkSpecializationInfo spi = {.mapEntryCount = n, .pMapEntries = me, .dataSize = 4 * n, .pData = x->spec};
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                                                .module = p->vs, .pName = "main", .pSpecializationInfo = &spi},
                                      .layout = p->layout};
    VkResult r = vkCreateComputePipelines(v->dev, v->cache, 1, &ci, NULL, &x->pipeline);
    if (r != VK_SUCCESS) {
        v->pipeline_failures++;
        say(v, "compute pipeline %s (%ux%ux%u): vkCreateComputePipelines %d", p->fname, spec[0], spec[1], spec[2], r);
        x->pipeline = VK_NULL_HANDLE;
    } else {
        v->compute_pipelines++;
    }
    x->next = p->variants, p->variants = x;
    return x->pipeline;
}

static Pipe *make_pipe(HvVulkan *v, uint32_t task, const MtldPipeline *d) {
    Pipe *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->d = *d;
    Obj *vf = object(v, d->vertex_function, task), *ff = object(v, d->fragment_function, task);
    uint32_t *vw = NULL, *fw = NULL;
    size_t vl = 0, fl = 0;
    char *vr = NULL, *fr = NULL;
    if (!vf || vf->kind != 5 || !module_of(v, vf->lib_hash, &vw, &vl, &vr)) {
        snprintf(p->why, sizeof p->why, "no SPIR-V for the vertex function (lib %016llx)", vf ? (unsigned long long)vf->lib_hash : 0ull);
        p->broken = 1;
    } else if (ff && ff->kind == 5 && !module_of(v, ff->lib_hash, &fw, &fl, &fr)) {
        snprintf(p->why, sizeof p->why, "no SPIR-V for the fragment function (lib %016llx)", (unsigned long long)ff->lib_hash);
        p->broken = 1;
    }
    if (!p->broken) {
        if (fw) link_varyings(vw, vl / 4, fw, fl / 4);
        VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vl, .pCode = vw};
        vkCreateShaderModule(v->dev, &mi, NULL, &p->vs);
        if (fw) {
            mi.codeSize = fl, mi.pCode = fw;
            vkCreateShaderModule(v->dev, &mi, NULL, &p->fs);
        }
        add_bindings(p, vr);
        add_bindings(p, fr);
        if (p->has_rw_buf) v->any_rw_render_pipe = 1;
        VkDescriptorSetLayoutBinding lb[96];
        for (uint32_t i = 0; i < p->nbindings; i++)
            lb[i] = (VkDescriptorSetLayoutBinding){(uint32_t)p->bindings[i].binding, p->bindings[i].type, 1, VK_SHADER_STAGE_ALL_GRAPHICS, NULL};
        VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = p->nbindings, .pBindings = lb};
        vkCreateDescriptorSetLayout(v->dev, &li, NULL, &p->set_layout);
        VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &p->set_layout};
        if (vkCreatePipelineLayout(v->dev, &pi, NULL, &p->layout) != VK_SUCCESS || !p->vs) p->broken = 1, snprintf(p->why, sizeof p->why, "layout or module");
    }
    if (fr) sscanf(fr, "stage %*s %63s", p->fname);
    static int told_unlabelled;
    if (!d->label[0] && told_unlabelled++ < 20) { /* which shaders a pipeline without a label runs */
        char vn[96] = "?", fn[96] = "-";
        if (vr) sscanf(vr, "stage %*s %95s", vn);
        if (fr) sscanf(fr, "stage %*s %95s", fn);
        say(v, "pipeline (no label): vertex %s, fragment %s, %u attachments", vn, fn, d->nattachments);
    }
    free(vw), free(fw), free(vr), free(fr);
    if (p->broken) {
        v->pipeline_failures++;
        static int told;
        if (told++ < 30) say(v, "pipeline %s: %s", d->label[0] ? d->label : "(no label)", p->why);
    }
    return p;
}

static VkBlendFactor blend_factor(uint32_t m) {
    static const VkBlendFactor t[] = {VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
                                      VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_DST_COLOR,
                                      VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
                                      VK_BLEND_FACTOR_SRC_ALPHA_SATURATE, VK_BLEND_FACTOR_CONSTANT_COLOR,
                                      VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR, VK_BLEND_FACTOR_CONSTANT_ALPHA,
                                      VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA, VK_BLEND_FACTOR_SRC1_COLOR,
                                      VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR, VK_BLEND_FACTOR_SRC1_ALPHA,
                                      VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA};
    return m < sizeof t / sizeof t[0] ? t[m] : VK_BLEND_FACTOR_ONE;
}

static void save_cache(HvVulkan *v) {
    size_t n = 0;
    if (vkGetPipelineCacheData(v->dev, v->cache, &n, NULL) != VK_SUCCESS || !n) return;
    void *d = malloc(n);
    if (!d || vkGetPipelineCacheData(v->dev, v->cache, &n, d) != VK_SUCCESS) return free(d);
    char path[600], tmp[610];
    snprintf(path, sizeof path, "%s/pipeline-cache.bin", v->spirv_dir);
    snprintf(tmp, sizeof tmp, "%s.new", path);
    FILE *f = fopen(tmp, "wb");
    if (f) {
        size_t written = fwrite(d, 1, n, f);
        if (fclose(f) == 0 && written == n && rename(tmp, path) == 0)
            v->cache_saved_at = v->pipelines;
    }
    free(d);
}

static VkPipeline variant(HvVulkan *v, Pipe *p, const VkFormat *formats, uint32_t count, int lines, const uint32_t *spec, VkFormat dfmt,
                          VkFormat sfmt, uint32_t samples) {
    if (samples < 1) samples = 1;
    uint32_t nme = p->spec_words + p->nswap + p->nunnorm;
    if (nme > 48) nme = 48;
    for (Variant *x = p->variants; x; x = x->next)
        if (x->count == count && x->lines == lines && x->depth_format == dfmt && x->stencil_format == sfmt && x->samples == samples &&
            !memcmp(x->formats, formats, count * sizeof *formats) &&
            !memcmp(x->spec, spec, nme * 4)) return x->pipeline;
    Variant *x = calloc(1, sizeof *x);
    if (!x) return VK_NULL_HANDLE;
    memcpy(x->formats, formats, count * sizeof *formats);
    x->count = count, x->lines = lines, x->depth_format = dfmt, x->stencil_format = sfmt, x->samples = samples;
    memcpy(x->spec, spec, nme * 4);
    VkSpecializationMapEntry me[48];
    for (uint32_t i = 0; i < p->spec_words && i < nme; i++) me[i] = (VkSpecializationMapEntry){1000 + i, 4 * i, 4};
    for (uint32_t i = 0; i < p->nswap && p->spec_words + i < nme; i++)
        me[p->spec_words + i] = (VkSpecializationMapEntry){2000 + (uint32_t)p->swap_rb[i], 4 * (p->spec_words + i), 4};
    for (uint32_t i = 0; i < p->nunnorm && p->spec_words + p->nswap + i < nme; i++)
        me[p->spec_words + p->nswap + i] = (VkSpecializationMapEntry){4000 + (uint32_t)p->unnorm_samp[i], 4 * (p->spec_words + p->nswap + i), 4};
    VkSpecializationInfo spi = {.mapEntryCount = nme, .pMapEntries = me, .dataSize = 4 * nme, .pData = x->spec};
    VkPipelineShaderStageCreateInfo st[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = p->vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = p->fs, .pName = "main",
         .pSpecializationInfo = nme ? &spi : NULL}};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vp = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
                                                 .frontFace = VK_FRONT_FACE_CLOCKWISE, .lineWidth = 1};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = (VkSampleCountFlagBits)samples};
    VkPipelineColorBlendAttachmentState cba[MTLD_MAX_ATTACHMENTS];
    for (uint32_t i = 0; i < count; i++) {
        const MtldAttachment *a = i < p->d.nattachments ? &p->d.attachments[i] : NULL;
        uint32_t mask = a && a->pixel_format ? a->write_mask : 0;
        cba[i] = (VkPipelineColorBlendAttachmentState){
            .blendEnable = a && a->blending, .srcColorBlendFactor = blend_factor(a ? a->src_rgb : 1),
            .dstColorBlendFactor = blend_factor(a ? a->dst_rgb : 0), .colorBlendOp = (VkBlendOp)(a ? a->rgb_op : 0),
            .srcAlphaBlendFactor = blend_factor(a ? a->src_alpha : 1), .dstAlphaBlendFactor = blend_factor(a ? a->dst_alpha : 0),
            .alphaBlendOp = (VkBlendOp)(a ? a->alpha_op : 0),
            /* Metal: red 8, green 4, blue 2, alpha 1; Vulkan the other way round */
            .colorWriteMask = ((mask >> 3) & 1) | ((mask >> 1) & 2) | ((mask << 1) & 4) | ((mask << 3) & 8)};
        static int told_dual;
        if (a && a->blending && (a->src_rgb >= 15 || a->dst_rgb >= 15 || a->src_alpha >= 15 || a->dst_alpha >= 15) && told_dual++ < 12) {
            say(v, "dual-source blend in %s [%u]: rgb (%u,%u) alpha (%u,%u)",
                p->d.label[0] ? p->d.label : p->fname, i, a->src_rgb, a->dst_rgb, a->src_alpha, a->dst_alpha);
        }
    }
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = count, .pAttachments = cba};
    static int told_att;
    if (p->d.nattachments > 1 && told_att++ < 12) { /* debugging two-target passes */
        char a[256] = "";
        for (uint32_t i = 0; i < count; i++) {
            const MtldAttachment *m = i < p->d.nattachments ? &p->d.attachments[i] : NULL;
            size_t u = strlen(a);
            snprintf(a + u, sizeof a - u, " [%u: pass fmt %d, mtl fmt %u, mask %x, blend %u]", i, formats[i], m ? m->pixel_format : 0,
                     cba[i].colorWriteMask, m ? m->blending : 0);
        }
        say(v, "pipeline %s:%s", p->d.label, a);
    }
    /* depth and stencil as dynamic state (Metal sets them per draw, 104/119): set before each draw */
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
                            VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
                            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    VkPipelineDynamicStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                           .dynamicStateCount = sizeof dyn / sizeof dyn[0], .pDynamicStates = dyn};
    VkPipelineDepthStencilStateCreateInfo dss = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = count,
                                        .pColorAttachmentFormats = formats, .depthAttachmentFormat = dfmt, .stencilAttachmentFormat = sfmt};
    VkGraphicsPipelineCreateInfo gi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri,
                                       .stageCount = p->fs ? 2 : 1, .pStages = st, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
                                       .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms,
                                       .pColorBlendState = &cb, .pDynamicState = &ds, .pDepthStencilState = &dss, .layout = p->layout};
    struct timespec c0, c1;
    clock_gettime(CLOCK_MONOTONIC, &c0);
    VkResult r = vkCreateGraphicsPipelines(v->dev, v->cache, 1, &gi, NULL, &x->pipeline);
    clock_gettime(CLOCK_MONOTONIC, &c1);
    double cms = (c1.tv_sec - c0.tv_sec) * 1e3 + (c1.tv_nsec - c0.tv_nsec) / 1e6;
    v->compile_ms += cms;
    if (cms > 500) say(v, "pipeline %s took %.0f ms to make", p->d.label[0] ? p->d.label : p->fname, cms);
    if (r != VK_SUCCESS) {
        v->pipeline_failures++;
        say(v, "pipeline %s: vkCreateGraphicsPipelines %d", p->d.label, r);
        x->pipeline = VK_NULL_HANDLE;
    } else {
        v->pipelines++;
        if (p->spec_words) v->spec_variants++;
    }
    x->next = p->variants, p->variants = x;
    return x->pipeline;
}

/* ---- Objects from the guest's tables ---- */
static uint64_t fnv(const void *p, size_t n) {
    const uint8_t *b = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h ? h : 1;
}

/* The sample count of the description texture_desc read last, for own_image (Metal's sampleCount: CoreAnimation
   draws shapes such as the hello lettering into 4-sample textures and resolves them; drawn with one sample, their
   edges came out jagged). */
static uint32_t desc_samples;
static void texture_desc(const uint8_t *d, int v2, uint32_t *fmt, uint32_t *w, uint32_t *h, uint32_t *mips) {
    uint16_t sc;
    memcpy(&sc, d + (v2 ? 21 : 18), 2);
    desc_samples = sc;
    if (v2) {
        *fmt = d[1] | d[2] << 8;
        memcpy(w, d + 7, 4), memcpy(h, d + 11, 4);
        uint16_t m;
        memcpy(&m, d + 19, 2);
        *mips = m;
    } else {
        *fmt = d[2] | d[3] << 8;
        memcpy(w, d + 4, 4), memcpy(h, d + 8, 4);
        uint16_t m;
        memcpy(&m, d + 16, 2);
        *mips = m;
    }
}

static void own_image(HvVulkan *v, Obj *o, uint32_t mtl, uint32_t w, uint32_t h, uint32_t mips) {
    o->format = vk_format(mtl), o->w = w, o->h = h, o->mips = mips ? mips : 1;
    o->a8 = mtl == 1;
    uint32_t samples = desc_samples;
    desc_samples = 0;
    o->samples = samples == 2 || samples == 4 || samples == 8 ? samples : 1;
    { static int told; if (samples > 1 && told++ < 20) say(v, "texture: %u samples, MTLPixelFormat %u %ux%u", samples, mtl, w, h); }
    if (o->samples > 1) o->mips = 1;
    if (o->format == VK_FORMAT_UNDEFINED ||
        make_image_samples(v, o->format, w, h, o->mips, o->samples, &o->image, &o->image_memory)) {
        static int told;
        if (told++ < 20) say(v, "texture: MTLPixelFormat %u %ux%u not made", mtl, w, h);
        return;
    }
    to_general(v, o->image, o->format);
    o->view = make_view(v, o->image, o->format, 0);
    o->kind = 2, o->own_image = 1, o->img_refs = 1;
}

static void make_object(HvVulkan *v, Obj *o, uint32_t task) {
    uint32_t type = o->entry[0] & 0xff, size = o->entry[0] >> 8;
    uint64_t at = (uint64_t)o->entry[2] << 32 | o->entry[1];
    switch (type) {
    case OBJ_BUFFER: case 19: {
        struct __attribute__((packed)) { uint64_t length; uint32_t vpage, flags; } h;
        if (hv_pvg_lite_task_read(v->lite, task, at, &h, sizeof h) || !h.length || h.length > (1ull << 30)) return;
        o->length = h.length, o->vpage = h.vpage;
        if (make_buffer(v, (h.length + 0x3fff) & ~0x3fffull,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        &o->buffer, &o->memory, &o->map))
            return;
        o->kind = 1;
        v->buffer_bytes += (h.length + 0x3fff) & ~0x3fffull;
        guest_buffer_copy(v, task, o, 0);
        o->uploaded = 1;
        break;
    }
    case OBJ_TEXTURE: case 3: { /* {length, page}, a layout table, {tag, size, ref}, the description: contents not read yet */
        uint8_t d[1024];
        if (size > sizeof d || hv_pvg_lite_task_read(v->lite, task, at, d, size)) return;
        uint16_t mips;
        memcpy(&mips, d + 12, 2);
        uint32_t table = (mips & 0x3fff) * 36, tag, fmt, w, h, m;
        if (12 + 0x18 + table + 12 + 24 > size) return;
        const uint8_t *rec = d + 12 + 0x18 + table;
        memcpy(&tag, rec, 4);
        texture_desc(rec + 12, tag == 0x34 || tag == 0x39, &fmt, &w, &h, &m);
        own_image(v, o, fmt, w, h, m);
        if (o->kind == 2) {
            const uint8_t *layout = d + 12;
            memcpy(&o->length, d, 8), memcpy(&o->vpage, d + 8, 4);
            o->tex_mips = mips & 0x3fff;
            uint16_t sl;
            memcpy(&sl, layout + 2, 2);
            o->tex_slices = sl ? sl : 1;
            memcpy(&o->tex_base, layout + 4, 8), memcpy(&o->tex_stride, layout + 12, 8);
            o->tex_block_h = layout[0x15];
            o->tex_layout = malloc(table);
            if (o->tex_layout) memcpy(o->tex_layout, layout + 0x18, table);
        }
        break;
    }
    case OBJ_LINEAR_TEXTURE: case 9: {
        struct __attribute__((packed)) { uint32_t tag, size, ref, buffer; uint64_t offset, row; uint8_t d[64]; } h;
        memset(&h, 0, sizeof h);
        if (hv_pvg_lite_task_read(v->lite, task, at, &h, size < sizeof h ? size : (uint32_t)sizeof h)) return;
        uint32_t fmt, w, hh, m;
        if (h.tag == 0x34 || h.tag == 0x14 || h.tag == 1) {
            texture_desc((const uint8_t *)&h.buffer, h.tag == 0x34, &fmt, &w, &hh, &m);
            own_image(v, o, fmt, w, hh, m);
            if (o->kind == 2 && h.tag == 0x34 && size >= 12 + 0x27)
                o->sample_components = texture_swizzle((const uint8_t *)&h.buffer + 0x23);
        } else if (h.tag == 0x15 || h.tag == 0x38) { /* in a heap: its own memory here */
            texture_desc((const uint8_t *)&h.offset, h.tag == 0x38, &fmt, &w, &hh, &m);
            own_image(v, o, fmt, w, hh, m);
            if (o->kind == 2 && h.tag == 0x38 && size >= 16 + 0x27)
                o->sample_components = texture_swizzle((const uint8_t *)&h.offset + 0x23);
        } else if (h.tag == 7 || h.tag == 8 || h.tag == 0x1b) { /* a view of another texture */
            Obj *parent = object(v, h.buffer, task);
            uint16_t f;
            memcpy(&f, &h.offset, 2);
            if (parent && parent->kind == 2) {
                VkFormat vf = vk_format(f);

                Surf *surf = parent->surf;
                if (surf && !surf->unmapped) {
                    uint16_t plane = surf->plane;
                    if (is_biplanar_video(surf->fourcc) && surface_plane_count(v, surf->mapping) == 2) {
                        if (vf == VK_FORMAT_UNDEFINED && f >= 500) plane = SURFACE_X420_RGB;
                        else if (vf == VK_FORMAT_R8_UNORM || vf == VK_FORMAT_R16_UNORM) plane = 0;
                        else if (vf == VK_FORMAT_R8G8_UNORM || vf == VK_FORMAT_R16G16_UNORM) plane = 1;
                    } else if (!plane) {
                        plane = texture_plane(v, surf->mapping, 0, vf);
                    }
                    if (plane != surf->plane) surf = surface_plane(v, surf->mapping, plane);
                    if (!surf) return;
                }
                o->a8 = (f == 1) || (vf == VK_FORMAT_UNDEFINED && parent->a8);
                Obj *owner = parent->own_image ? parent : parent->img_parent;
                if (owner) owner->img_refs++, o->img_parent = owner;
                if (surf) surf->refs++;
                o->kind = 2, o->image = surf ? surf->image : parent->image;
                o->w = surf ? surf->w : parent->w, o->h = surf ? surf->h : parent->h, o->surf = surf;
                o->format = vf != VK_FORMAT_UNDEFINED ? vf : parent->format;
                if (surf && surf != parent->surf) o->format = surf->format;
                o->base_mip = parent->base_mip;
                o->mips = parent->mips ? parent->mips : 1;
                if (h.tag != 7 && size >= 36) {
                    uint64_t levels[2];
                    memcpy(levels, (const uint8_t *)&h + 20, sizeof levels);
                    if (levels[1] && levels[0] < o->mips && levels[1] <= o->mips - levels[0]) {
                        uint32_t first = (uint32_t)levels[0];
                        o->base_mip += first;
                        o->mips = (uint32_t)levels[1];
                        o->w = mip_extent(o->w, first);
                        o->h = mip_extent(o->h, first);
                    }
                }
                if (h.tag == 0x1b && size >= 56) o->sample_components = texture_swizzle((const uint8_t *)&h + 52);
                o->view = make_view(v, o->image, o->format, o->base_mip);
            }
        } else if (h.tag == 9 || h.tag == 0x37) { /* over a buffer's bytes: copied from it when used */
            Obj *b = object(v, h.buffer, task);
            texture_desc(h.d, h.tag == 0x37, &fmt, &w, &hh, &m);
            own_image(v, o, fmt, w, hh, 1);
            if (o->kind == 2 && b && b->kind == 1) o->over = b, o->over_offset = h.offset, o->over_row = h.row;
            if (o->kind == 2 && h.tag == 0x37 && size >= 32 + 0x27)
                o->sample_components = texture_swizzle(h.d + 0x23);
        }
        break;
    }
    case OBJ_MAPPED_TEXTURE: { /* a texture over a surface */
        struct __attribute__((packed)) { uint64_t mapping; uint32_t tag, size, ref; uint8_t d[64]; } h;
        memset(&h, 0, sizeof h);
        if (hv_pvg_lite_task_read(v->lite, task, at, &h, 20 + 32)) return;
        uint32_t plane_offset = h.tag == 0x39 ? 0x28 : 0x20;
        uint16_t plane = 0;
        uint8_t planes = surface_plane_count(v, h.mapping);
        if (planes > 1 && (size >= 20 + plane_offset + sizeof plane || h.size >= plane_offset + sizeof plane))
            hv_pvg_lite_task_read(v->lite, task, at + 20 + plane_offset, &plane, sizeof plane);
        if (plane >= planes) plane = 0;
        uint32_t fmt, w, hh, m;
        texture_desc(h.d, h.tag == 0x39, &fmt, &w, &hh, &m);
        VkFormat vf = vk_format(fmt);
        plane = texture_plane(v, h.mapping, plane, vf);
        if (planes == 2 && !plane && vf == VK_FORMAT_UNDEFINED && fmt >= 500) {
            const uint8_t *desc = hv_pvg_lite_surface(v->lite, (uint32_t)h.mapping);
            uint32_t fourcc = 0;
            if (desc) memcpy(&fourcc, desc + 4, sizeof fourcc);
            if (is_biplanar_video(fourcc)) plane = SURFACE_X420_RGB;
        }
        if (planes > 1) say(v, "mapped texture %llu: Metal format %u %ux%u, tag %x size %u/%u, plane %u/%u",
                            (unsigned long long)h.mapping, fmt, w, hh, h.tag, h.size, size, plane, planes);
        Surf *s = surface_plane(v, h.mapping, plane);
        if (!s) return;
        s->refs++;
        o->a8 = fmt == 1;
        o->kind = 2, o->surf = s, o->image = s->image, o->w = s->w, o->h = s->h;
        o->format = vf != VK_FORMAT_UNDEFINED ? vf : s->format;
        if (h.tag == 0x39 && (size >= 20 + 0x27 || h.size >= 0x27)) {
            uint8_t swizzle[4];
            if (!hv_pvg_lite_task_read(v->lite, task, at + 20 + 0x23, swizzle, sizeof swizzle))
                o->sample_components = texture_swizzle(swizzle);
        }
        o->view = make_view(v, s->image, o->format, 0);
        break;
    }
    case OBJ_FUNCTION: {
        struct __attribute__((packed)) { uint64_t off; uint32_t len, tag, size; } h;
        if (hv_pvg_lite_task_read(v->lite, task, at, &h, sizeof h) || !h.len || h.len > (64u << 20)) return;
        uint8_t *lib = malloc(h.len);
        if (lib && !hv_pvg_lite_task_read(v->lite, task, h.off, lib, h.len)) {
            o->lib_hash = fnv(lib, h.len), o->kind = 5;
            save_new_library(v, o->lib_hash, lib, h.len);
        }
        free(lib);
        break;
    }
    case OBJ_SERIALIZED: {
        uint8_t *all = size ? malloc(size) : NULL;
        if (!all || hv_pvg_lite_task_read(v->lite, task, at, all, size)) { free(all); return; }
        uint32_t tag;
        memcpy(&tag, all, 4);
        if (tag == MTLD_SAMPLER) {
            MtldSampler s;
            if (!mtld_sampler(all, size, &s)) {
                VkSamplerAddressMode am[] = {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE,
                                             VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
                                             VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER};
                VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                          .magFilter = s.mag_filter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
                                          .minFilter = s.min_filter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
                                          .mipmapMode = s.mip_filter == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                          .addressModeU = am[s.s_address < 6 ? s.s_address : 0],
                                          .addressModeV = am[s.t_address < 6 ? s.t_address : 0],
                                          .addressModeW = am[s.r_address < 6 ? s.r_address : 0],
                                          .minLod = s.lod_min, .maxLod = s.mip_filter ? s.lod_max : 0.25f,
                                          .unnormalizedCoordinates = VK_FALSE};
                if (vkCreateSampler(v->dev, &si, NULL, &o->sampler) == VK_SUCCESS) o->kind = 3, o->unnorm_sampler = !s.normalized;
            }
        } else if (tag == MTLD_RENDER) {
            MtldPipeline d;
            char err[96];
            if (!mtld_pipeline(all, size, &d, err, sizeof err)) {
                o->pipe = make_pipe(v, task, &d);
                o->kind = 4;
            }
        } else if (tag == MTLD_DEPTH_STENCIL) {
            o->ds = calloc(1, sizeof *o->ds);
            if (o->ds && !mtld_depth_stencil(all, size, o->ds)) o->kind = 8;
            else free(o->ds), o->ds = NULL, o->kind = 6;
        } else if (tag == MTLD_COMPUTE) {
            MtldPipeline d;
            char err[128];
            if (!mtld_pipeline(all, size, &d, err, sizeof err)) {
                o->pipe = make_compute_pipe(v, task, &d);
                o->kind = 7;
            } else o->kind = 6;
        } else {
            o->kind = 6; /* tile pipelines, depth/stencil states: not yet */
        }
        free(all);
        break;
    }
    default:
        o->kind = 6; break;
    }
}

static void retire_object(HvVulkan *v, Obj **entry) {
    Obj *o = *entry;
    if (!o) return;
    *entry = NULL;
    if (o->buffer) bury(v, G_BUFFER, (uint64_t)o->buffer), bury(v, G_MEMORY, (uint64_t)o->memory);
    if (o->guest_buf) bury(v, G_BUFFER, (uint64_t)o->guest_buf), bury(v, G_MEMORY, (uint64_t)o->guest_mem);
    if (o->sampler) bury(v, G_SAMPLER, (uint64_t)o->sampler);
    if (o->ds_view) bury(v, G_VIEW, (uint64_t)o->ds_view);
    if (o->pipe) bury(v, G_PIPE, (uint64_t)o->pipe), o->pipe = NULL;
    if (o->view) bury(v, G_VIEW, (uint64_t)o->view);
    if (o->a8_view) bury(v, G_VIEW, (uint64_t)o->a8_view), o->a8_view = VK_NULL_HANDLE;
    if (o->surf) surf_release(v, o->surf);
    Obj *owner = o->own_image ? o : o->img_parent;
    if (owner && --owner->img_refs <= 0 && owner->image) {
        bury(v, G_IMAGE, (uint64_t)owner->image), bury(v, G_MEMORY, (uint64_t)owner->image_memory);
        owner->image = VK_NULL_HANDLE;
    }
    free(o->tex_layout);
    free(o->ds);
    o->buffer = VK_NULL_HANDLE, o->guest_buf = VK_NULL_HANDLE, o->sampler = VK_NULL_HANDLE, o->tex_layout = NULL;
    o->view = VK_NULL_HANDLE, o->surf = NULL, o->ds = NULL;
    o->kind = 0; /* known aliases may still refer to the retired object */
    o->next_retired = v->retired_objects;
    v->retired_objects = o;
    if (!v->recording && atomic_load_explicit(&v->completed_seq, memory_order_acquire) >= v->submit_seq) dig(v);
}

static void release_object(HvVulkan *v, uint32_t task, uint32_t ref) {
    if (task < MAX_TASKS && ref < v->tasks[task].n) retire_object(v, &v->tasks[task].refs[ref]);
}

static void release_task(HvVulkan *v, uint32_t task) {
    if (task >= MAX_TASKS) return;
    Task *t = &v->tasks[task];
    for (uint32_t i = 0; i < t->n; i++) retire_object(v, &t->refs[i]);
    free(t->refs);
    *t = (Task){0};
}

static Obj *object(HvVulkan *v, uint32_t ref, uint32_t task) {
    if (!ref || task >= MAX_TASKS) return NULL;
    uint64_t list = hv_pvg_lite_task_objects(v->lite, task);
    uint32_t e[3];
    if (!list || hv_pvg_lite_task_read(v->lite, task, list + (uint64_t)ref * 12, e, 12)) return NULL;
    Task *t = &v->tasks[task];
    if (ref >= t->n) {
        uint32_t n = ref + 64;
        Obj **refs = realloc(t->refs, n * sizeof *refs);
        if (!refs) return NULL;
        memset(refs + t->n, 0, (n - t->n) * sizeof *refs);
        t->refs = refs, t->n = n;
    }
    Obj *o = t->refs[ref];
    if (o && !memcmp(o->entry, e, 12)) return o;
    if (o) {
        retire_object(v, &t->refs[ref]);
        v->objects_replaced++;
    }
    o = calloc(1, sizeof *o);
    if (!o) return NULL;
    memcpy(o->entry, e, 12);
    t->refs[ref] = o;
    make_object(v, o, task);
    return o;
}

/* A private texture from its copy in guest memory, mip by mip, in the layout the guest was told. */
static void texture_upload(HvVulkan *v, uint32_t task, Obj *o) {
    if (!o->tex_layout || !o->length || o->length > (1ull << 30) || is_depth(o->format)) return;
    if (!o->guest_buf) {
        if (make_buffer(v, (o->length + 0x3fff) & ~0x3fffull, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        &o->guest_buf, &o->guest_mem, &o->guest_map))
            return;
    }
    void *keep = o->map;
    o->map = o->guest_map; /* guest_buffer_copy fills o->map */
    guest_buffer_copy(v, task, o, 0);
    o->map = keep;
    o->uploaded = 1;
    if (o->host_valid && o->version == o->copied_version) return;
    uint32_t bpp = format_bytes(o->format);
    int was;
    oneshot_begin(v, &was);
    barrier(v);
    for (uint32_t m = 0; m < o->tex_mips && m < o->mips; m++) {
        const uint8_t *mip = o->tex_layout + m * 36;
        uint64_t off, row;
        uint32_t w, h;
        memcpy(&off, mip, 8), memcpy(&row, mip + 0x10, 8), memcpy(&w, mip + 0x18, 4), memcpy(&h, mip + 0x1c, 4);
        uint64_t from = o->tex_base + off;
        if (!w || !h || row % bpp || from + row * h > o->length) continue;
        VkBufferImageCopy c = {.bufferOffset = from, .bufferRowLength = (uint32_t)(row / bpp),
                               .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1}, .imageExtent = {w, h, 1}};
        vkCmdCopyBufferToImage(v->cb, o->guest_buf, o->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    }
    o->gpu_use_seq = v->submit_seq + 1;
    barrier(v);
    if (oneshot_end(v, was) == VK_SUCCESS) o->host_valid = 1, o->copied_version = o->version;
}

static void ensure_texture_uploaded(HvVulkan *v, uint32_t task, Obj *o) {
    if (o && o->kind == 2 && !o->tex_layout && o->img_parent && o->img_parent->tex_layout)
        o = o->img_parent;
    if (!o || o->kind != 2 || !o->tex_layout || o->guest_stale || o->tex_copied_exec == v->exec_serial) return;
    o->tex_copied_exec = v->exec_serial;
    if (!o->host_valid || (!o->gpu_wrote && o->length <= (16u << 20)))
        texture_upload(v, task, o);
}

/* Bytes into guest memory at a buffer object's offset (only those bytes: the CPU owns the rest), and into
   our copy of it. */
static void guest_write(HvVulkan *v, uint32_t task, Obj *o, uint64_t off, const void *data, uint32_t len) {
    if (!o || o->kind != 1 || off + len > o->length) return;
    if (o->map) memcpy((uint8_t *)o->map + off, data, len);
    for (uint32_t done = 0; done < len;) {
        uint64_t at = off + done, in_page = 0x4000 - (at & 0x3fff), k = len - done < in_page ? len - done : in_page;
        uint32_t page = 0;
        hv_pvg_lite_task_pages(v->lite, task, o->vpage + (uint32_t)(at >> 14), 1, &page);
        uint8_t *dst = page ? hv_pvg_lite_page(v->lite, page) : NULL;
        if (dst) memcpy(dst + (at & 0x3fff), (const uint8_t *)data + done, k);
        done += (uint32_t)k;
    }
}

/* Encoder type 4: queries the guest's driver makes and reads the answers of from a buffer (Metal answers
   them; skipped, macOS read zeros - a texture of size 0 in a heap - and Setup Assistant's window stalled).
   As the engine's Metal side: {ref, buffer, offset} into which goes what the object reports. GPU addresses
   and resource IDs are made up but unique: the translated shaders never follow them. */
static uint32_t rd32(const uint8_t *p, uint32_t o) { uint32_t x; memcpy(&x, p + o, 4); return x; }
static uint64_t rd64(const uint8_t *p, uint32_t o) { uint64_t x; memcpy(&x, p + o, 8); return x; }

static void answer_info(HvVulkan *v, uint32_t task, uint32_t tag, const uint8_t *p, uint32_t size) {
    if (size < 16) return;
    uint32_t ref = rd32(p, 0), bufref = rd32(p, 4);
    uint64_t off = rd64(p, 8);
    uint64_t made_up = ((uint64_t)(task + 1) << 40) | ((uint64_t)ref << 16); /* an address or ID of our own */
    if (tag == 451 || tag == 469) { /* how big a texture would be in a heap: {description, buffer ref, offset} */
        uint32_t at = tag == 451 ? 0x20 : 0x28;
        if (size < at + 12) return;
        uint32_t fmt, w, h, mips;
        texture_desc(p, tag == 469, &fmt, &w, &h, &mips);
        uint32_t bpp = format_bytes(vk_format(fmt));
        uint64_t total = 0;
        for (uint32_t m = 0; m < (mips ? mips : 1); m++) {
            uint64_t mw = w >> m ? w >> m : 1, mh = h >> m ? h >> m : 1;
            total += (mw * mh * (bpp ? bpp : 4) + 255) & ~255ull;
        }
        uint64_t answer[2] = {(total + 0x3fff) & ~0x3fffull, 0x4000};
        Obj *to = object(v, rd32(p, at), task);
        guest_write(v, task, to, rd64(p, at + 4), answer, 16);
        v->info_answered++;
        return;
    }
    if (tag == 460) bufref = rd32(p, 8), off = rd64(p, 12); /* an object's identifier: {ref, kind, buffer ref, offset} */
    Obj *to = object(v, bufref, task);
    uint8_t out[32] = {0};
    uint32_t len = 8;
    switch (tag) {
    case 460: memcpy(out, &made_up, 8); break;                                /* uniqueIdentifier */
    case 457: { uint32_t a[2] = {1024, 0}; memcpy(out, a, 8); len = 10; break; } /* render pipeline: threads, imageblock */
    case 450: { uint64_t a[3] = {256, 32, 0}; memcpy(out, a, 24); len = 25; break; } /* compute: threads, width, memory */
    case 461: case 463: memcpy(out, &made_up, 8); break;                      /* buffer, heap: GPU address */
    case 462: case 464: case 466: case 467: case 468: memcpy(out, &made_up, 8); len = 16; break; /* resource ID, index 0 */
    default:
        v->info_unanswered++;
        static int told;
        if (told++ < 10) say(v, "info command %u (%u bytes) not answered", tag, size);
        return;
    }
    guest_write(v, task, to, off, out, len);
    v->info_answered++;
}

/* ---- Replaying a command buffer ---- */
typedef struct {
    Obj *pipe_obj;
    struct { Obj *o; uint64_t off; } vbuf[31], fbuf[31];
    Obj *ftex[128], *vtex[128], *fsamp[16], *vsamp[16];
    VkViewport viewport;
    VkRect2D scissor;
    int has_viewport, has_scissor;
    uint32_t viewport_tag, scissor_tag; /* record that most recently set each dynamic state */
    VkCullModeFlags cull;
    VkFrontFace front;
    float blend_color[4];
    VkFormat formats[MTLD_MAX_ATTACHMENTS];
    uint32_t nformats;
    uint32_t samples;                            /* the pass's color sample count (1, or 4 for CoreAnimation's antialiased shapes) */
    uint32_t width, height;
    int in_pass;
    /* the open pass, to pause and resume it around a copy of its targets */
    Obj *rt[MTLD_MAX_ATTACHMENTS];
    uint32_t rt_level[MTLD_MAX_ATTACHMENTS];
    VkRenderingAttachmentInfo ca[MTLD_MAX_ATTACHMENTS];
    VkImageView dest_view[MTLD_MAX_ATTACHMENTS];
    VkRect2D dest_region[MTLD_MAX_ATTACHMENTS];
    VkRect2D dest_dirty[MTLD_MAX_ATTACHMENTS];
    int dest_is_zero[MTLD_MAX_ATTACHMENTS];
    int rt_dirty[MTLD_MAX_ATTACHMENTS];
    int rt_clear_zero[MTLD_MAX_ATTACHMENTS];
    VkFormat depth_format, stencil_format;       /* the pass's depth and stencil attachments (UNDEFINED: none) */
    Obj *ds_obj;                                 /* the depth/stencil state set (104) */
    uint32_t stencil_ref[2];                     /* front, back (119) */
    char labels[240];                            /* debugging NaN: the pipelines drawn in this pass */
} State;

#define U32(o) (*(const uint32_t *)(p + (o)))
#define U16(o) (*(const uint16_t *)(p + (o)))
#define U64(o) (*(const uint64_t *)(p + (o)))

static void over_texture(HvVulkan *v, uint32_t task, Obj *o);

static void nan_watch(HvVulkan *v, struct Obj *o, const char *name);
static struct Obj *c3x_source; /* debugging the NaN background */
static const char *c3x_name = "the c3x draw's source texture";
static void end_pass(HvVulkan *v, State *s) {
    if (s->in_pass) {
        rendering_end(v);
        if (c3x_source) barrier(v), nan_watch(v, c3x_source, c3x_name), c3x_source = NULL, c3x_name = "the c3x draw's source texture";
        if (v->nan_pass_left > 0 && s->labels[0]) { /* debugging the black background: which pass writes NaN */
            for (uint32_t i = 0; i < s->nformats && i < MTLD_MAX_ATTACHMENTS; i++) {
                Obj *t = s->rt[i];
                if (!t || t->w < 64 || t->format != VK_FORMAT_R16G16B16A16_SFLOAT || v->nan_pending >= 16) continue;
                v->nan_pass_left--;
                barrier(v);
                nan_watch(v, t, s->labels);
                if (v->nan_pending) v->nan_check[v->nan_pending - 1].quiet = 1;
            }
        }
    }
    s->in_pass = 0;
}

static void begin_pass(HvVulkan *v, State *s, const uint8_t *p, uint32_t size, uint32_t task) {
    end_pass(v, s);
    /* Metal starts each render encoder with unset bindings. A Vulkan pause/resume
       keeps the current encoder, so it does not use this path. */
    memset(s, 0, sizeof *s);
    barrier(v);
    VkRenderingAttachmentInfo ca[MTLD_MAX_ATTACHMENTS];
    uint32_t n = 0;
    s->width = s->height = UINT32_MAX;
    for (int i = 0; i < 8; i++) {
        uint32_t o = 0x4c + (uint32_t)i * 0x3c;
        if (o + 0x3c > size) break;
        Obj *t = object(v, U32(o), task);
        if (!t || t->kind != 2 || !t->view || is_depth(t->format)) continue;
        uint32_t level = U16(o + 8);
        if (level >= (t->mips ? t->mips : 1)) continue;
        VkImageView view = t->view;
        if (level) {
            view = make_view(v, t->image, t->format, t->base_mip + level);
            if (!view) continue;
            bury(v, G_VIEW, (uint64_t)view);
        }
        uint16_t load = U16(o + 20), store = U16(o + 22);
        double col[4] = {0};
        if (load == 2) memcpy(col, p + o + 0x1c, sizeof col);
        if (t->surf && !t->surf->uploaded && !t->surf->gpu_owned && load == 1)
            surface_upload(v, t->surf); /* preserve previous GPU drawing when Metal requests LOAD */
        while (n < (uint32_t)i) { /* a gap: Metal allows one, dynamic rendering takes an unused slot */
            ca[n] = (VkRenderingAttachmentInfo){.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = VK_NULL_HANDLE};
            s->rt[n] = NULL;
            s->formats[n++] = VK_FORMAT_UNDEFINED;
        }
        /* Preserve previously drawn/uploaded pixels on scissored DontCare passes so partial redraws never wipe
           the rest of a surface or persistent texture to black; keep CLEAR for transient secondary scratch targets. */
        int keep_dontcare = t->surf ? (t->surf->gpu_owned || t->surf->uploaded)
                                    : ((i == 0 || store != 0 || t->tex_layout || t->over) &&
                                       (t->gpu_wrote || t->host_valid || t->over != NULL));
        VkAttachmentLoadOp loadOp = load == 1 || (load == 0 && keep_dontcare)
                                        ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
        if (!t->surf && loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
            over_texture(v, task, t);
            ensure_texture_uploaded(v, task, t);
        }
        ca[n] = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            /* Framebuffer-fetch shaders can read scratch attachments before all pixels are written.
               Initialize discard attachments so that these reads cannot pick up an older pass. */
            .loadOp = loadOp,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE, /* even for Metal's DontCare: a paused pass must keep what it drew */
            .clearValue.color.float32 = {(float)col[0], (float)col[1], (float)col[2], (float)col[3]}};
        if (t->samples > 1) { /* a multisampled target: averaged into its resolve texture (+4) when the pass ends, as Metal */
            s->samples = t->samples;
            Obj *r = object(v, U32(o + 4), task);
            if (r && r->kind == 2 && r->view && r->samples <= 1 && r->format == t->format) {
                ca[n].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                { static int told; if (told++ < 20) say(v, "pass: %u-sample target %ux%u resolved", t->samples, t->w, t->h); }
                ca[n].resolveImageView = r->view;
                ca[n].resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
                r->gpu_wrote = 1;
                if (r->surf) r->surf->drawn = 1, r->surf->gpu_owned = 1, r->surf->gpu_gen++;
            }
        }
        s->rt_clear_zero[n] = (loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                               col[0] == 0.0 && col[1] == 0.0 && col[2] == 0.0 && col[3] == 0.0);
        s->rt_dirty[n] = !s->rt_clear_zero[n];
        s->rt[n] = t;
        s->rt_level[n] = level;
        s->formats[n++] = t->format;
        if (t->surf && store) {
            t->surf->drawn = 1, t->surf->gpu_owned = 1, t->surf->gpu_gen++;
            if (video_plane_needs_writeback(t->surf) || (task != 2 && t->surf->bpp < 4))
                t->surf->writeback_needed = 1;
        } else if (t->surf && loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            t->surf->gpu_owned = 1;
            t->surf->gpu_gen++;
        }
        t->gpu_wrote = 1; /* (a texture over a buffer: its image is now newer than the buffer) */
        uint32_t w = mip_extent(t->w, level), h = mip_extent(t->h, level);
        if (w < s->width) s->width = w;
        if (h < s->height) s->height = h;
    }
    s->nformats = n;
    memcpy(s->ca, ca, n * sizeof *ca);
    /* Depth at 0 and stencil at 0x28: {ref, resolve, level, slice, plane, ..., load +20, store +22}, the clear
       depth a double at 0x1c, the clear stencil at 0x44. One view for both when they are the same texture;
       Vulkan takes no separate depth and stencil images, so then stencil wins (CoreAnimation clips with it). */
    VkRenderingAttachmentInfo da = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}, sa = da;
    s->depth_format = s->stencil_format = VK_FORMAT_UNDEFINED;
    s->ds_obj = NULL, s->stencil_ref[0] = s->stencil_ref[1] = 0;
    Obj *dt = size >= 0x28 ? object(v, U32(0), task) : NULL, *st = size >= 0x48 ? object(v, U32(0x28), task) : NULL;
    { /* debugging the clipping: a depth or stencil attachment named but not used, and why */
        static int told;
        uint32_t dref = size >= 0x28 ? U32(0) : 0, sref = size >= 0x48 ? U32(0x28) : 0;
        if ((dref && (!dt || dt->kind != 2 || !has_depth(dt->format))) || (sref && (!st || st->kind != 2 || !has_stencil(st->format))))
            if (told++ < 40)
                say(v, "pass: depth ref %u (%s, format %d), stencil ref %u (%s, format %d)", dref,
                    !dref ? "none" : !dt ? "no object" : dt->kind != 2 ? "not a texture" : "kept",
                    dt && dt->kind == 2 ? dt->format : -1, sref,
                    !sref ? "none" : !st ? "no object" : st->kind != 2 ? "not a texture" : "kept", st && st->kind == 2 ? st->format : -1);
    }
    if (dt && (dt->kind != 2 || !has_depth(dt->format))) dt = NULL;
    if (st && (st->kind != 2 || !has_stencil(st->format))) st = NULL;
    if (dt && st && dt->image != st->image) dt = NULL;
    for (int k = 0; k < 2; k++) {
        Obj *t = k ? st : dt;
        if (!t || !t->image) continue;
        if (!t->ds_view) {
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                        .format = t->format, .subresourceRange = {ds_aspect(t->format), 0, 1, 0, 1}};
            vkCreateImageView(v->dev, &vi, NULL, &t->ds_view);
        }
        uint32_t o = k ? 0x28 : 0;
        uint16_t load = U16(o + 20);
        VkRenderingAttachmentInfo *a = k ? &sa : &da;
        *a = (VkRenderingAttachmentInfo){.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = t->ds_view,
                                         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                                         .loadOp = load == 2 ? VK_ATTACHMENT_LOAD_OP_CLEAR : load == 1 ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                         .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        if (k) a->clearValue.depthStencil.stencil = U32(0x44), s->stencil_format = t->format;
        else {
            double cd;
            memcpy(&cd, p + 0x1c, 8);
            a->clearValue.depthStencil.depth = (float)cd, s->depth_format = t->format;
        }
        t->gpu_wrote = 1;
        if (!n) s->samples = t->samples;
        if (t->w < s->width) s->width = t->w;
        if (t->h < s->height) s->height = t->h;
    }
    if (st && dt) { /* one image: one view for both, as Vulkan requires */
        da.clearValue.depthStencil.stencil = sa.clearValue.depthStencil.stencil, sa.clearValue.depthStencil.depth = da.clearValue.depthStencil.depth;
        sa.imageView = da.imageView;
    }
    static int told_pass;
    if (n > 1 && told_pass++ < 12) {
        char a[256] = "";
        for (uint32_t i = 0; i < n; i++) {
            size_t u = strlen(a);
            snprintf(a + u, sizeof a - u, " [%u: %s %ux%u load %d]", i, s->rt[i] && s->rt[i]->surf ? "surface" : s->rt[i] ? "texture" : "none",
                     s->rt[i] ? s->rt[i]->w : 0, s->rt[i] ? s->rt[i]->h : 0, ca[i].loadOp);
        }
        say(v, "pass with %u targets:%s", n, a);
    }
    { /* debugging the black window: private 800x600 textures drawn into, by task and guest page */
        static int told_priv;
        for (uint32_t i = 0; i < n; i++) {
            Obj *t = s->rt[i];
            if (t && t->tex_layout && !t->surf && t->w == 800 && t->h == 600 && told_priv++ < 40) {
                uint32_t pg = 0;
                hv_pvg_lite_task_pages(v->lite, task, t->vpage, 1, &pg);
                say(v, "pass into private 800x600 texture: task %u page %x load %d", task, pg, ca[i].loadOp);
            }
        }
    }
    if (!n) return; /* depth-only or attachments never made: draws in it are skipped */
    if (size >= 0x248) {
        uint64_t rw = U64(0x238), rh = U64(0x240);
        if (rw && rw < s->width) s->width = (uint32_t)rw;
        if (rh && rh < s->height) s->height = (uint32_t)rh;
    }
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {s->width, s->height}}, .layerCount = 1,
                          .colorAttachmentCount = n, .pColorAttachments = ca,
                          .pDepthAttachment = s->depth_format ? &da : NULL, .pStencilAttachment = s->stencil_format ? &sa : NULL};
    rendering_begin(v, &ri);
    s->in_pass = 1;
    s->has_viewport = s->has_scissor = 0;
    s->viewport_tag = s->scissor_tag = 0;
    s->cull = VK_CULL_MODE_NONE;
    s->front = VK_FRONT_FACE_CLOCKWISE; /* Metal's default front-facing winding */
    memset(s->blend_color, 0, sizeof s->blend_color);
    s->pipe_obj = NULL;
    v->passes++;
}

/* The shaders' buffer-offset table for one stage, in the per-exec arena. */
static int arena_offsets(HvVulkan *v, const uint64_t *offs, VkDescriptorBufferInfo *out) {
    VkDeviceSize at = (v->arena_used + v->ssbo_align - 1) & ~(v->ssbo_align - 1);
    if (at + 128 > v->arena_size) return -1;
    uint32_t w[32];
    for (int i = 0; i < 31; i++) w[i] = (uint32_t)offs[i];
    w[31] = 0;
    memcpy(v->arena_map + at, w, sizeof w);
    v->arena_used = at + 128;
    *out = (VkDescriptorBufferInfo){v->arena, at, 128};
    return 0;
}

/* one per target slot as well: two targets of one format and size must not share a copy */
static VkImageView dest_image(HvVulkan *v, uint32_t slot, VkFormat f, VkFormat vf, uint32_t w, uint32_t h, VkImage *img) {
    int free_slot = -1;
    for (int i = 0; i < 12; i++) {
        if (v->dest[i].image && v->dest[i].slot == slot && v->dest[i].format == f && v->dest[i].view_format == vf && v->dest[i].w == w && v->dest[i].h == h) return *img = v->dest[i].image, v->dest[i].view;
        if (!v->dest[i].image && free_slot < 0) free_slot = i;
    }
    if (free_slot < 0) { /* all taken: let the oldest go, once the GPU is done with what was recorded */
        bury(v, G_VIEW, (uint64_t)v->dest[0].view), bury(v, G_IMAGE, (uint64_t)v->dest[0].image), bury(v, G_MEMORY, (uint64_t)v->dest[0].memory);
        memmove(&v->dest[0], &v->dest[1], 11 * sizeof v->dest[0]);
        free_slot = 11;
        memset(&v->dest[11], 0, sizeof v->dest[11]);
    }
    if (make_image(v, f, w, h, 1, &v->dest[free_slot].image, &v->dest[free_slot].memory)) return VK_NULL_HANDLE;
    v->dest[free_slot].slot = slot, v->dest[free_slot].format = f, v->dest[free_slot].view_format = vf, v->dest[free_slot].w = w, v->dest[free_slot].h = h;
    to_general(v, v->dest[free_slot].image, f); /* out of UNDEFINED, or Adreno's compression metadata is garbage */
    v->dest[free_slot].view = make_view(v, v->dest[free_slot].image, vf, 0);
    *img = v->dest[free_slot].image;
    return v->dest[free_slot].view;
}

/* Pre-cleared zero image for reading an untouched zero-cleared attachment without pausing the pass or copying. */
static VkImageView zero_dest_image(HvVulkan *v, VkFormat f, VkFormat vf, uint32_t w, uint32_t h) {
    int free_slot = -1;
    for (int i = 0; i < 8; i++) {
        if (v->zero_dest[i].image && v->zero_dest[i].format == f && v->zero_dest[i].view_format == vf &&
            v->zero_dest[i].w == w && v->zero_dest[i].h == h) return v->zero_dest[i].view;
        if (!v->zero_dest[i].image && free_slot < 0) free_slot = i;
    }
    if (free_slot < 0) {
        bury(v, G_VIEW, (uint64_t)v->zero_dest[0].view), bury(v, G_IMAGE, (uint64_t)v->zero_dest[0].image), bury(v, G_MEMORY, (uint64_t)v->zero_dest[0].memory);
        memmove(&v->zero_dest[0], &v->zero_dest[1], 7 * sizeof v->zero_dest[0]);
        free_slot = 7;
        memset(&v->zero_dest[7], 0, sizeof v->zero_dest[7]);
    }
    if (make_image(v, f, w, h, 1, &v->zero_dest[free_slot].image, &v->zero_dest[free_slot].memory)) return VK_NULL_HANDLE;
    v->zero_dest[free_slot].format = f, v->zero_dest[free_slot].view_format = vf, v->zero_dest[free_slot].w = w, v->zero_dest[free_slot].h = h;
    to_general(v, v->zero_dest[free_slot].image, f);
    v->zero_dest[free_slot].view = make_view(v, v->zero_dest[free_slot].image, vf, 0);
    return v->zero_dest[free_slot].view;
}

static int rect_empty(VkRect2D r) { return !r.extent.width || !r.extent.height; }

static VkRect2D rect_intersect(VkRect2D a, VkRect2D b) {
    if (rect_empty(a) || rect_empty(b)) return (VkRect2D){0};
    int32_t x0 = a.offset.x > b.offset.x ? a.offset.x : b.offset.x;
    int32_t y0 = a.offset.y > b.offset.y ? a.offset.y : b.offset.y;
    int64_t ax1 = (int64_t)a.offset.x + a.extent.width, bx1 = (int64_t)b.offset.x + b.extent.width;
    int64_t ay1 = (int64_t)a.offset.y + a.extent.height, by1 = (int64_t)b.offset.y + b.extent.height;
    int64_t x1 = ax1 < bx1 ? ax1 : bx1, y1 = ay1 < by1 ? ay1 : by1;
    if (x1 <= x0 || y1 <= y0) return (VkRect2D){0};
    return (VkRect2D){{x0, y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}};
}

static VkRect2D rect_union(VkRect2D a, VkRect2D b) {
    if (rect_empty(a)) return b;
    if (rect_empty(b)) return a;
    int32_t x0 = a.offset.x < b.offset.x ? a.offset.x : b.offset.x;
    int32_t y0 = a.offset.y < b.offset.y ? a.offset.y : b.offset.y;
    int64_t ax1 = (int64_t)a.offset.x + a.extent.width, bx1 = (int64_t)b.offset.x + b.extent.width;
    int64_t ay1 = (int64_t)a.offset.y + a.extent.height, by1 = (int64_t)b.offset.y + b.extent.height;
    int64_t x1 = ax1 > bx1 ? ax1 : bx1, y1 = ay1 > by1 ? ay1 : by1;
    return (VkRect2D){{x0, y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}};
}

static VkRect2D clip_scissor_to_viewport(const State *s, VkRect2D region) {
    if (!s->has_viewport) return region;
    VkViewport vp = s->viewport;
    float min_x = floorf(fminf(vp.x, vp.x + vp.width));
    float min_y = floorf(fminf(vp.y, vp.y + vp.height));
    float max_x = ceilf(fmaxf(vp.x, vp.x + vp.width));
    float max_y = ceilf(fmaxf(vp.y, vp.y + vp.height));
    int32_t left = region.offset.x, top = region.offset.y;
    int32_t right = left + (int32_t)region.extent.width, bottom = top + (int32_t)region.extent.height;
    left = (int32_t)fminf(right, fmaxf(left, min_x));
    top = (int32_t)fminf(bottom, fmaxf(top, min_y));
    right = (int32_t)fmaxf(left, fminf(right, max_x));
    bottom = (int32_t)fmaxf(top, fminf(bottom, max_y));
    return (VkRect2D){{left, top}, {(uint32_t)(right - left), (uint32_t)(bottom - top)}};
}

/* A shader reads the pixels it draws over: pause the pass, copy the targets it reads,
   then resume the pass and bind the copies. */
static void copy_targets(HvVulkan *v, State *s, uint32_t mask, uint32_t full_mask) {
    int paused = 0;
    for (uint32_t i = 0; i < s->nformats; i++) {
        Obj *t = s->rt[i];
        if (!t || !(mask & (1u << i))) continue;
        if (t->samples > 1) continue; /* a multisampled target cannot be copied to a one-sample destination */
        uint32_t level = s->rt_level[i];
        uint32_t w = mip_extent(t->w, level), h = mip_extent(t->h, level);
        VkImageCopy r = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->base_mip + level, 0, 1},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {w, h, 1}};
        /* AIR framebuffer reads use the current fragment coordinates. An ordinary texture
           binding can sample anywhere, so those feedback copies still need the entire image. */
        if (!(full_mask & (1u << i))) {
            VkRect2D region = clip_scissor_to_viewport(s, s->has_scissor ? s->scissor : (VkRect2D){{0, 0}, {s->width, s->height}});
            region = rect_intersect(region, (VkRect2D){{0, 0}, {w, h}});
            r.srcOffset = r.dstOffset = (VkOffset3D){region.offset.x, region.offset.y, 0};
            r.extent.width = region.extent.width;
            r.extent.height = region.extent.height;
        }
        if (!r.extent.width || !r.extent.height) continue;
        VkRect2D rrect = {{r.srcOffset.x, r.srcOffset.y}, {r.extent.width, r.extent.height}};
        VkRect2D cached = s->dest_region[i];
        int covered = s->dest_view[i] &&
                      cached.offset.x <= rrect.offset.x && cached.offset.y <= rrect.offset.y &&
                      (uint32_t)cached.offset.x + cached.extent.width >= (uint32_t)rrect.offset.x + rrect.extent.width &&
                      (uint32_t)cached.offset.y + cached.extent.height >= (uint32_t)rrect.offset.y + rrect.extent.height;
        int full_clean = 0;
        if (covered) {
            if (s->dest_is_zero[i]) continue;
            VkRect2D hit = rect_intersect(s->dest_dirty[i], rrect);
            if (rect_empty(hit)) continue;
            r.srcOffset = r.dstOffset = (VkOffset3D){hit.offset.x, hit.offset.y, 0};
            r.extent.width = hit.extent.width;
            r.extent.height = hit.extent.height;
            full_clean = hit.offset.x == s->dest_dirty[i].offset.x &&
                         hit.offset.y == s->dest_dirty[i].offset.y &&
                         hit.extent.width == s->dest_dirty[i].extent.width &&
                         hit.extent.height == s->dest_dirty[i].extent.height;
            rrect = full_clean ? cached : rrect;
        } else if (!s->rt_dirty[i] && s->rt_clear_zero[i]) {
            VkImageView zv = zero_dest_image(v, t->surf ? t->surf->format : t->format, t->format, w, h);
            if (zv) {
                s->dest_view[i] = zv;
                s->dest_region[i] = (VkRect2D){{0, 0}, {w, h}};
                s->dest_dirty[i] = (VkRect2D){0};
                s->dest_is_zero[i] = 1;
                continue;
            }
        }
        if (!paused) {
            rendering_end(v);
            VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                  .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                  .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            vkCmdPipelineBarrier(v->cb,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            paused = 1;
        }
        /* Use the original image format for the copy and the texture's view format for sampling. */
        VkImage img;
        VkImageView view = dest_image(v, i, t->surf ? t->surf->format : t->format, t->format, w, h, &img);
        s->dest_view[i] = view;
        if (!view) continue;
        vkCmdCopyImage(v->cb, t->image, VK_IMAGE_LAYOUT_GENERAL, img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        s->dest_region[i] = rrect;
        s->dest_dirty[i] = (VkRect2D){0};
        s->dest_is_zero[i] = 0;
        v->dest_copies++;
        v->dest_bytes += (uint64_t)r.extent.width * r.extent.height * format_bytes(t->surf ? t->surf->format : t->format);
    }
    if (paused) {
        /* The resumed pass loads color, depth and stencil from the previous
           rendering instance, as well as sampling the new feedback copy. */
        barrier(v);
        rendering_resume(v);
    }
}

static void dump_buffer(HvVulkan *v, const char *what, Obj *o, uint64_t off) {
    char hex[3 * 96 + 1] = "";
    if (o && o->kind == 1 && o->map && off < o->length)
        for (uint64_t i = 0; i < 96 && off + i < o->length; i++) snprintf(hex + 3 * i, 4, "%02x ", ((uint8_t *)o->map)[off + i]);
    say(v, "  %s: %s", what, hex[0] ? hex : "(not mapped)");
}

/* Debugging: the share of non-black pixels in an image (GPU idle), and the mean of its first channel. */
static void image_stats(HvVulkan *v, Obj *t, char *out, size_t cap) {
    snprintf(out, cap, "?");
    if (!t || !t->image) return;
    uint32_t bpp = t->format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : t->format == VK_FORMAT_R8_UNORM ? 1 : 4;
    VkBuffer b;
    VkDeviceMemory m;
    void *map;
    VkDeviceSize size = (VkDeviceSize)t->w * t->h * bpp;
    if (make_buffer(v, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &b, &m, &map)) return;
    int was;
    oneshot_begin(v, &was);
    barrier(v);
    VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {t->w, t->h, 1}};
    vkCmdCopyImageToBuffer(v->cb, t->image, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c);
    barrier(v);
    oneshot_end(v, was);
    const uint8_t *px = map;
    uint64_t n = (uint64_t)t->w * t->h, lit = 0, alpha = 0, step = n / 4096 + 1, k = 0;
    for (uint64_t i = 0; i < n; i += step, k++) {
        const uint8_t *q = px + i * bpp;
        int any = 0;
        uint32_t colour = bpp == 8 ? 6 : bpp == 4 ? 3 : 1; /* bytes of colour, alpha after */
        for (uint32_t j = 0; j < colour; j++) any |= q[j];
        lit += any != 0;
        if (bpp == 4) alpha += q[3] != 0;
        else if (bpp == 8) alpha += (q[6] | q[7]) != 0;
    }
    snprintf(out, cap, "%llu%% lit, %llu%% alpha", (unsigned long long)(100 * lit / k), (unsigned long long)(100 * alpha / k));
    vkDestroyBuffer(v->dev, b, NULL);
    vkFreeMemory(v->dev, m, NULL);
}

/* Debugging: end the command buffer after this draw, submit it, wait; on a hang, say which draw it was. */
static void isolate_draw(HvVulkan *v, State *s, Pipe *pp, uint32_t tag, const uint8_t *p) {
    rendering_end(v);
    barrier(v);
    vkEndCommandBuffer(v->cb);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->cb};
    vkResetFences(v->dev, 1, &v->fence);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    VkResult r = vkQueueSubmit(v->queue, 1, &si, v->fence);
    if (r == VK_SUCCESS) r = vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, 3000000000ull);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    int bad = r != VK_SUCCESS;
    if (bad || v->isolated_ok < 40) {
        say(v, "isolated draw %u of %s: %s in %.1f ms (pass %ux%u, %u targets, draw tag %u, %u %u %u)", v->isolated_ok, pp->d.label,
            bad ? "HANGS" : "ok", ms, s->width, s->height, s->nformats, tag, (unsigned)U16(0), (unsigned)U16(2), (unsigned)U16(4));
        if (!bad && v->isolated_ok >= 6) goto skip_dump;
        for (int i = 0; i < 9; i++) {
            char what[16];
            snprintf(what, sizeof what, "fbuf %d", i);
            if (s->fbuf[i].o) dump_buffer(v, what, s->fbuf[i].o, s->fbuf[i].off);
        }
    }
skip_dump:
    if (bad) { v->isolate[0] = 0; return; }
    v->isolated_ok++;
    v->recording = 0; /* submitted: what image_stats records goes in a submit of its own */
    static int told_stats;
    if (s->width >= 1920 && time(NULL) - v->started > 140 && told_stats++ < 60) {
        char a[64], b[64];
        image_stats(v, s->rt[0], a, sizeof a);
        image_stats(v, s->nformats > 1 ? s->rt[1] : NULL, b, sizeof b);
        say(v, "  after %s: target 0 (%s %ux%u) %s; target 1 %s", pp->d.label[0] ? pp->d.label : pp->fname, s->rt[0] && s->rt[0]->surf ? "surface" : "texture",
            s->rt[0] ? s->rt[0]->w : 0, s->rt[0] ? s->rt[0]->h : 0, a, b);
    }
    dig(v);
    vkResetCommandBuffer(v->cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(v->cb, &bi);
    v->recording = 1;
    rendering_resume(v);
}

static void over_texture(HvVulkan *v, uint32_t task, Obj *o);

typedef struct {
    uint64_t first, count, instances, first_instance, index_offset;
    int64_t vertex_offset;
    uint32_t primitive, index_ref, index_type;
    int indexed;
} DrawArgs;

/* Direct draw records use compact or wide fields depending on the guest command. */
static int decode_draw(DrawArgs *d, uint32_t tag, const uint8_t *p, uint32_t size) {
    *d = (DrawArgs){.instances = 1};
    switch (tag) {
    case 0:
        if (size < 20) return -1;
        d->primitive = U32(0), d->first = U64(4), d->count = U64(12);
        break;
    case 1:
        if (size < 8) return -1;
        d->primitive = U32(0), d->first = U16(4), d->count = U16(6);
        break;
    case 2: case 4:
        if (size < (tag == 4 ? 34u : 26u)) return -1;
        d->first = U64(0), d->count = U64(8), d->instances = U64(16);
        d->primitive = U16(tag == 4 ? 32 : 24);
        if (tag == 4) d->first_instance = U64(24);
        break;
    case 3: case 5:
        if (size < (tag == 5 ? 10u : 8u)) return -1;
        d->first = U16(0), d->count = U16(2), d->instances = U16(4);
        d->primitive = U16(tag == 5 ? 8 : 6);
        if (tag == 5) d->first_instance = U16(6);
        break;
    case 6: case 8:
        if (size < (tag == 8 ? 32u : 24u)) return -1;
        d->count = U64(8), d->index_offset = U64(16);
        if (tag == 8) d->instances = U64(24);
        break;
    case 7: case 9:
        if (size < (tag == 9 ? 14u : 12u)) return -1;
        d->count = U16(8), d->index_offset = U16(10);
        if (tag == 9) d->instances = U16(12);
        break;
    case 10: case 28:
        if (size < 48) return -1;
        d->index_offset = U64(8), d->count = U64(16), d->instances = U64(24);
        d->vertex_offset = (int64_t)U64(32), d->first_instance = U64(40);
        break;
    case 11: case 29:
        if (size < 18) return -1;
        d->index_offset = U16(8), d->count = U16(10), d->instances = U16(12);
        d->vertex_offset = tag == 29 ? (int16_t)U16(14) : (int32_t)U16(14);
        d->first_instance = U16(16);
        break;
    default: return -1;
    }
    if (tag >= 6) {
        d->indexed = 1;
        d->primitive = U16(0), d->index_type = U16(2), d->index_ref = U32(4);
    }
    return d->first > UINT32_MAX || d->count > UINT32_MAX || d->instances > UINT32_MAX ||
                   d->first_instance > UINT32_MAX || d->vertex_offset < INT32_MIN || d->vertex_offset > INT32_MAX
               ? -1 : 0;
}

static void draw(HvVulkan *v, State *s, uint32_t task, uint32_t tag, const uint8_t *p, uint32_t size) {
    DrawArgs args;
    if (decode_draw(&args, tag, p, size) || !args.count || !args.instances) return;
    if (tag != 1 && tag != 3 && tag != 6 && tag != 7) {
        static uint32_t noted;
        if (!(noted & (1u << tag))) {
            noted |= 1u << tag;
            say(v, "replaying direct draw opcode %u", tag);
        }
    }
    Pipe *pp = s->pipe_obj ? s->pipe_obj->pipe : NULL;
    int why = !s->in_pass || !s->nformats ? 0 : !pp ? 1 : pp->broken ? 2 : -1;
    if (why >= 0) { v->draws_skipped++, v->skip_why[why]++; return; }
    /* topology: Metal 0 point, 1 line, 2 line strip, 3 triangle, 4 triangle strip */
    uint32_t prim = args.primitive;
    v->prims[prim < 7 ? prim : 7]++;
    if (prim == 0 || prim > 4) { v->draws_skipped++, v->skip_why[4]++; return; } /* points: not yet */
    uint32_t spec[48] = {0};
    for (uint32_t i = 0; i < pp->nswap; i++) { /* a BGRA8 write texture goes through an RGBA8 view */
        int local = pp->swap_rb[i] - FRAG_BASE;
        Obj *o = local >= 32 && local < 160 ? s->ftex[local - 32] : NULL;
        spec[pp->spec_words + i] = o && o->kind == 2 && !storage_ok(v, o->format) && storage_format(v, o->format) ? 1 : 0;
    }
    for (uint32_t i = 0; i < pp->nunnorm && pp->spec_words + pp->nswap + i < 48; i++) {
        int b = pp->unnorm_samp[i], frag = b >= FRAG_BASE, local = frag ? b - FRAG_BASE : b;
        Obj *o = local >= 160 && local < 176 ? (frag ? s->fsamp[local - 160] : s->vsamp[local - 160]) : NULL;
        spec[pp->spec_words + pp->nswap + i] = o && o->kind == 3 && o->unnorm_sampler ? 1 : 0;
    }
    if (pp->spec_words && pp->spec_buffer >= 0 && pp->spec_buffer < 31) { /* this draw's configuration */
        Obj *cb = s->fbuf[pp->spec_buffer].o;
        uint64_t off = s->fbuf[pp->spec_buffer].off;
        refresh_buffer(v, task, cb, 0);
        if (cb && cb->kind == 1 && cb->map && off + pp->spec_words * 4 <= cb->length) memcpy(spec, (uint8_t *)cb->map + off, pp->spec_words * 4);
        else v->spec_unread++;
    }
    VkPipeline pl = variant(v, pp, s->formats, s->nformats, prim < 3, spec, s->depth_format, s->stencil_format, s->samples);
    if (!pl) { v->draws_skipped++, v->skip_why[3]++; return; }
    if (v->trace_left > 0) {
        v->trace_left--;
        say(v, "draw tag %u prim %u %s | pass %ux%u fmt %d | viewport %s %.0f %.0f %.0f %.0f | scissor %s %d %d %u %u | vbuf0 %p+%llu vbuf1 %p+%llu",
            tag, prim, pp->d.label, s->width, s->height, s->formats[0], s->has_viewport ? "set" : "default", s->viewport.x, s->viewport.y,
            s->viewport.width, s->viewport.height, s->has_scissor ? "set" : "default", s->scissor.offset.x, s->scissor.offset.y,
            s->scissor.extent.width, s->scissor.extent.height, (void *)s->vbuf[0].o, (unsigned long long)s->vbuf[0].off,
            (void *)s->vbuf[1].o, (unsigned long long)s->vbuf[1].off);
    }
    /* A texture that is also one of the pass's targets (CoreAnimation reads the backdrop it draws over) is a
       feedback loop Vulkan leaves undefined, and that hangs Adreno: such a draw samples a copy instead. */
    uint32_t feedback = 0;
    for (uint32_t k = 0; k < pp->nbindings; k++) {
        int b = pp->bindings[k].binding, frag = b >= FRAG_BASE, local = frag ? b - FRAG_BASE : b;
        if (pp->bindings[k].type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || local < 32 || local >= 160) continue;
        Obj *o = frag ? s->ftex[local - 32] : s->vtex[local - 32];
        for (uint32_t i = 0; o && o->kind == 2 && i < s->nformats; i++)
            if (s->rt[i] && s->rt[i]->image == o->image &&
                s->rt[i]->base_mip + s->rt_level[i] >= o->base_mip &&
                s->rt[i]->base_mip + s->rt_level[i] - o->base_mip < (o->mips ? o->mips : 1)) feedback |= 1u << i;
    }
    if (feedback) v->feedback_draws++;
    uint32_t reads_dest = 0;
    for (uint32_t k = 0; k < pp->nbindings; k++) {
        int local = pp->bindings[k].binding - FRAG_BASE;
        if (local >= 200 && local < 208 && pp->bindings[k].type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
            reads_dest |= 1u << (local - 200);
    }
    uint32_t copies = (v->no_dest ? 0 : reads_dest) | feedback;
    if (copies) copy_targets(v, s, copies, feedback);
    for (uint32_t k = 0; k < pp->nbindings; k++) { /* textures over buffers and surfaces it samples */
        int b2 = pp->bindings[k].binding, frag = b2 >= FRAG_BASE, local = frag ? b2 - FRAG_BASE : b2;
        if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && local >= 32 && local < 160) {
            Obj *o = frag ? s->ftex[local - 32] : s->vtex[local - 32];
            over_texture(v, task, o);
            ensure_texture_uploaded(v, task, o);
            if (o && o->kind == 2 && o->surf) {
                int in_rt = 0;
                for (uint32_t ri = 0; ri < s->nformats; ri++)
                    if (s->rt[ri] && s->rt[ri]->surf == o->surf) { in_rt = 1; break; }
                if (!in_rt) ensure_surface_uploaded(v, o->surf);
            }
        }
    }
    VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = v->dpool,
                                      .descriptorSetCount = 1, .pSetLayouts = &pp->set_layout};
    VkDescriptorSet set;
    if (vkAllocateDescriptorSets(v->dev, &ai, &set) != VK_SUCCESS) { v->draws_skipped++; return; }
    VkWriteDescriptorSet w[96];
    VkDescriptorBufferInfo bi[96];
    VkDescriptorImageInfo ii[96];
    uint64_t voffs[31], foffs[31];
    for (int i = 0; i < 31; i++) voffs[i] = s->vbuf[i].off, foffs[i] = s->fbuf[i].off;
    for (uint32_t k = 0; k < pp->nbindings; k++) {
        int b = pp->bindings[k].binding, frag = b >= FRAG_BASE, local = frag ? b - FRAG_BASE : b;
        w[k] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = (uint32_t)b,
                                      .descriptorCount = 1, .descriptorType = pp->bindings[k].type};
        if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            if (local == 250) {
                if (arena_offsets(v, frag ? foffs : voffs, &bi[k])) bi[k] = (VkDescriptorBufferInfo){v->dummy_buffer.buffer, 0, VK_WHOLE_SIZE};
            } else {
                Obj *o = local < 31 ? (frag ? s->fbuf[local].o : s->vbuf[local].o) : NULL;
                refresh_buffer(v, task, o, 0);
                if (o && o->kind == 1) o->gpu_use_seq = v->submit_seq + 1;
                bi[k] = (VkDescriptorBufferInfo){o && o->kind == 1 ? o->buffer : v->dummy_buffer.buffer, 0, VK_WHOLE_SIZE};
                if (v->dummy_tex_for[0] == '+' && strstr(pp->d.label, v->dummy_tex_for + 1)) bi[k].buffer = v->dummy_buffer.buffer;
            }
            w[k].pBufferInfo = &bi[k];
        } else if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            Obj *o = local >= 32 && local < 160 ? (frag ? s->ftex[local - 32] : s->vtex[local - 32]) : NULL;
            VkImageView view = v->dummy_storage_view;
            VkFormat imgf = o && o->kind == 2 ? (o->surf ? o->surf->format : o->format) : VK_FORMAT_UNDEFINED;
            VkFormat sfmt = o && o->kind == 2 ? storage_format(v, o->format) : VK_FORMAT_UNDEFINED;
            if (o && o->kind == 2 && o->image && storage_format(v, imgf) && sfmt) {
                VkImageView sv = make_view_for(v, o->image, sfmt, o->base_mip, 1);
                if (sv) view = sv, bury(v, G_VIEW, (uint64_t)sv); /* freed once this exec is done */
            } else {
                v->writes_lost++;
                static int told_lost;
                if (told_lost++ < 8)
                    say(v, "texture write lost: %s binds %s (format %d, image format %d, %ux%u)", pp->d.label,
                        !o ? "nothing" : o->kind != 2 ? "a non-texture" : "a texture", o && o->kind == 2 ? o->format : -1, imgf,
                        o && o->kind == 2 ? o->w : 0, o && o->kind == 2 ? o->h : 0);
            }
            ii[k] = (VkDescriptorImageInfo){.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
            w[k].pImageInfo = &ii[k];
        } else if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
            Obj *o = local >= 32 && local < 160 ? (frag ? s->ftex[local - 32] : s->vtex[local - 32]) : NULL;
            VkImageView view = o && o->kind == 2 && o->view ? sampled_view(v, o) : v->dummy_image.view;
            if (frag && local >= 200 && local < 200 + (int)s->nformats &&
                (copies & (1u << (local - 200))) && s->dest_view[local - 200]) view = s->dest_view[local - 200];
            for (uint32_t i = 0; feedback && o && o->kind == 2 && i < s->nformats; i++)
                if (s->rt[i] && s->rt[i]->image == o->image && s->dest_view[i]) view = s->dest_view[i];
            if (v->dummy_tex_for[0] && strstr(pp->d.label, v->dummy_tex_for + (v->dummy_tex_for[0] == '+'))) view = v->dummy_image.view;
            if (pp->bindings[k].dim != DIM_2D) view = v->dummy_view[pp->bindings[k].dim]; /* guest images are only made 2D yet */
            ii[k] = (VkDescriptorImageInfo){.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
            w[k].pImageInfo = &ii[k];
        } else {
            Obj *o = local >= 160 && local < 176 ? (frag ? s->fsamp[local - 160] : s->vsamp[local - 160]) : NULL;
            ii[k] = (VkDescriptorImageInfo){.sampler = o && o->kind == 3 ? o->sampler : v->default_sampler};
            w[k].pImageInfo = &ii[k];
        }
    }
    vkUpdateDescriptorSets(v->dev, pp->nbindings, w, 0, NULL);
    vkCmdBindPipeline(v->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl);
    vkCmdBindDescriptorSets(v->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pp->layout, 0, 1, &set, 0, NULL);
    VkViewport vp = s->has_viewport ? s->viewport : (VkViewport){0, (float)s->height, (float)s->width, -(float)s->height, 0, 1};
    VkRect2D sc = s->has_scissor ? s->scissor : (VkRect2D){{0, 0}, {s->width, s->height}};
    vkCmdSetViewport(v->cb, 0, 1, &vp);
    vkCmdSetScissor(v->cb, 0, 1, &sc);
    static const VkPrimitiveTopology topo[] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
                                               VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP};
    cmd_set_topology(v->cb, topo[prim]);
    cmd_set_cull(v->cb, s->cull);
    cmd_set_front(v->cb, s->front);
    vkCmdSetBlendConstants(v->cb, s->blend_color);
    { /* depth and stencil, from the state set (104) and the references (119); off without the attachment */
        const MtldDepthStencil *d = s->ds_obj && s->ds_obj->kind == 8 ? s->ds_obj->ds : NULL;
        int depth_on = d && s->depth_format;
        cmd_depth_test(v->cb, depth_on);
        cmd_depth_write(v->cb, depth_on && d->depth_write);
        cmd_depth_compare(v->cb, depth_on ? (VkCompareOp)d->depth_compare : VK_COMPARE_OP_ALWAYS);
        int stencil_on = d && s->stencil_format && (d->stencil_front || d->stencil_back);
        cmd_stencil_test(v->cb, stencil_on);
        for (int f = 0; f < 2; f++) {
            VkStencilFaceFlags face = f ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
            if (stencil_on) {
                cmd_stencil_op(v->cb, face, (VkStencilOp)d->side[f].fail, (VkStencilOp)d->side[f].pass, (VkStencilOp)d->side[f].depth_fail,
                               (VkCompareOp)d->side[f].compare);
                vkCmdSetStencilCompareMask(v->cb, face, d->side[f].read_mask);
                vkCmdSetStencilWriteMask(v->cb, face, d->side[f].write_mask);
            } else {
                cmd_stencil_op(v->cb, face, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
                vkCmdSetStencilCompareMask(v->cb, face, 0xff);
                vkCmdSetStencilWriteMask(v->cb, face, 0);
            }
            vkCmdSetStencilReference(v->cb, face, s->stencil_ref[f]);
        }
    }
    { /* debugging the flicker (SPIRV_DIR/drawlog): the next draws, with their target, scissor and stencil */
        static int left = -1;
        static time_t checked;
        time_t now = time(NULL);
        if (now != checked) {
            checked = now;
            char df[600];
            snprintf(df, sizeof df, "%s/drawlog", v->spirv_dir);
            if (!access(df, F_OK)) unlink(df), left = 400;
        }
        if (left > 0) {
            left--;
            /* and, for the hello lettering (Tcma pipelines), its mask and result as images */
            if (((strstr(pp->d.label, "PRGhAXm_TimgA2Xhfcu_Isrc") && s->rt[0] && !s->rt[0]->surf && s->rt[0]->w == 1280) ||
                 strstr(pp->d.label, "Tc3x")) && !v->dump_obj && v->dumped < 8) {
                Obj *m = NULL;
                for (int i = 0; i < 8 && !m; i++) if (s->ftex[i] && s->ftex[i]->kind == 2 && s->ftex[i]->image && s->ftex[i]->w > 64) m = s->ftex[i];
                v->dump_obj = (v->dumped % 2 == 0 && m) ? m : s->rt[0];
                say(v, "draw: dumping %s of %s: %ux%u format %d a8 %d", v->dump_obj == m ? "mask" : "target", pp->d.label,
                    v->dump_obj ? v->dump_obj->w : 0, v->dump_obj ? v->dump_obj->h : 0, v->dump_obj ? v->dump_obj->format : -1,
                    v->dump_obj ? v->dump_obj->a8 : -1);
            }
            const MtldDepthStencil *d = s->ds_obj && s->ds_obj->kind == 8 ? s->ds_obj->ds : NULL;
            say(v, "draw: exec %llu task %u into %s %llu %ux%u: %s scissor %s(tag %u) %d,%d %ux%u viewport(tag %u) %.0f,%.0f %.0fx%.0f cull %u front %u stencil %s fmt %d ref %u",
                (unsigned long long)v->exec_serial, task, s->rt[0] && s->rt[0]->surf ? "surface" : "texture",
                s->rt[0] && s->rt[0]->surf ? (unsigned long long)s->rt[0]->surf->mapping : 0ull, s->width, s->height,
                pp->d.label[0] ? pp->d.label : pp->fname, s->has_scissor ? "set" : "none", s->scissor_tag,
                sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height, s->viewport_tag, vp.x, vp.y, vp.width, vp.height,
                s->cull, s->front, d && (d->stencil_front || d->stencil_back) ? "on" : "off",
                s->stencil_format, s->stencil_ref[0]);
            { /* the textures it samples */
                char tx[400] = "";
                for (uint32_t k = 0; k < pp->nbindings && strlen(tx) < 300; k++) {
                    int b2 = pp->bindings[k].binding, frag = b2 >= FRAG_BASE, local = frag ? b2 - FRAG_BASE : b2;
                    if (pp->bindings[k].type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || local < 32 || local >= 160) continue;
                    Obj *o = frag ? s->ftex[local - 32] : s->vtex[local - 32];
                    snprintf(tx + strlen(tx), sizeof tx - strlen(tx), " [%d: %s %ux%u f%d%s gpu_wrote %d host_valid %d", local,
                             !o ? "none" : o->kind != 2 ? "not a texture" : o->surf ? "surface" : "texture", o ? o->w : 0, o ? o->h : 0,
                             o ? (int)o->format : -1, o && o->surf ? (o->surf->gpu_owned ? " gpu" : " cpu") : "",
                             o ? o->gpu_wrote : 0, o ? o->host_valid : 0);
                    if (o && o->over)
                        snprintf(tx + strlen(tx), sizeof tx - strlen(tx), " over buf %p+%llu row %llu, buf gpu_wrote %d stale %d version %llu/%llu",
                                 (void *)o->over, (unsigned long long)o->over_offset, (unsigned long long)o->over_row, o->over->gpu_wrote,
                                 o->over->host_stale, (unsigned long long)o->copied_version, (unsigned long long)o->over->version);
                    snprintf(tx + strlen(tx), sizeof tx - strlen(tx), "]");
                }
                for (uint32_t k = 0; k < pp->nbindings && strlen(tx) < 360; k++) {
                    int b2 = pp->bindings[k].binding, frag = b2 >= FRAG_BASE, local = frag ? b2 - FRAG_BASE : b2;
                    if (pp->bindings[k].type != VK_DESCRIPTOR_TYPE_SAMPLER || local < 160 || local >= 176) continue;
                    Obj *o = frag ? s->fsamp[local - 160] : s->vsamp[local - 160];
                    snprintf(tx + strlen(tx), sizeof tx - strlen(tx), " {sampler %d: %s unnorm %d}", local,
                             !o ? "none" : o->kind == 3 ? "made" : "kind?", o && o->kind == 3 ? o->unnorm_sampler : -1);
                }
                if (tx[0]) say(v, "draw:   samples%s", tx);
            }
            /* and where its vertices are: the position attribute of the first few */
            if (pp->d.nattributes && s->width >= 400) {
                const MtldAttribute *at = &pp->d.attributes[0];
                uint32_t b = at->buffer < 31 ? at->buffer : 0, stride = b < MTLD_MAX_LAYOUTS ? pp->d.layouts[b].stride : 0;
                Obj *vb = s->vbuf[b].o;
                char t[300] = "";
                if (!vb || vb->kind != 1 || !vb->map) snprintf(t, sizeof t, " (no map: %s)", vb ? "buffer" : "none");
                if (vb && vb->kind == 1 && vb->map && stride) {
                    for (uint64_t k = 0; k < 4 && k < (args.indexed ? 4 : args.count); k++) {
                        uint64_t o = s->vbuf[b].off + (args.indexed ? k : args.first + k) * (uint64_t)stride + at->offset;
                        if (o + 8 > vb->length) break;
                        float xy[2], uv[4] = {0};
                        memcpy(xy, (uint8_t *)vb->map + o, 8);
                        if (stride >= 32 && o + 32 <= vb->length) memcpy(uv, (uint8_t *)vb->map + o + 16, 16);
                        snprintf(t + strlen(t), sizeof t - strlen(t), " (%.1f,%.1f|%.3f,%.3f,%.3f,%.3f)", xy[0], xy[1], uv[0], uv[1], uv[2], uv[3]);
                    }
                }
                say(v, "draw:   vertices: %llu from %llu, attr0 fmt %u buffer %u off %u stride %u, %s at %llu of %llu%s", (unsigned long long)args.count,
                    (unsigned long long)args.first, at->format, b, at->offset, stride, vb ? "buffer" : "inline/none",
                    (unsigned long long)s->vbuf[b].off, vb ? (unsigned long long)vb->length : 0ull, t);
            }
        }
    }
    if (!args.indexed) {
        vkCmdDraw(v->cb, (uint32_t)args.count, (uint32_t)args.instances, (uint32_t)args.first, (uint32_t)args.first_instance);
    } else {
        Obj *ib = object(v, args.index_ref, task);
        refresh_buffer(v, task, ib, 0);
        uint32_t index_bytes = args.index_type ? 4 : 2;
        if (!ib || ib->kind != 1 || args.index_type > 1 || args.index_offset % index_bytes ||
            args.index_offset > ib->length || args.count > (ib->length - args.index_offset) / index_bytes) {
            v->draws_skipped++;
            v->skip_why[5]++;
            return;
        }
        vkCmdBindIndexBuffer(v->cb, ib->buffer, args.index_offset, args.index_type ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
        ib->gpu_use_seq = v->submit_seq + 1;
        vkCmdDrawIndexed(v->cb, (uint32_t)args.count, (uint32_t)args.instances, 0,
                         (int32_t)args.vertex_offset, (uint32_t)args.first_instance);
    }
    /* Render-target copies only outlive draws that could not write them.
       Storage writes can alias an attachment irrespective of the color mask. */
    int writes_image = 0;
    for (uint32_t k = 0; k < pp->nbindings; k++)
        writes_image |= pp->bindings[k].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    for (uint32_t i = 0; i < s->nformats; i++) {
        const MtldAttachment *a = i < pp->d.nattachments ? &pp->d.attachments[i] : NULL;
        if (writes_image || (a && a->pixel_format && a->write_mask)) {
            s->rt_dirty[i] = 1;
            if (s->rt[i] && s->rt[i]->surf) {
                Surf *sf = s->rt[i]->surf;
                sf->gpu_owned = 1;
                sf->gpu_gen++;
            }
            if (s->dest_is_zero[i]) {
                s->dest_view[i] = VK_NULL_HANDLE;
                s->dest_is_zero[i] = 0;
                s->dest_region[i] = (VkRect2D){0};
                s->dest_dirty[i] = (VkRect2D){0};
            } else if (s->dest_view[i]) {
                VkRect2D wrect = writes_image ? (VkRect2D){{0, 0}, {s->width, s->height}} : clip_scissor_to_viewport(s, sc);
                s->dest_dirty[i] = rect_union(s->dest_dirty[i], wrect);
            }
        }
    }
    if (pp->has_rw_buf) v->cur_exec_wrote_buf = 1;
    v->draws++;
    if (v->nan_pass_left > 0) {
        const char *nm = pp->d.label[0] ? pp->d.label : pp->fname;
        const char *sh = strncmp(nm, "com.apple.coreanimation.", 24) ? nm : nm + 24;
        if (!strstr(s->labels, sh) && strlen(s->labels) + strlen(sh) + 2 < sizeof s->labels)
            strcat(s->labels, s->labels[0] ? " " : ""), strcat(s->labels, sh);
    }
    if (s->rt[0] && s->rt[0]->surf && s->rt[0]->w >= 640) {
        snprintf(v->last_scanout_pipe, sizeof v->last_scanout_pipe, "%s", pp->d.label[0] ? pp->d.label : pp->fname);
    }
    if (v->isolate[0] && (!strcmp(v->isolate, "*") || strstr(pp->d.label, v->isolate))) isolate_draw(v, s, pp, tag, p);
}

/* A texture over a buffer, used by a draw or a dispatch: its image from the buffer's bytes, once an exec. The exec's
   resource list names the buffer, not always the texture (Language Chooser's lines of text: "English" in the
   buffer, an empty image), so this is done where it is used; a render pass open around it is paused and resumed. */
static void over_texture(HvVulkan *v, uint32_t task, Obj *o) {
    if (o && o->kind == 2 && !o->over && o->img_parent && o->img_parent->over) o = o->img_parent;
    if (!o || o->kind != 2 || !o->over || !o->over_row || !o->image || o->tex_copied_exec == v->exec_serial) return;
    o->tex_copied_exec = v->exec_serial;
    int invalidated = o->over->host_stale;
    if (o->gpu_wrote && !invalidated) return; /* drawn into on the GPU: its image is the newest copy */
    if (o->over->kind == 1 && o->over->map &&
        (o->over->host_stale || (!o->over->gpu_wrote && o->over->copied_exec != v->exec_serial))) {
        if (o->over->host_stale) drain_in_flight(v);
        guest_buffer_copy(v, task, o->over, 0), o->over->copied_exec = v->exec_serial, o->over->host_stale = 0, v->over_refreshes++;
    }
    if (invalidated) o->gpu_wrote = 0;
    if (o->over->kind != 1 || !o->over->buffer || o->over->version == o->copied_version) return;
    uint32_t bpp = format_bytes(o->format);
    uint64_t width_bytes = (uint64_t)o->w * bpp;
    if (is_depth(o->format) || o->over_row < width_bytes || o->over_row % bpp ||
        o->over_offset > o->over->length || width_bytes > o->over->length - o->over_offset ||
        o->h - 1 > (o->over->length - o->over_offset - width_bytes) / o->over_row) return;
    o->copied_version = o->over->version;
    VkBufferImageCopy c = {.bufferOffset = o->over_offset, .bufferRowLength = (uint32_t)(o->over_row / bpp),
                           .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {o->w, o->h, 1}};
    int was;
    oneshot_begin(v, &was);
    barrier(v);
    vkCmdCopyBufferToImage(v->cb, o->over->buffer, o->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    o->over->gpu_use_seq = v->submit_seq + 1;
    barrier(v);
    oneshot_end(v, was);
}

/* ---- Compute encoders (type 1) ---- */
typedef struct {
    Obj *pipe_obj;
    struct { Obj *o; uint64_t off; } buf[31];
    Obj *tex[128], *samp[16];
} CState;

/* 200 {threadgroups, threads per group} and 202 {threads, threads per group}, MTLSizes of three u64. */
/* Debugging the black/white background: which kernel writes NaN. After a dispatch, its half-float storage textures are
   copied to buffers; once that submit is done (checked at the next exec) their NaNs are counted and logged. */
static uint8_t half_byte(uint16_t h);
static void nan_scan(HvVulkan *v) {
    uint32_t keep = 0;
    for (uint32_t i = 0; i < v->nan_pending; i++) {
        if (v->nan_check[i].seq > v->submit_seq) { v->nan_check[keep++] = v->nan_check[i]; continue; }
        wait_for_seq(v, v->nan_check[i].seq);
        const uint16_t *h = v->nan_check[i].map;
        uint64_t n = (uint64_t)v->nan_check[i].w * v->nan_check[i].h * (v->nan_check[i].bpp / 2), nan = 0, big = 0;
        for (uint64_t k = 0; k < n; k++) {
            uint16_t e = (h[k] >> 10) & 31;
            if (e == 31) nan++;
            else if (e >= 15 && !(h[k] & 0x8000)) big++;
        }
        if (!strncmp(v->nan_check[i].name, "dump ", 5) && v->nan_check[i].bpp == 8) { /* debugging the grey strip */
            char path[800];
            snprintf(path, sizeof path, "%s/../shots/tex-%ux%u-%llu-%s.ppm", v->spirv_dir, v->nan_check[i].w, v->nan_check[i].h,
                     (unsigned long long)v->nan_check[i].serial, v->nan_check[i].name + 5);
            FILE *f = fopen(path, "wb");
            if (f) {
                fprintf(f, "P6\n%u %u\n255\n", v->nan_check[i].w, v->nan_check[i].h);
                for (uint64_t k = 0; k < (uint64_t)v->nan_check[i].w * v->nan_check[i].h; k++) {
                    uint8_t o[3] = {half_byte(h[k * 4]), half_byte(h[k * 4 + 1]), half_byte(h[k * 4 + 2])};
                    fwrite(o, 1, 3, f);
                }
                fclose(f);
            }
        }
        if (v->nan_check[i].quiet && v->nan_check[i].w == 1280 && v->nan_check[i].h == 720) { /* debugging the grey strip */
            static uint64_t last;
            uint64_t px;
            memcpy(&px, h + ((size_t)360 * 1280 + 150) * 4, 8);
            static int told;
            if (px != last && told++ < 80)
                say(v, "strip pixel: exec %llu %s: %04x %04x %04x %04x", (unsigned long long)v->nan_check[i].serial, v->nan_check[i].name,
                    (unsigned)(px & 0xffff), (unsigned)(px >> 16 & 0xffff), (unsigned)(px >> 32 & 0xffff), (unsigned)(px >> 48));
            last = px;
        }
        if (v->nan_check[i].quiet && !nan) { vkUnmapMemory(v->dev, v->nan_check[i].mem), vkDestroyBuffer(v->dev, v->nan_check[i].buf, NULL), vkFreeMemory(v->dev, v->nan_check[i].mem, NULL); continue; }
        if (v->nan_check[i].quiet && v->nan_pass_told++ > 60) v->nan_pass_left = 0;
        say(v, "%s check: exec %llu kernel %s wrote %ux%u (format %d): %llu NaN/inf, %llu above 1 of %llu",
            v->nan_check[i].quiet ? "pass" : "dispatch", (unsigned long long)v->nan_check[i].serial, v->nan_check[i].name, v->nan_check[i].w, v->nan_check[i].h, v->nan_check[i].f,
            (unsigned long long)nan, (unsigned long long)big, (unsigned long long)n);
        vkUnmapMemory(v->dev, v->nan_check[i].mem), vkDestroyBuffer(v->dev, v->nan_check[i].buf, NULL), vkFreeMemory(v->dev, v->nan_check[i].mem, NULL);
    }
    v->nan_pending = keep;
}
static void nan_watch(HvVulkan *v, Obj *o, const char *name) {
    if (!o || o->kind != 2 || !o->image || o->samples > 1 || v->nan_pending >= 16) return;
    uint32_t bpp = o->format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : o->format == VK_FORMAT_R16G16_SFLOAT ? 4 : o->format == VK_FORMAT_R16_SFLOAT ? 2 : 0;
    if (!bpp) return;
    struct NanCheck *c = &v->nan_check[v->nan_pending];
    memset(c, 0, sizeof *c);
    if (make_buffer(v, (VkDeviceSize)o->w * o->h * bpp, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &c->buf, &c->mem, &c->map)) return;
    VkBufferImageCopy bc = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, o->base_mip, 0, 1}, .imageExtent = {o->w, o->h, 1}};
    vkCmdCopyImageToBuffer(v->cb, o->image, VK_IMAGE_LAYOUT_GENERAL, c->buf, 1, &bc);
    c->seq = v->submit_seq + 1, c->serial = v->exec_serial, c->w = o->w, c->h = o->h, c->bpp = bpp, c->f = o->format;
    snprintf(c->name, sizeof c->name, "%s", name);
    v->nan_pending++;
}

static void dispatch(HvVulkan *v, CState *c, uint32_t task, uint32_t tag, const uint8_t *p, uint32_t size) {
    Pipe *pp = c->pipe_obj && c->pipe_obj->kind == 7 ? c->pipe_obj->pipe : NULL;
    if (size < 48 || !pp || pp->broken) {
        v->dispatches_skipped++;
        static int told;
        if (told++ < 10)
            say(v, "dispatch skipped: %s", size < 48 ? "short record" : !c->pipe_obj ? "no pipeline set" : c->pipe_obj->kind != 7 ? "pipeline object not a compute pipeline"
                                         : !pp ? "no pipeline" : pp->why);
        return;
    }
    uint64_t a[3], b[3];
    memcpy(a, p, 24), memcpy(b, p + 24, 24);
    uint32_t spec[24] = {(uint32_t)(b[0] ? b[0] : 1), (uint32_t)(b[1] ? b[1] : 1), (uint32_t)(b[2] ? b[2] : 1)};
    for (uint32_t i = 0; i < pp->nswap && i < 8; i++) { /* a BGRA8 write texture goes through an RGBA8 view */
        int local = pp->swap_rb[i];
        Obj *o = local >= 32 && local < 160 ? c->tex[local - 32] : NULL;
        spec[3 + i] = o && o->kind == 2 && !storage_ok(v, o->format) && storage_format(v, o->format) ? 1 : 0;
    }
    for (uint32_t i = 0; i < pp->nunnorm && 3 + pp->nswap + i < 24; i++) {
        int local = pp->unnorm_samp[i];
        Obj *o = local >= 160 && local < 176 ? c->samp[local - 160] : NULL;
        spec[3 + pp->nswap + i] = o && o->kind == 3 && o->unnorm_sampler ? 1 : 0;
    }
    uint32_t groups[3];
    for (int i = 0; i < 3; i++) groups[i] = tag == 200 ? (uint32_t)a[i] : (uint32_t)((a[i] + spec[i] - 1) / spec[i]);
    if (!groups[0] || !groups[1] || !groups[2]) return;
    VkPipeline pl = compute_variant(v, pp, spec);
    if (!pl) { v->dispatches_skipped++; return; }
    for (uint32_t k = 0; k < pp->nbindings; k++)
        if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && pp->bindings[k].binding >= 32 && pp->bindings[k].binding < 160) {
            Obj *o = c->tex[pp->bindings[k].binding - 32];
            over_texture(v, task, o);
            ensure_texture_uploaded(v, task, o);
            if (o && o->kind == 2 && o->surf) ensure_surface_uploaded(v, o->surf);
        }
    VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = v->dpool,
                                      .descriptorSetCount = 1, .pSetLayouts = &pp->set_layout};
    VkDescriptorSet set;
    if (vkAllocateDescriptorSets(v->dev, &ai, &set) != VK_SUCCESS) { v->dispatches_skipped++; return; }
    VkWriteDescriptorSet w[96];
    VkDescriptorBufferInfo bi[96];
    VkDescriptorImageInfo ii[96];
    uint64_t offs[31];
    for (int i = 0; i < 31; i++) offs[i] = c->buf[i].off;
    for (uint32_t k = 0; k < pp->nbindings; k++) {
        int b2 = pp->bindings[k].binding;
        w[k] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = (uint32_t)b2,
                                      .descriptorCount = 1, .descriptorType = pp->bindings[k].type};
        if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            if (b2 == 250) {
                if (arena_offsets(v, offs, &bi[k])) bi[k] = (VkDescriptorBufferInfo){v->dummy_buffer.buffer, 0, VK_WHOLE_SIZE};
            } else {
                Obj *o = b2 < 31 ? c->buf[b2].o : NULL;
                refresh_buffer(v, task, o, 0);
                if (o && o->kind == 1) o->gpu_use_seq = v->submit_seq + 1;
                bi[k] = (VkDescriptorBufferInfo){o && o->kind == 1 ? o->buffer : v->dummy_buffer.buffer, 0, VK_WHOLE_SIZE};
            }
            w[k].pBufferInfo = &bi[k];
        } else if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            Obj *o = b2 >= 32 && b2 < 160 ? c->tex[b2 - 32] : NULL;
            VkImageView view = v->dummy_storage_view;
            VkFormat imgf = o && o->kind == 2 ? (o->surf ? o->surf->format : o->format) : VK_FORMAT_UNDEFINED;
            VkFormat sfmt = o && o->kind == 2 ? storage_format(v, o->format) : VK_FORMAT_UNDEFINED;
            if (o && o->kind == 2 && o->image && storage_format(v, imgf) && sfmt) {
                VkImageView sv = make_view_for(v, o->image, sfmt, o->base_mip, 1);
                if (sv) view = sv, bury(v, G_VIEW, (uint64_t)sv);
                o->gpu_wrote = 1;
                if (o->surf) o->surf->gpu_owned = 1, o->surf->drawn = 1, o->surf->writeback_needed = 1, o->surf->gpu_gen++;
            } else v->writes_lost++;
            ii[k] = (VkDescriptorImageInfo){.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
            w[k].pImageInfo = &ii[k];
        } else if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
            Obj *o = b2 >= 32 && b2 < 160 ? c->tex[b2 - 32] : NULL;
            VkImageView view = o && o->kind == 2 && o->view ? sampled_view(v, o) : v->dummy_image.view;
            if (pp->bindings[k].dim != DIM_2D) view = v->dummy_view[pp->bindings[k].dim];
            ii[k] = (VkDescriptorImageInfo){.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
            w[k].pImageInfo = &ii[k];
        } else {
            Obj *o = b2 >= 160 && b2 < 176 ? c->samp[b2 - 160] : NULL;
            ii[k] = (VkDescriptorImageInfo){.sampler = o && o->kind == 3 ? o->sampler : v->default_sampler};
            w[k].pImageInfo = &ii[k];
        }
    }
    vkUpdateDescriptorSets(v->dev, pp->nbindings, w, 0, NULL);
    barrier(v);
    vkCmdBindPipeline(v->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
    vkCmdBindDescriptorSets(v->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pp->layout, 0, 1, &set, 0, NULL);
    vkCmdDispatch(v->cb, groups[0], groups[1], groups[2]);
    barrier(v);
    if (v->nan_left > 0) {
        v->nan_left--;
        for (uint32_t k = 0; k < pp->nbindings; k++)
            if (pp->bindings[k].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
                int b2 = pp->bindings[k].binding;
                nan_watch(v, b2 >= 32 && b2 < 160 ? c->tex[b2 - 32] : NULL, pp->d.label[0] ? pp->d.label : pp->fname);
            }
        barrier(v);
    }
    if (pp->has_rw_buf) v->cur_exec_wrote_buf = 1;
    v->dispatches++;
}

static void compute(HvVulkan *v, CState *c, uint32_t task, uint32_t tag, const uint8_t *p, uint32_t size) {
    switch (tag) {
    case 208: c->pipe_obj = size >= 4 ? object(v, U32(0), task) : NULL; break;
    case 203: { /* buffers: {index, count, {ref, offset u64}...} */
        uint32_t index = U32(0), count = U32(4);
        for (uint32_t i = 0; i < count && index + i < 31 && 8 + i * 12 + 12 <= size; i++)
            c->buf[index + i].o = object(v, U32(8 + i * 12), task), c->buf[index + i].off = U64(12 + i * 12);
        break;
    }
    case 207: if (size >= 12 && U32(0) < 31) c->buf[U32(0)].off = U64(4); break;
    case 206: { /* textures: {index, count, refs} */
        uint32_t index = U32(0), count = U32(4);
        for (uint32_t i = 0; i < count && index + i < 128 && 8 + i * 4 + 4 <= size; i++) c->tex[index + i] = object(v, U32(8 + i * 4), task);
        break;
    }
    case 204: { /* samplers */
        uint32_t index = U32(0), count = U32(4);
        for (uint32_t i = 0; i < count && index + i < 16 && 8 + i * 4 + 4 <= size; i++) c->samp[index + i] = object(v, U32(8 + i * 4), task);
        break;
    }
    case 200: case 202: dispatch(v, c, task, tag, p, size); break;
    case 214: case 215: barrier(v); break;
    default: break; /* fences (212, 213): submits are in order and waited for; stage-in, threadgroup memory: later */
    }
}

/* Metal also sends arrays of scissor rectangles and viewports (118/131). Its driver leaves a small
   header before the array; pvg_metal.m finds it by taking the record size modulo the element size.
   Our pipelines use one viewport, so apply the first rectangle, and report multi-viewport draws. */
static void set_scissor(State *s, const uint8_t *p) {
    uint64_t r[4];
    memcpy(r, p, sizeof r);
    uint64_t x = r[0] < s->width ? r[0] : s->width;
    uint64_t y = r[1] < s->height ? r[1] : s->height;
    s->scissor = (VkRect2D){{(int32_t)x, (int32_t)y},
                           {(uint32_t)(r[2] < s->width - x ? r[2] : s->width - x),
                            (uint32_t)(r[3] < s->height - y ? r[3] : s->height - y)}};
    s->has_scissor = 1;
}

static void set_viewport(State *s, const uint8_t *p) {
    double d[6];
    memcpy(d, p, sizeof d);
    s->viewport = (VkViewport){(float)d[0], (float)(d[1] + d[3]), (float)d[2], -(float)d[3], (float)d[4], (float)d[5]};
    s->has_viewport = 1;
}

static void render(HvVulkan *v, State *s, uint32_t task, uint32_t tag, const uint8_t *p, uint32_t size) {
    switch (tag) {
    case 101: if (size >= 16) memcpy(s->blend_color, p, sizeof s->blend_color); break;
    case 107: if (size >= 4 && U32(0) <= 2) s->cull = (VkCullModeFlags)U32(0); break;
    case 115: if (size >= 4 && U32(0) <= 1) s->front = U32(0) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE; break;
    case 116: s->pipe_obj = object(v, U32(0), task); break;
    case 104: s->ds_obj = object(v, U32(0), task); break;                    /* depth/stencil state */
    case 119: if (size >= 8) s->stencil_ref[0] = U32(0), s->stencil_ref[1] = U32(4); break; /* front, back */
    case 125: case 110: { /* vertex, fragment buffers: {index, count}, {ref, offset}... */
        uint32_t index = U32(0), count = U32(4);
        for (uint32_t i = 0; i < count && index + i < 31 && 8 + i * 12 + 12 <= size; i++) {
            Obj *o = object(v, U32(8 + i * 12), task);
            if (tag == 125) s->vbuf[index + i].o = o, s->vbuf[index + i].off = U64(12 + i * 12);
            else s->fbuf[index + i].o = o, s->fbuf[index + i].off = U64(12 + i * 12);
        }
        break;
    }
    case 126: if (U32(0) < 31) s->vbuf[U32(0)].off = U64(4); break;
    case 111: if (U32(0) < 31) s->fbuf[U32(0)].off = U64(4); break;
    case 114: case 129: { /* fragment, vertex textures */
        uint32_t index = U32(0), count = U32(4);
        for (uint32_t i = 0; i < count && index + i < 128 && 8 + i * 4 + 4 <= size; i++)
            (tag == 114 ? s->ftex : s->vtex)[index + i] = object(v, U32(8 + i * 4), task);
        break;
    }
    case 112: case 127: case 113: case 128: { /* fragment, vertex samplers (113/128 with LOD clamps after) */
        uint32_t index = U32(0), count = U32(4);
        for (uint32_t i = 0; i < count && index + i < 16 && 8 + i * 4 + 4 <= size; i++)
            ((tag == 112 || tag == 113) ? s->fsamp : s->vsamp)[index + i] = object(v, U32(8 + i * 4), task);
        break;
    }
    case 117: { /* one MTLScissorRect: four NSUIntegers */
        if (size >= 32) set_scissor(s, p), s->scissor_tag = tag;
        break;
    }
    case 118: { /* setScissorRects: optional header, then 32-byte rectangles */
        uint32_t head = size % 32, count = (size - head) / 32;
        if (count) set_scissor(s, p + head), s->scissor_tag = tag;
        if (count > 1) {
            static int told;
            if (told++ < 8) say(v, "render task %u: %u scissor rects; replay supports the first", task, count);
        }
        break;
    }
    case 130: { /* MTLViewport: Metal's y points up in clip space, so flip it */
        if (size >= 48) set_viewport(s, p), s->viewport_tag = tag;
        break;
    }
    case 131: { /* setViewports: optional header, then 48-byte viewports */
        uint32_t head = size % 48, count = (size - head) / 48;
        if (count) set_viewport(s, p + head), s->viewport_tag = tag;
        if (count > 1) {
            static int told;
            if (told++ < 8) say(v, "render task %u: %u viewports; replay supports the first", task, count);
        }
        break;
    }
    case 0: case 1: case 2: case 3: case 4: case 5: case 6: case 7:
    case 8: case 9: case 10: case 11: case 28: case 29:
        draw(v, s, task, tag, p, size);
        break;
    default: break;
    }
}

/* A blit encoder's commands (pvg_metal.m's blit:): copies between buffers and textures, fills. */
static void blit(HvVulkan *v, uint32_t task, uint32_t tag, const uint8_t *p, uint32_t size) {
    if (tag == 307 && size >= 4) { /* generate mipmaps */
        Obj *t = object(v, U32(0), task);
        if (!t || t->kind != 2 || !t->image || t->mips < 2 || is_depth(t->format)) return;
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(v->phys, t->format, &props);
        VkFormatFeatureFlags required = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        if ((props.optimalTilingFeatures & required) != required) {
            v->blits_skipped++;
            return;
        }
        over_texture(v, task, t);
        ensure_texture_uploaded(v, task, t);
        if (t->surf) ensure_surface_uploaded(v, t->surf);
        for (uint32_t level = 1; level < t->mips; level++) {
            VkImageBlit region = {
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->base_mip + level - 1, 0, 1},
                .srcOffsets = {{0, 0, 0}, {mip_extent(t->w, level - 1), mip_extent(t->h, level - 1), 1}},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->base_mip + level, 0, 1},
                .dstOffsets = {{0, 0, 0}, {mip_extent(t->w, level), mip_extent(t->h, level), 1}},
            };
            barrier(v);
            vkCmdBlitImage(v->cb, t->image, VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region, VK_FILTER_LINEAR);
        }
        t->gpu_wrote = 1;
        if (t->surf) {
            t->surf->gpu_owned = 1, t->surf->drawn = 1, t->surf->gpu_gen++;
            if (video_plane_needs_writeback(t->surf) || (task != 2 && t->surf->bpp < 4))
                t->surf->writeback_needed = 1;
        }
        v->blits++;
        return;
    }
    if (size < 8) return;
    Obj *a = object(v, U32(0), task), *b = object(v, U32(4), task);
    barrier(v);
    switch (tag) {
    case 300: { /* buffer to texture: {buffer, texture, offset, row, image, size xyz, origin xyz, slice, level} */
        if (!a || a->kind != 1 || !b || b->kind != 2 || size < 0x54) break;
        if (U16(0x52) >= (b->mips ? b->mips : 1)) break;
        refresh_buffer(v, task, a, 1);
        uint32_t bpp = format_bytes(b->format);
        VkBufferImageCopy c = {.bufferOffset = U64(8), .bufferRowLength = (uint32_t)(U64(0x10) / bpp),
                               .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, b->base_mip + U16(0x52), 0, 1},
                               .imageOffset = {(int32_t)U64(0x38), (int32_t)U64(0x40), 0},
                               .imageExtent = {(uint32_t)U64(0x20), (uint32_t)U64(0x28), 1}};
        if (c.imageExtent.width && c.imageExtent.height) {
            vkCmdCopyBufferToImage(v->cb, a->buffer, b->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
            a->gpu_use_seq = v->submit_seq + 1;
        }
        if (b->surf) {
            b->surf->gpu_owned = 1, b->surf->drawn = 1, b->surf->gpu_gen++;
            if (video_plane_needs_writeback(b->surf) || (task != 2 && b->surf->bpp < 4))
                b->surf->writeback_needed = 1;
        }
        b->gpu_wrote = 1;
        break;
    }
    case 301: { /* buffer to buffer: {from, to, from offset, to offset, size} */
        if (!a || a->kind != 1 || !b || b->kind != 1 || size < 0x20) break;
        refresh_buffer(v, task, a, 1);
        VkBufferCopy c = {U64(8), U64(0x10), U64(0x18)};
        if (c.size) {
            vkCmdCopyBuffer(v->cb, a->buffer, b->buffer, 1, &c);
            a->gpu_use_seq = v->submit_seq + 1;
            b->gpu_use_seq = v->submit_seq + 1;
            v->cur_exec_wrote_buf = 1;
        }
        b->gpu_wrote = 1;
        break;
    }
    case 302: { /* texture to buffer: {texture, buffer, origin, size, offset, row, image, slice, level} */
        if (!a || a->kind != 2 || !b || b->kind != 1 || size < 0x54) break;
        if (U16(0x52) >= (a->mips ? a->mips : 1)) break;
        over_texture(v, task, a);
        ensure_texture_uploaded(v, task, a);
        if (a->surf) ensure_surface_uploaded(v, a->surf);
        uint32_t bpp = format_bytes(a->format);
        VkBufferImageCopy c = {.bufferOffset = U64(0x38), .bufferRowLength = (uint32_t)(U64(0x40) / bpp),
                               .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, a->base_mip + U16(0x52), 0, 1},
                               .imageOffset = {(int32_t)U64(8), (int32_t)U64(0x10), 0},
                               .imageExtent = {(uint32_t)U64(0x20), (uint32_t)U64(0x28), 1}};
        if (c.imageExtent.width && c.imageExtent.height) {
            vkCmdCopyImageToBuffer(v->cb, a->image, VK_IMAGE_LAYOUT_GENERAL, b->buffer, 1, &c);
            b->gpu_use_seq = v->submit_seq + 1;
            v->cur_exec_wrote_buf = 1;
        }
        b->gpu_wrote = 1;
        break;
    }
    case 303: { /* texture to texture: {from, to, from origin, size, to origin, from slice, level, to slice, level} */
        if (!a || a->kind != 2 || !b || b->kind != 2 || size < 0x58 || (a->samples > 1) != (b->samples > 1)) break;
        if (U16(0x52) >= (a->mips ? a->mips : 1) || U16(0x56) >= (b->mips ? b->mips : 1)) break;
        over_texture(v, task, a);
        ensure_texture_uploaded(v, task, a);
        if (a->surf) ensure_surface_uploaded(v, a->surf);
        VkImageCopy c = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, a->base_mip + U16(0x52), 0, 1}, .srcOffset = {(int32_t)U64(8), (int32_t)U64(0x10), 0},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, b->base_mip + U16(0x56), 0, 1}, .dstOffset = {(int32_t)U64(0x38), (int32_t)U64(0x40), 0},
                         .extent = {(uint32_t)U64(0x20), (uint32_t)U64(0x28), 1}};
        if (c.extent.width && c.extent.height) vkCmdCopyImage(v->cb, a->image, VK_IMAGE_LAYOUT_GENERAL, b->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        if (b->surf) {
            b->surf->gpu_owned = 1, b->surf->drawn = 1, b->surf->gpu_gen++;
            if (video_plane_needs_writeback(b->surf) || (task != 2 && b->surf->bpp < 4))
                b->surf->writeback_needed = 1;
        }
        b->gpu_wrote = 1;
        break;
    }
    case 306: { /* fill: {buffer, offset, length, value} */
        if (!a || a->kind != 1 || size < 21) break;
        uint32_t byte = p[20], word = byte * 0x01010101u;
        uint64_t off = U64(4) & ~3ull, len = U64(12) & ~3ull;
        if (len) {
            vkCmdFillBuffer(v->cb, a->buffer, off, len, word);
            a->gpu_use_seq = v->submit_seq + 1;
            v->cur_exec_wrote_buf = 1;
        }
        a->gpu_wrote = 1;
        break;
    }
    default: v->blits_skipped++; break;
    }
    v->blits++;
}

static int exec(HvVulkan *v, HvPvgLite *lite, uint32_t ch, uint32_t *cmd, const uint32_t *a, uint32_t len) {
    uint32_t task = a[0], nres = a[1], nbuf = a[2];
    if (12 + nres * 8ull + nbuf * 16ull > len || task >= MAX_TASKS) return -1;
    uint32_t slot_idx = v->cur_slot;
    wait_slot(v, slot_idx);
    bind_slot(v, slot_idx);
    v->execs++;
    const uint32_t *res = a + 3;
    const uint8_t *bufs = (const uint8_t *)(res + nres * 2);
    vkResetCommandBuffer(v->cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(v->cb, &bi);
    v->recording = 1;
    vkResetDescriptorPool(v->dev, v->dpool, 0);
    v->arena_used = 0;
    v->exec_serial++;
    /* What the guest wrote since: to the GPU's copies (surfaces: when their bytes changed). */
    for (Surf *sf = v->surfaces; sf; sf = sf->next) sf->drawn = 0, sf->writeback_needed = 0;
    for (uint32_t i = 0; i < nres; i++) {
        Obj *o = object(v, res[i * 2], task);
        if (!o) continue;
        if (o->kind == 1)
            refresh_buffer(v, task, o, (res[i * 2 + 1] & 1) || o->host_stale);
        else if (o->kind == 2 && o->tex_layout) {
            uint32_t flags = res[i * 2 + 1];
            if (flags & 1) o->guest_stale = 0, o->host_stale = 1;
            if (o->host_stale) o->host_valid = 0, o->host_stale = 0;
            /* A write can cover only part of a texture or blend with the existing pixels.
               Load authoritative guest pixels before recording the write. */
            if (!o->host_valid && !o->guest_stale) {
                texture_upload(v, task, o);
                o->tex_copied_exec = v->exec_serial;
                if (o->host_valid) o->gpu_wrote = 0;
            }
            if (flags & 2) o->guest_stale = 1;
        }
        else if (o->kind == 2 && o->surf && ((res[i * 2 + 1] & 1) || o->host_stale ||
                                           (!o->surf->gpu_owned && o->surf->checked_exec != v->exec_serial))) {
            if (o->host_stale) o->surf->uploaded = 0, o->host_stale = 0;
            /* a surface the CPU draws (window backing stores, glyph caches): to the GPU when its bytes changed.
               One the GPU drew too is checked when the guest says it wrote it: AppKit draws a window's
               contents with the CPU into a surface CoreAnimation cleared or drew on the GPU before. */
            o->surf->checked_exec = v->exec_serial;
            uint64_t h = surface_hash(v, o->surf);
            if (h != o->surf->hash || !o->surf->uploaded) {
                if (o->surf->gpu_owned) v->cpu_redraws++;
                if (surface_upload(v, o->surf)) o->surf->hash = h;
            }
        }
    }
    /* Refresh textures named in the resource list before their first use. */
    for (uint32_t i = 0; i < nres; i++) {
        Obj *o = object(v, res[i * 2], task);
        over_texture(v, task, o);
    }
    barrier(v);
    /* Pre-scan segment headers so pure graphics execs without rw SSBOs skip buffer snapshots and stay async. */
    int can_write_buf = v->any_rw_render_pipe;
    for (uint32_t b = 0; !can_write_buf && b < nbuf; b++) {
        uint64_t off, blen;
        memcpy(&off, bufs + b * 16, 8);
        memcpy(&blen, bufs + b * 16 + 8, 8);
        if (blen < 8 || blen > (64u << 20)) continue;
        uint8_t hdr[24];
        uint32_t hlen = blen < sizeof hdr ? (uint32_t)blen : (uint32_t)sizeof hdr;
        if (hv_pvg_lite_task_read(v->lite, task, off, hdr, hlen)) continue;
        uint32_t info;
        memcpy(&info, hdr + 4, 4);
        if ((info & 0xff) == 5 && hlen >= 24) memcpy(&info, hdr + 20, 4);
        uint32_t stype = info & 0xff;
        if (stype == 1 || stype == 2) can_write_buf = 1;
    }
    for (uint32_t i = 0; can_write_buf && i < nres; i++) /* written by this exec: never upload over what the GPU drew */
        if (res[i * 2 + 1] & 2) {
            Obj *o = object(v, res[i * 2], task);
            if (o && o->kind == 1) o->gpu_wrote = 1;
        }
    for (uint32_t i = 0; i < nres; i++)
        if (res[i * 2 + 1] & 2) {
            Obj *o = object(v, res[i * 2], task);
            if (o && o->kind == 2) o->gpu_wrote = 1;
        }
    /* Buffers this exec writes (flag 2): their bytes before it, so that only what the GPU changed goes back to guest
       memory afterwards (the guest's CPU may write other parts of them meanwhile, without telling). */
    struct { Obj *o; uint8_t *before; } snap[64];
    uint32_t nsnap = 0;
    for (uint32_t i = 0; can_write_buf && i < nres && nsnap < 64; i++) {
        Obj *o = object(v, res[i * 2], task);
        if (!o || o->kind != 1 || !(res[i * 2 + 1] & 2) || !o->map || !o->vpage || o->length > (64u << 20)) continue;
        int dup = 0;
        for (uint32_t k = 0; k < nsnap; k++) dup |= snap[k].o == o;
        if (dup) continue;
        uint8_t *b = malloc(o->length);
        if (!b) continue;
        memcpy(b, o->map, o->length);
        snap[nsnap].o = o, snap[nsnap].before = b, nsnap++;
    }
    v->cur_exec_wrote_buf = 0;
    State s;
    memset(&s, 0, sizeof s);
    char exec_sum[600] = "";
    for (uint32_t b = 0; b < nbuf; b++) {
        uint64_t off, blen;
        memcpy(&off, bufs + b * 16, 8);
        memcpy(&blen, bufs + b * 16 + 8, 8);
        if (blen > (64u << 20) || blen < 8) continue;
        if (blen > v->cmd_scratch_cap) {
            uint8_t *grown = realloc(v->cmd_scratch, blen);
            if (!grown) continue;
            v->cmd_scratch = grown;
            v->cmd_scratch_cap = blen;
        }
        uint8_t *copy = v->cmd_scratch;
        if (hv_pvg_lite_task_read(v->lite, task, off, copy, (uint32_t)blen)) continue;
        const uint8_t *q = copy, *end = q + blen;
        uint32_t seglen, info;
        memcpy(&seglen, q, 4), memcpy(&info, q + 4, 4);
        q += 8;
        if ((info & 0xff) == 5) {
            q += 8;
            if (q + 8 > end) continue;
            memcpy(&seglen, q, 4), memcpy(&info, q + 4, 4);
            q += 8;
        }
        uint32_t type = info & 0xff, cont = (info >> 8) & 0xff, more = (info >> 16) & 0xff;
        if (q + seglen < end) end = q + seglen;
        if (g_win_seen) { /* debugging the stall */
            size_t u = strlen(exec_sum);
            uint32_t ncmd = 0;
            char tags[80] = "";
            for (const uint8_t *r = q; r + 8 <= end; ncmd++) {
                uint32_t tg, sz;
                memcpy(&tg, r, 4), memcpy(&sz, r + 4, 4);
                if (sz < 8) break;
                if (ncmd < 6) { size_t w = strlen(tags); snprintf(tags + w, sizeof tags - w, "%s%u", ncmd ? "," : "", tg); }
                r += sz;
            }
            snprintf(exec_sum + u, sizeof exec_sum - u, " [type %u, %u cmds: %s]", type, ncmd, tags);
        }
        if (!cont) end_pass(v, &s);
        if (type == 2) { /* blit */
            end_pass(v, &s);
            while (q + 8 <= end) {
                uint32_t tag, size;
                memcpy(&tag, q, 4), memcpy(&size, q + 4, 4);
                if (size < 8 || q + size > end) break;
                blit(v, task, tag, q + 8, size - 8);
                q += size;
            }
            continue;
        }
        if (type == 4) { /* info: queries, answered into guest memory */
            while (q + 8 <= end) {
                uint32_t tag, size;
                memcpy(&tag, q, 4), memcpy(&size, q + 4, 4);
                if (size < 8 || q + size > end) break;
                answer_info(v, task, tag, q + 8, size - 8);
                q += size;
            }
            continue;
        }
        if (type == 1) { /* compute */
            end_pass(v, &s);
            static CState c;
            if (!cont) memset(&c, 0, sizeof c);
            while (q + 8 <= end) {
                uint32_t tag, size;
                memcpy(&tag, q, 4), memcpy(&size, q + 4, 4);
                if (size < 8 || q + size > end) break;
                compute(v, &c, task, tag, q + 8, size - 8);
                q += size;
            }
            continue;
        }
        if (type != 0) {
            v->skipped_encoders++;
            static int told_type[256];
            if (told_type[type & 0xff]++ < 3) { /* which encoder this is: its type and first commands */
                char t[200] = "";
                const uint8_t *r = q;
                for (int k = 0; k < 6 && r + 8 <= end; k++) {
                    uint32_t tag, sz;
                    memcpy(&tag, r, 4), memcpy(&sz, r + 4, 4);
                    size_t u = strlen(t);
                    snprintf(t + u, sizeof t - u, " %u(%u)", tag, sz);
                    if (sz < 8) break;
                    r += sz;
                }
                say(v, "encoder type %u skipped:%s", type, t);
            }
            continue;
        }
        while (q + 8 <= end) {
            uint32_t tag, size;
            memcpy(&tag, q, 4), memcpy(&size, q + 4, 4);
            if (size < 8 || q + size > end) break;
            if (tag == 26) begin_pass(v, &s, q + 8, size - 8, task);
            else if (tag != 30 && tag != 34 && tag != 35 && tag != 36) render(v, &s, task, tag, q + 8, size - 8);
            q += size;
        }
        if (!more) end_pass(v, &s);
    }
    end_pass(v, &s);
    if (exec_sum[0]) { /* kept for the stall report */
        uint32_t flags_or = 0;
        for (uint32_t i = 0; i < nres; i++) flags_or |= res[i * 2 + 1];
        snprintf(v->sum_ring[v->exec_summaries++ % 24], sizeof v->sum_ring[0], "exec %llu: task %u, %u resources (flags %x):%s",
                 (unsigned long long)v->exec_serial, task, nres, flags_or, exec_sum);
    }
    /* What the guest asked to see (flag 4) or non-WindowServer producers drew: back to guest memory. Metal draws
       into the guest's memory itself; copying every drawn surface back after every exec cost more than all the drawing. */
    Surf *written[64];
    uint32_t nw = 0;
    for (uint32_t i = 0; i < nres && nw < 64; i++) {
        if (!(res[i * 2 + 1] & 4)) continue;
        Obj *ro = object(v, res[i * 2], task);
        Surf *sf = ro && ro->kind == 2 ? ro->surf : NULL;
        if (!sf || !sf->drawn || sf->plane == SURFACE_X420_RGB || !surface_staging(v, sf)) continue;
        int dup = 0;
        for (uint32_t k = 0; k < nw; k++) dup |= written[k] == sf;
        if (dup) continue;
        VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {sf->w, sf->h, 1}};
        barrier(v);
        vkCmdCopyImageToBuffer(v->cb, sf->image, VK_IMAGE_LAYOUT_GENERAL, sf->staging, 1, &c);
        written[nw++] = sf;
    }
    /* Propagate GPU-drawn surfaces directly to any aliased IOSurface mapping on the GPU (zero CPU readback). */
    int alias_copied = 0;
    for (Surf *sf = v->surfaces; sf; sf = sf->next) {
        if (!sf->drawn || !sf->first_phys || sf->bpp < 4 || !sf->image) continue;
        for (Surf *other = v->surfaces; other; other = other->next) {
            if (other == sf || other->drawn || other->unmapped || other->first_phys != sf->first_phys) continue;
            if (other->plane == sf->plane && other->fourcc == sf->fourcc && other->w == sf->w &&
                other->h == sf->h && other->first == sf->first && other->image && other->format == sf->format &&
                same_surface_backing(v, sf, other)) {
                if (!alias_copied) barrier(v), alias_copied = 1;
                VkImageCopy ic = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                  .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                  .extent = {sf->w, sf->h, 1}};
                vkCmdCopyImage(v->cb, sf->image, VK_IMAGE_LAYOUT_GENERAL, other->image, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
                other->gpu_owned = 1;
                other->uploaded = 1;
                other->gpu_gen++;
            }
        }
    }
    for (Surf *sf = v->surfaces; sf && nw < 64; sf = sf->next) {
        if (!sf->drawn || !sf->writeback_needed || sf->plane == SURFACE_X420_RGB || !sf->image ||
            !surface_staging(v, sf)) continue;
        int dup = 0;
        for (uint32_t k = 0; k < nw; k++) dup |= written[k] == sf;
        if (dup) continue;
        VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {sf->w, sf->h, 1}};
        barrier(v);
        vkCmdCopyImageToBuffer(v->cb, sf->image, VK_IMAGE_LAYOUT_GENERAL, sf->staging, 1, &c);
        written[nw++] = sf;
    }
    barrier(v);
    vkEndCommandBuffer(v->cb);
    v->recording = 0;
    static int writeback = -1;
    if (writeback < 0) {
        char wf[600];
        snprintf(wf, sizeof wf, "%s/no-writeback", v->spirv_dir);
        writeback = access(wf, F_OK) != 0;
        say(v, "GPU writes go back to guest memory after each exec: %s", writeback ? "yes" : "no");
    }
    int has_priv_sync = 0;
    if (writeback) {
        for (uint32_t i = 0; i < nres && !has_priv_sync; i++) {
            Obj *o = object(v, res[i * 2], task);
            if (o && o->kind == 2 && o->tex_layout && !o->surf && (res[i * 2 + 1] & 4)) has_priv_sync = 1;
        }
    }
    if (!v->cur_exec_wrote_buf && nsnap > 0) {
        for (uint32_t k = 0; k < nsnap; k++) free(snap[k].before);
        nsnap = 0;
    }
    int need_sync = nw > 0 || nsnap > 0 || v->dump_obj != NULL || has_priv_sync;
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->cb};
    if (!need_sync && v->comp_started) {
        vkResetFences(v->dev, 1, &v->fence);
        VkResult r = vkQueueSubmit(v->queue, 1, &si, v->fence);
        if (r != VK_SUCCESS) {
            static int told;
            if (told++ < 10) say(v, "submit: %d", r);
            return -1;
        }
        uint64_t seq = ++v->submit_seq;
        pthread_mutex_lock(&v->comp_lock);
        ExecSlot *slot = &v->slots[slot_idx];
        slot->in_flight = 1;
        slot->channel = ch;
        slot->completion_stamp = cmd[2];
        slot->sequence = seq;
        v->comp_q[v->comp_tail] = (CompleteItem){slot_idx, lite};
        v->comp_tail = (v->comp_tail + 1) % 32;
        v->comp_count++;
        pthread_cond_signal(&v->comp_cv);
        pthread_mutex_unlock(&v->comp_lock);
        v->cur_slot = (slot_idx + 1) % EXEC_SLOTS;
        return 1;
    }
    drain_in_flight(v);
    uint64_t seq = ++v->submit_seq;
    vkResetFences(v->dev, 1, &v->fence);
    VkResult r = vkQueueSubmit(v->queue, 1, &si, v->fence);
    if (r == VK_SUCCESS) r = vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, 5000000000ull);
    atomic_store_explicit(&v->completed_seq, seq, memory_order_release);
    if (r != VK_SUCCESS) {
        static int told;
        if (told++ < 10) say(v, "submit/wait: %d", r);
        for (uint32_t k = 0; k < nsnap; k++) free(snap[k].before);
        return -1;
    }
    for (uint32_t k = 0; k < nw; k++) {
        surface_copy(v, written[k], 1);
        written[k]->hash = surface_hash(v, written[k]);
        invalidate_surface_aliases(v, written[k]);
        if (written[k]->writeback_needed) v->written_back++;
    }
    /* What the GPU wrote, back in guest memory at once, as on Apple's hosts, where a buffer is the guest's memory
       itself and the guest reads what the GPU wrote without asking (counters, flags, results): buffers this exec
       wrote (flag 2), and private textures it asked back (flag 4). SPIRV_DIR/no-writeback turns it off. */
    for (uint32_t k = 0; k < nsnap; k++) {
        if (writeback) { /* the words the GPU changed, into guest memory */
            Obj *o = snap[k].o;
            if (memcmp(o->map, snap[k].before, o->length) != 0) {
                const uint32_t *now = o->map, *was = (const uint32_t *)snap[k].before;
                uint64_t words = o->length / 4;
                uint32_t pages[1024];
                uint64_t np = (o->length + 0x3fff) >> 14;
                if (np <= 1024) {
                    hv_pvg_lite_task_pages(v->lite, task, o->vpage, np, pages);
                    uint64_t changed = 0;
                    for (uint64_t w = 0; w < words; w++) {
                        if (now[w] == was[w]) continue;
                        uint64_t at = w * 4;
                        uint8_t *g = pages[at >> 14] ? hv_pvg_lite_page(v->lite, pages[at >> 14]) : NULL;
                        if (g) memcpy(g + (at & 0x3fff), &now[w], 4), changed++;
                    }
                    if (changed) v->written_back++;
                }
            }
        }
        free(snap[k].before);
    }
    if (writeback) {
        uint32_t back[2 + 256], nb = 0;
        for (uint32_t i = 0; i < nres && nb < 256; i++) {
            Obj *o = object(v, res[i * 2], task);
            if (!o) continue;
            uint32_t f = res[i * 2 + 1];
            if (o->kind == 2 && o->tex_layout && !o->surf && (f & 4)) back[2 + nb++] = res[i * 2];
        }
        if (nb) {
            back[0] = task, back[1] = nb;
            int keep = g_win_seen;
            g_win_seen = 0; /* not the debugging log for these */
            synchronize(v, back, 8 + nb * 4);
            g_win_seen = keep;
            v->written_back += nb;
        }
    }
    if (v->dump_obj && v->shot_dir[0]) { /* debugging: the texture's image as the GPU has it, BGRA as RGB + alpha */
        Obj *o = v->dump_obj;
        v->dump_obj = NULL;
        VkBuffer b;
        VkDeviceMemory mm;
        void *map;
        int half = o->format == VK_FORMAT_R16G16B16A16_SFLOAT; /* RGhA: eight bytes a pixel, shown as bytes */
        VkDeviceSize sz = (VkDeviceSize)o->w * o->h * (half ? 8 : 4);
        if (o->image && !make_buffer(v, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &b, &mm, &map)) {
            int was;
            oneshot_begin(v, &was);
            barrier(v);
            VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {o->w, o->h, 1}};
            vkCmdCopyImageToBuffer(v->cb, o->image, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c);
            barrier(v);
            oneshot_end(v, was);
            char path[700];
            snprintf(path, sizeof path, "%s/tex-%ux%u-%d.pam", v->shot_dir, o->w, o->h, v->dumped++);
            FILE *f = fopen(path, "wb");
            if (f) {
                fprintf(f, "P7\nWIDTH %u\nHEIGHT %u\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", o->w, o->h);
                const uint8_t *q = map;
                for (uint64_t i = 0; i < (uint64_t)o->w * o->h; i++) {
                    uint8_t px[4] = {q[i * 4 + 2], q[i * 4 + 1], q[i * 4], q[i * 4 + 3]};
                    if (half) {
                        const uint16_t *hq = (const uint16_t *)q + i * 4;
                        px[0] = half_byte(hq[0]), px[1] = half_byte(hq[1]), px[2] = half_byte(hq[2]), px[3] = half_byte(hq[3]);
                    }
                    fwrite(px, 1, 4, f);
                }
                fclose(f);
                /* and the buffer's bytes under it, as the texture would read them */
                snprintf(path, sizeof path, "%s/buf-%ux%u-%d.pam", v->shot_dir, o->w, o->h, v->dumped - 1);
                FILE *g = fopen(path, "wb");
                if (g && o->over && o->over->map) {
                    fprintf(g, "P7\nWIDTH %u\nHEIGHT %u\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", o->w, o->h);
                    for (uint32_t y = 0; y < o->h; y++)
                        for (uint32_t x = 0; x < o->w; x++) {
                            const uint8_t *r = (const uint8_t *)o->over->map + o->over_offset + y * o->over_row + x * 4;
                            uint8_t px[4] = {r[2], r[1], r[0], r[3]};
                            fwrite(px, 1, 4, g);
                        }
                }
                if (g) fclose(g);
                say(v, "dumped texture %ux%u (row %llu, offset %llu, format %d) to %s", o->w, o->h, (unsigned long long)o->over_row,
                    (unsigned long long)o->over_offset, o->format, path);
            }
            vkDestroyBuffer(v->dev, b, NULL);
            vkFreeMemory(v->dev, mm, NULL);
        }
    }
    dig(v);
    return 0;
}

static int pick_vulkan_gpu(VkInstance inst, VkPhysicalDevice *out_phys, uint32_t *out_qfam, VkPhysicalDeviceProperties *out_props) {
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(inst, &count, NULL) < 0 || !count) return -1;
    VkPhysicalDevice devs[16];
    if (count > 16) count = 16;
    if (vkEnumeratePhysicalDevices(inst, &count, devs) < 0 || !count) return -1;
    int best_score = -1;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        uint32_t maj = VK_API_VERSION_MAJOR(p.apiVersion), min = VK_API_VERSION_MINOR(p.apiVersion);
        if (maj < 1 || (maj == 1 && min < 3)) continue;
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, NULL);
        VkQueueFamilyProperties qp[16];
        if (qn > 16) qn = 16;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, qp);
        uint32_t qf = UINT32_MAX;
        for (uint32_t q = 0; q < qn; q++) {
            if ((qp[q].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                qf = q;
                break;
            }
            if (qf == UINT32_MAX && (qp[q].queueFlags & VK_QUEUE_GRAPHICS_BIT)) qf = q;
        }
        if (qf == UINT32_MAX) continue;
        int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 40
                  : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 30
                  : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 20
                  : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_OTHER ? 10 : 1;
        if (score > best_score) {
            best_score = score;
            *out_phys = devs[i];
            *out_qfam = qf;
            if (out_props) *out_props = p;
        }
    }
    return best_score >= 0 ? 0 : -1;
}

/* ---- Bringing Vulkan up ---- */
/* Shaders translated by an older air2spv stay in SPIRV_DIR (lib-*.spv, lib-*.refl) and are used again at the next
   boot: when the translator changes what it makes, they and the pipelines built from them are thrown away. */
#define TRANSLATOR_VERSION "12 metal-pow zero-over-zero split-fma logical-not"
static void forget_old_translations(HvVulkan *v) {
    char path[700], have[64] = {0};
    snprintf(path, sizeof path, "%s/translator", v->spirv_dir);
    FILE *f = fopen(path, "r");
    if (f) {
        if (!fgets(have, sizeof have, f)) have[0] = 0;
        fclose(f);
    }
    have[strcspn(have, "\n")] = 0;
    if (!strcmp(have, TRANSLATOR_VERSION)) return;
    DIR *d = opendir(v->spirv_dir);
    int gone = 0;
    for (struct dirent *e; d && (e = readdir(d));) {
        size_t n = strlen(e->d_name);
        if (strncmp(e->d_name, "lib-", 4) || n < 9 || (strcmp(e->d_name + n - 4, ".spv") && strcmp(e->d_name + n - 5, ".refl"))) continue;
        snprintf(path, sizeof path, "%s/%s", v->spirv_dir, e->d_name);
        gone += !unlink(path);
    }
    if (d) closedir(d);
    snprintf(path, sizeof path, "%s/pipeline-cache.bin", v->spirv_dir);
    unlink(path);
    snprintf(path, sizeof path, "%s/translator", v->spirv_dir);
    f = fopen(path, "w");
    if (f) fprintf(f, "%s\n", TRANSLATOR_VERSION), fclose(f);
    say(v, "shader translator changed (%s): %d old translations dropped", have[0] ? have : "none recorded", gone);
}

static int vulkan_init(HvVulkan *v) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "Trilith", .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    if (vkCreateInstance(&ii, NULL, &v->instance) != VK_SUCCESS) return say(v, "no Vulkan instance"), -1;
    VkPhysicalDeviceProperties props;
    if (pick_vulkan_gpu(v->instance, &v->phys, &v->queue_family, &props) != 0) return say(v, "no Vulkan 1.3 GPU"), -1;
    vkGetPhysicalDeviceMemoryProperties(v->phys, &v->memprops);
    v->ssbo_align = props.limits.minStorageBufferOffsetAlignment ? props.limits.minStorageBufferOffsetAlignment : 16;
    say(v, "%s, Vulkan %u.%u", props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion));
    float prio = 1;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = v->queue_family, .queueCount = 1, .pQueuePriorities = &prio};
    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12};
    VkPhysicalDeviceFeatures2 have = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
    vkGetPhysicalDeviceFeatures2(v->phys, &have);
    if (!f13.dynamicRendering) return say(v, "GPU lacks dynamicRendering"), -1;
    /* Enable only the supported features used by air2spv + pvg_vulkan (leaving robustBufferAccess,
       robustImageAccess, protectedMemory, and unrequested extension-gated bits off for Adreno 7xx/8xx). */
    say(v, "shaderFloat16 %u, storageBuffer16BitAccess %u, int16 %u, int8 %u", f12.shaderFloat16, f11.storageBuffer16BitAccess,
        have.features.shaderInt16, f12.shaderInt8);
    {
        VkFormatProperties fp_f16 = {0}, fp_bgra = {0};
        vkGetPhysicalDeviceFormatProperties(v->phys, VK_FORMAT_R16G16B16A16_SFLOAT, &fp_f16);
        vkGetPhysicalDeviceFormatProperties(v->phys, VK_FORMAT_B8G8R8A8_UNORM, &fp_bgra);
        v->scanout_blit_ok = !!(fp_f16.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                             !!(fp_bgra.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
    }
    VkPhysicalDeviceVulkan13Features wf13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .dynamicRendering = VK_TRUE,
        .shaderDemoteToHelperInvocation = f13.shaderDemoteToHelperInvocation,
        .maintenance4 = f13.maintenance4,
    };
    VkPhysicalDeviceVulkan12Features wf12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &wf13,
        .storageBuffer8BitAccess = f12.storageBuffer8BitAccess,
        .uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess,
        .storagePushConstant8 = f12.storagePushConstant8,
        .shaderFloat16 = f12.shaderFloat16,
        .shaderInt8 = f12.shaderInt8,
        .scalarBlockLayout = f12.scalarBlockLayout,
    };
    VkPhysicalDeviceVulkan11Features wf11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &wf12,
        .storageBuffer16BitAccess = f11.storageBuffer16BitAccess,
        .uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess,
        .storagePushConstant16 = f11.storagePushConstant16,
        .storageInputOutput16 = f11.storageInputOutput16,
        .variablePointersStorageBuffer = f11.variablePointersStorageBuffer,
        .variablePointers = f11.variablePointers,
    };
    VkPhysicalDeviceFeatures2 want = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &wf11,
        .features = {
            .imageCubeArray = have.features.imageCubeArray,
            .independentBlend = have.features.independentBlend,
            .dualSrcBlend = have.features.dualSrcBlend,
            .samplerAnisotropy = have.features.samplerAnisotropy,
            .vertexPipelineStoresAndAtomics = have.features.vertexPipelineStoresAndAtomics,
            .fragmentStoresAndAtomics = have.features.fragmentStoresAndAtomics,
            .shaderStorageImageReadWithoutFormat = have.features.shaderStorageImageReadWithoutFormat,
            .shaderStorageImageWriteWithoutFormat = have.features.shaderStorageImageWriteWithoutFormat,
            .shaderInt64 = have.features.shaderInt64,
            .shaderInt16 = have.features.shaderInt16,
        },
    };
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &want, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi};
    VkResult r = vkCreateDevice(v->phys, &di, NULL, &v->dev);
    if (r != VK_SUCCESS) return say(v, "vkCreateDevice %d", r), -1;
    vkGetDeviceQueue(v->dev, v->queue_family, 0, &v->queue);
    cmd_begin_rendering = (PFN_vkCmdBeginRendering)vkGetDeviceProcAddr(v->dev, "vkCmdBeginRendering");
    cmd_end_rendering = (PFN_vkCmdEndRendering)vkGetDeviceProcAddr(v->dev, "vkCmdEndRendering");
    cmd_set_topology = (PFN_vkCmdSetPrimitiveTopology)vkGetDeviceProcAddr(v->dev, "vkCmdSetPrimitiveTopology");
    cmd_set_cull = (PFN_vkCmdSetCullMode)vkGetDeviceProcAddr(v->dev, "vkCmdSetCullMode");
    cmd_set_front = (PFN_vkCmdSetFrontFace)vkGetDeviceProcAddr(v->dev, "vkCmdSetFrontFace");
    cmd_depth_test = (PFN_vkCmdSetDepthTestEnable)vkGetDeviceProcAddr(v->dev, "vkCmdSetDepthTestEnable");
    cmd_depth_write = (PFN_vkCmdSetDepthWriteEnable)vkGetDeviceProcAddr(v->dev, "vkCmdSetDepthWriteEnable");
    cmd_depth_compare = (PFN_vkCmdSetDepthCompareOp)vkGetDeviceProcAddr(v->dev, "vkCmdSetDepthCompareOp");
    cmd_stencil_test = (PFN_vkCmdSetStencilTestEnable)vkGetDeviceProcAddr(v->dev, "vkCmdSetStencilTestEnable");
    cmd_stencil_op = (PFN_vkCmdSetStencilOp)vkGetDeviceProcAddr(v->dev, "vkCmdSetStencilOp");
    if (!cmd_depth_test || !cmd_depth_write || !cmd_depth_compare || !cmd_stencil_test || !cmd_stencil_op) return say(v, "no dynamic depth/stencil state"), -1;
    { /* stencil-only and 24-bit depth where the GPU can attach them */
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(v->phys, VK_FORMAT_S8_UINT, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) s8_format = VK_FORMAT_S8_UINT;
        vkGetPhysicalDeviceFormatProperties(v->phys, VK_FORMAT_D24_UNORM_S8_UINT, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) d24s8_format = VK_FORMAT_D24_UNORM_S8_UINT;
    }
    if (!cmd_begin_rendering || !cmd_end_rendering || !cmd_set_topology || !cmd_set_cull || !cmd_set_front)
        return say(v, "no dynamic rendering/raster state"), -1;
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                  .queueFamilyIndex = v->queue_family};
    vkCreateCommandPool(v->dev, &pi, NULL, &v->pool);
    VkCommandBuffer cbs[EXEC_SLOTS];
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = v->pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = EXEC_SLOTS};
    vkAllocateCommandBuffers(v->dev, &ai, cbs);
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32768}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16384},
                                    {VK_DESCRIPTOR_TYPE_SAMPLER, 16384}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2048}};
    VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 4096, .poolSizeCount = 4, .pPoolSizes = sizes};
    v->arena_size = 2 << 20;
    for (uint32_t i = 0; i < EXEC_SLOTS; i++) {
        v->slots[i].cb = cbs[i];
        vkCreateFence(v->dev, &fi, NULL, &v->slots[i].fence);
        vkCreateDescriptorPool(v->dev, &dpi, NULL, &v->slots[i].dpool);
        make_buffer(v, v->arena_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &v->slots[i].arena, &v->slots[i].arena_memory,
                    (void **)&v->slots[i].arena_map);
    }
    if (v->slots[0].arena) {
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(v->dev, v->slots[0].arena, &mr);
        v->host_cached = memtype(v, mr.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                     VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX;
        say(v, "buffer memory: %s", v->host_cached ? "HOST_CACHED | HOST_COHERENT" : "HOST_COHERENT");
    }
    v->presenting_index = -1;
    pthread_mutex_init(&v->comp_lock, NULL);
    pthread_cond_init(&v->comp_cv, NULL);
    v->comp_started = pthread_create(&v->comp_thread, NULL, comp_worker, v) == 0;
    bind_slot(v, 0);
    forget_old_translations(v);
    { /* testing the translator on the device: SPIRV_DIR/plain-pow, SPIRV_DIR/plain-div turn its Adreno workarounds off */
        char tf[600];
        snprintf(tf, sizeof tf, "%s/plain-pow", v->spirv_dir);
        if (!access(tf, F_OK)) setenv("AIR2SPV_PLAIN_POW", "1", 1), say(v, "translating pow plainly");
        snprintf(tf, sizeof tf, "%s/opt-1", v->spirv_dir);
        if (!access(tf, F_OK)) setenv("AIR2SPV_OPT", "1", 1), say(v, "translating at -O1");
        snprintf(tf, sizeof tf, "%s/plain-div", v->spirv_dir);
        if (!access(tf, F_OK)) setenv("AIR2SPV_PLAIN_DIV", "1", 1), say(v, "translating divisions plainly");
    }
    char cpath[600];
    snprintf(cpath, sizeof cpath, "%s/pipeline-cache.bin", v->spirv_dir);
    size_t clen = 0;
    void *cdata = read_file(cpath, &clen);
    VkPipelineCacheCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, .initialDataSize = cdata ? clen : 0, .pInitialData = cdata};
    if (vkCreatePipelineCache(v->dev, &pci, NULL, &v->cache) != VK_SUCCESS) {
        pci.initialDataSize = 0, pci.pInitialData = NULL; /* from another driver version: start again */
        vkCreatePipelineCache(v->dev, &pci, NULL, &v->cache);
    }
    if (cdata) say(v, "pipeline cache: %zu KB from the last boot", clen >> 10);
    free(cdata);
    make_buffer(v, 1 << 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &v->dummy_buffer.buffer, &v->dummy_buffer.memory, &v->dummy_buffer.map);
    memset(v->dummy_buffer.map, 0, 1 << 16);
    VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
                               .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                               .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 16};
    vkCreateSampler(v->dev, &sci, NULL, &v->default_sampler);
    /* a 1x1 transparent black texture for what is not bound */
    make_image(v, VK_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, &v->dummy_images[DIM_2D], &v->dummy_image_memory[DIM_2D]);
    v->dummy_image.image = v->dummy_images[DIM_2D];
    to_general(v, v->dummy_image.image, VK_FORMAT_R8G8B8A8_UNORM); /* a one-shot submit: cleared to transparent black */
    v->dummy_image.view = make_view(v, v->dummy_image.image, VK_FORMAT_R8G8B8A8_UNORM, 0);
    v->dummy_view[DIM_2D] = v->dummy_image.view;
    v->dummy_storage_view = make_view_for(v, v->dummy_image.image, VK_FORMAT_R8G8B8A8_UNORM, 0, 1); /* RGBA8 storage is required */
    for (int d = DIM_1D; d < DIM_COUNT; d++) { /* and one of every other kind */
        int cube = d == DIM_CUBE || d == DIM_CUBE_ARRAY;
        VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                .imageType = d == DIM_1D || d == DIM_1D_ARRAY ? VK_IMAGE_TYPE_1D : d == DIM_3D ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
                                .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {1, 1, 1}, .mipLevels = 1, .arrayLayers = cube ? 6 : 1,
                                .flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0, .samples = VK_SAMPLE_COUNT_1_BIT,
                                .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        static const VkImageViewType vt[DIM_COUNT] = {VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D_ARRAY,
                                                      VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE,
                                                      VK_IMAGE_VIEW_TYPE_CUBE_ARRAY};
        VkImage img;
        VkDeviceMemory m;
        VkMemoryRequirements mr;
        if (vkCreateImage(v->dev, &ii, NULL, &img) != VK_SUCCESS) continue;
        vkGetImageMemoryRequirements(v->dev, img, &mr);
        VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
                                    .memoryTypeIndex = memtype(v, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (vkAllocateMemory(v->dev, &mai, NULL, &m) != VK_SUCCESS) {
            vkDestroyImage(v->dev, img, NULL);
            continue;
        }
        if (vkBindImageMemory(v->dev, img, m, 0) != VK_SUCCESS) {
            vkDestroyImage(v->dev, img, NULL);
            vkFreeMemory(v->dev, m, NULL);
            continue;
        }
        v->dummy_images[d] = img;
        v->dummy_image_memory[d] = m;
        to_general(v, img, VK_FORMAT_R8G8B8A8_UNORM);
        VkImageViewCreateInfo vci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img, .viewType = vt[d],
                                     .format = VK_FORMAT_R8G8B8A8_UNORM,
                                     .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, cube ? 6 : 1}};
        vkCreateImageView(v->dev, &vci, NULL, &v->dummy_view[d]);
    }
    char flag[600];
    snprintf(flag, sizeof flag, "%s/no-dest", v->spirv_dir); /* or this file, for the app */
    v->no_dest = getenv("TRILITH_VK_NO_DEST") != NULL || !access(flag, F_OK);
    if (v->no_dest) say(v, "not copying render targets for shaders that read them");
    snprintf(flag, sizeof flag, "%s/scanout-log", v->spirv_dir);
    v->scanout_log = !access(flag, F_OK);
    snprintf(flag, sizeof flag, "%s/dispatchlog", v->spirv_dir);
    v->nan_left = !access(flag, F_OK) ? 200 : 0;
    if (v->nan_left) say(v, "checking the first %d dispatches for NaN output", v->nan_left);
    v->nan_pass_left = v->nan_left ? 4000 : 0;
    snprintf(flag, sizeof flag, "%s/shots", v->spirv_dir); /* or this file, for the app: shots in SPIRV_DIR/../shots */
    if (!v->shot_dir[0] && !access(flag, F_OK)) {
        snprintf(v->shot_dir, sizeof v->shot_dir, "%s/../shots", v->spirv_dir);
        mkdir(v->shot_dir, 0755);
        say(v, "writing the shown surface to %s every 5 s", v->shot_dir);
    }
    snprintf(flag, sizeof flag, "%s/isolate", v->spirv_dir);
    FILE *isf = fopen(flag, "r");
    if (isf) {
        if (fgets(v->isolate, sizeof v->isolate, isf)) v->isolate[strcspn(v->isolate, "\r\n")] = 0;
        fclose(isf);
        say(v, "submitting draws labelled *%s* one at a time", v->isolate);
    }
    snprintf(flag, sizeof flag, "%s/dummy-tex", v->spirv_dir);
    FILE *df = fopen(flag, "r");
    if (df) {
        if (fgets(v->dummy_tex_for, sizeof v->dummy_tex_for, df)) v->dummy_tex_for[strcspn(v->dummy_tex_for, "\r\n")] = 0;
        fclose(df);
        say(v, "no textures for pipelines labelled *%s*", v->dummy_tex_for);
    }
    return 0;
}

static VkResult readback_to(HvVulkan *v, Surf *sf, VkBuffer buffer) {
    int was;
    oneshot_begin(v, &was);
    barrier(v);
    VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {sf->w, sf->h, 1}};
    vkCmdCopyImageToBuffer(v->cb, sf->image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &c);
    barrier(v);
    return oneshot_end(v, was);
}

static int readback(HvVulkan *v, Surf *sf) {
    return surface_staging(v, sf) && readback_to(v, sf, sf->staging) == VK_SUCCESS;
}

static void free_scanout_buffer(HvVulkan *v, ScanoutBuffer *buffer) {
    if (!buffer->buffer) return;
    vkUnmapMemory(v->dev, buffer->memory);
    vkDestroyBuffer(v->dev, buffer->buffer, NULL);
    vkFreeMemory(v->dev, buffer->memory, NULL);
}

/* Snapshot at the swap. WindowServer can reuse the surface as soon as we acknowledge it. */
static uint8_t display_half[UINT16_MAX + 1u];
static pthread_once_t display_half_once = PTHREAD_ONCE_INIT;
static void init_display_half(void);

static void capture_scanout(HvVulkan *v, Surf *sf) {
    if (!sf || sf->w < 640 || (sf->bpp != 4 && sf->bpp != 8)) return;
    if (!sf->gpu_owned && !sf->uploaded && !surface_upload(v, sf)) return;
    if (v->scanout_w == sf->w && v->scanout_h == sf->h &&
        sf->mapping == v->scanout_last_mapping && sf->gpu_gen == v->scanout_last_gen)
        return;
    int use_blit = sf->format != VK_FORMAT_B8G8R8A8_UNORM && v->scanout_blit_ok;
    if (use_blit && sf->format != VK_FORMAT_R16G16B16A16_SFLOAT) {
        VkFormatProperties fp = {0};
        vkGetPhysicalDeviceFormatProperties(v->phys, sf->format, &fp);
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT)) use_blit = 0;
    }
    if (use_blit && (!v->scanout_blit_img || v->scanout_blit_w != sf->w || v->scanout_blit_h != sf->h)) {
        if (v->scanout_blit_img) {
            vkDestroyImage(v->dev, v->scanout_blit_img, NULL);
            vkFreeMemory(v->dev, v->scanout_blit_mem, NULL);
            v->scanout_blit_img = VK_NULL_HANDLE;
            v->scanout_blit_mem = VK_NULL_HANDLE;
        }
        if (make_image(v, VK_FORMAT_B8G8R8A8_UNORM, sf->w, sf->h, 1, &v->scanout_blit_img, &v->scanout_blit_mem) == 0) {
            to_general(v, v->scanout_blit_img, VK_FORMAT_B8G8R8A8_UNORM);
            v->scanout_blit_w = sf->w, v->scanout_blit_h = sf->h;
        } else {
            use_blit = 0;
        }
    }
    uint32_t out_bpp = use_blit ? 4 : sf->bpp;
    unsigned index = 0, prev_index = 0;
    pthread_mutex_lock(&v->scanout_lock);
    prev_index = v->scanout_index;
    for (unsigned cand = 0; cand < 3; cand++) {
        if (cand != v->scanout_index && (int)cand != v->presenting_index) {
            index = cand;
            break;
        }
    }
    pthread_mutex_unlock(&v->scanout_lock);
    ScanoutBuffer *target = &v->scanout[index];
    VkDeviceSize bytes = (VkDeviceSize)sf->w * sf->h * out_bpp;
    if (bytes > target->capacity) {
        ScanoutBuffer next = {.capacity = bytes};
        if (make_buffer(v, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &next.buffer, &next.memory, &next.map)) return;
        free_scanout_buffer(v, target);
        *target = next;
    }
    if (use_blit) {
        int was;
        oneshot_begin(v, &was);
        VkMemoryBarrier mb1 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                               .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                               .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(v->cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb1, 0, NULL, 0, NULL);
        VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .srcOffsets = {{0, 0, 0}, {(int32_t)sf->w, (int32_t)sf->h, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .dstOffsets = {{0, 0, 0}, {(int32_t)sf->w, (int32_t)sf->h, 1}}};
        vkCmdBlitImage(v->cb, sf->image, VK_IMAGE_LAYOUT_GENERAL, v->scanout_blit_img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
        VkMemoryBarrier mb2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                               .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                               .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(v->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb2, 0, NULL, 0, NULL);
        VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {sf->w, sf->h, 1}};
        vkCmdCopyImageToBuffer(v->cb, v->scanout_blit_img, VK_IMAGE_LAYOUT_GENERAL, target->buffer, 1, &c);
        barrier(v);
        if (oneshot_end(v, was) != VK_SUCCESS) return;
    } else if (readback_to(v, sf, target->buffer) != VK_SUCCESS) return;
    const uint8_t *pixels = target->map;
    uint32_t lit[4] = {0}, detail = 0, hash = 2166136261u;
    uint32_t total_lit = 0, total_lit_noisy = 0;
    uint32_t total_lit4 = 0, total_lit_noisy4 = 0;
    if (out_bpp == 8) pthread_once(&display_half_once, init_display_half);
    for (uint32_t y = 0; y < sf->h; y += 8) {
        uint32_t band = y * 4 / sf->h;
        uint32_t prior = 0;
        for (uint32_t x = 0; x < sf->w; x += 8) {
            const uint8_t *p = pixels + ((size_t)y * sf->w + x) * out_bpp;
            uint32_t rgb = out_bpp == 4 ? (p[0] >> 3 | (p[1] >> 3) << 5 | (p[2] >> 3) << 10)
                                        : (p[1] >> 2 | (p[3] >> 2) << 6 | (p[5] >> 2) << 12);
            detail += x && rgb != prior;
            prior = rgb;
            hash = (hash ^ rgb) * 16777619u;
            lit[band] += rgb != 0;
            if (x + 1 < sf->w) {
                int jumps = 0;
                for (uint32_t c = 0; c < 3; c++) {
                    int a, b;
                    if (out_bpp == 4) {
                        a = p[c], b = p[c + 4];
                    } else {
                        const uint16_t *px = (const uint16_t *)p;
                        a = display_half[px[c]], b = display_half[px[c + 4]];
                    }
                    jumps += abs(a - b) > 48;
                }
                int pair_lit = out_bpp == 4 ? (p[0] | p[1] | p[2] | p[4] | p[5] | p[6]) != 0
                                            : rgb != 0 || (p[9] | p[11] | p[13]) != 0;
                if (pair_lit) {
                    total_lit++;
                    if (jumps >= 2) total_lit_noisy++;
                }
            }
            if (x + 4 < sf->w) {
                int jumps4 = 0;
                for (uint32_t c = 0; c < 3; c++) {
                    int a, b;
                    if (out_bpp == 4) {
                        a = p[c], b = p[c + 16];
                    } else {
                        const uint16_t *px = (const uint16_t *)p;
                        a = display_half[px[c]], b = display_half[px[c + 16]];
                    }
                    jumps4 += abs(a - b) > 48;
                }
                int pair_lit4 = out_bpp == 4 ? (p[0] | p[1] | p[2] | p[16] | p[17] | p[18]) != 0
                                             : rgb != 0 || (p[33] | p[35] | p[37]) != 0;
                if (pair_lit4) {
                    total_lit4++;
                    if (jumps4 >= 2) total_lit_noisy4++;
                }
            }
        }
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t now = (uint64_t)ts.tv_sec * 1000 + (uint64_t)ts.tv_nsec / 1000000;
    const uint8_t *page = hv_pvg_lite_display_page(v->lite);
    int interactive = v->cursor && page && (v->cursor_shown || page[0xe04]);
    int stale_boot = 0;
    if (interactive) v->scanout_interactive = 1;
    if (v->scanout_interactive) {
        stale_boot = interactive && sf->boot_signature_valid && sf->boot_signature == hash;
        if (!stale_boot) sf->boot_signature_valid = 0;
    } else {
        sf->boot_signature = hash;
        sf->boot_signature_valid = 1;
    }
    int lost_band = 0;
    /* Small boot artwork occupies fewer samples on smaller display modes. */
    uint32_t min_coverage = ((sf->w + 7) / 8) * ((sf->h + 7) / 8) / 500;
    if (min_coverage < 16) min_coverage = 16;
    for (unsigned band = 0; band < 4; band++)
        lost_band |= v->scanout_coverage[band] >= min_coverage && lit[band] * 3 < v->scanout_coverage[band];
    /* Hold briefly when a scanout loses most detail or drops a populated region. */
    /* A dense field of high-contrast, one-pixel colour jumps is an invalid
       scanout. Keep presenting the previous good frame during these bursts. */
    int block_noise = total_lit >= 64 && total_lit4 >= 64 &&
                      total_lit_noisy * 20 > total_lit * 7 &&
                      total_lit_noisy4 * 5 > total_lit4 * 3;
    /* Ordinary high-contrast text and controls can span multiple bands. Only
       reject a frame when the lit pixels themselves show pervasive noise. */
    int corrupted = (total_lit >= 64 && total_lit_noisy * 20 > total_lit * 11) ||
                    block_noise;
    if (corrupted) {
        static int told_noise;
        if (told_noise++ < 10)
            say(v, "scanout noise held: surface %llu %ux%u lit1 %u/%u lit4 %u/%u last_pipe=%s",
                (unsigned long long)sf->mapping, sf->w, sf->h,
                total_lit_noisy, total_lit, total_lit_noisy4, total_lit4,
                v->last_scanout_pipe[0] ? v->last_scanout_pipe : "?");
    }
    int hold = !v->forcing_scanout && (corrupted || stale_boot || (!v->scanout_w && !interactive && !detail) ||
                            (sf->w == v->scanout_w && sf->h == v->scanout_h && out_bpp == v->scanout_bpp &&
                             (lost_band || (v->scanout_detail >= min_coverage && detail * 3 < v->scanout_detail)) &&
                             now - v->scanout_ms < (interactive ? 120ull : 750ull)));
    if (v->scanout_log)
        say(v, "scanout %llu surface %llu exec %llu hash %08x lit %u/%u/%u/%u detail %u%s",
            (unsigned long long)v->swaps, (unsigned long long)sf->mapping, (unsigned long long)v->exec_serial,
            hash, lit[0], lit[1], lit[2], lit[3], detail, corrupted ? " noise" : stale_boot ? " stale boot" : hold ? " held" : "");
    if (hold) {
        v->held_mapping = sf->mapping, v->held_ms = now;
        return;
    }
    v->held_mapping = 0;
    v->scanout_last_mapping = sf->mapping;
    v->scanout_last_gen = sf->gpu_gen;
    /* A caret or progress indicator can change between any pair of sampled
       rows. Use the cheap signature to reject differences, then confirm equality. */
    int unchanged = sf->w == v->scanout_w && sf->h == v->scanout_h && out_bpp == v->scanout_bpp &&
                    detail == v->scanout_detail && hash == v->scanout_last_hash && v->scanout[prev_index].map &&
                    memcmp(pixels, v->scanout[prev_index].map, bytes) == 0;
    v->scanout_ms = now;
    if (unchanged) return;
    v->scanout_last_hash = hash;
    pthread_mutex_lock(&v->scanout_lock);
    v->scanout_index = index;
    v->scanout_w = sf->w;
    v->scanout_h = sf->h;
    v->scanout_bpp = out_bpp;
    v->scanout_detail = detail;
    memcpy(v->scanout_coverage, lit, sizeof lit);
    v->scanout_pending = 1;
    v->direct_pending = 1;
    pthread_mutex_unlock(&v->scanout_lock);
}

static uint8_t half_byte(uint16_t h) { /* a half in 0..1 to a byte: enough for showing */
    uint32_t e = (h >> 10) & 31, m = h & 0x3ff;
    if (h & 0x8000) return 0;
    if (e >= 15) return 255;
    float f = e ? (1.0f + m / 1024.0f) / (float)(1u << (15 - e)) : m / 16777216.0f;
    return (uint8_t)(f * 255.0f + 0.5f);
}

static void init_display_half(void) {
    for (uint32_t i = 0; i <= UINT16_MAX; i++) display_half[i] = half_byte((uint16_t)i);
}

static void set_cursor(HvVulkan *v, const uint32_t *args, uint32_t len) {
    if (len < 0x2c) return;
    uint64_t addr, stride;
    uint16_t glyph[4];
    memcpy(&addr, args + 2, sizeof addr);
    memcpy(&stride, args + 6, sizeof stride);
    memcpy(glyph, args + 8, sizeof glyph);
    uint32_t w = glyph[0], h = glyph[1];
    if (!w || !h || w > 512 || h > 512 || stride < w * 4 || stride > 8192) return;
    uint32_t bytes = (uint32_t)stride * h;
    uint8_t *pixels = malloc(bytes);
    if (!pixels) return;
    if (hv_pvg_lite_task_read(v->lite, 0, addr, pixels, bytes)) {
        free(pixels);
        return;
    }
    pthread_mutex_lock(&v->scanout_lock);
    free(v->cursor);
    v->cursor = pixels;
    v->cursor_w = w;
    v->cursor_h = h;
    v->cursor_stride = (uint32_t)stride;
    v->cursor_hot_x = glyph[2];
    v->cursor_hot_y = glyph[3];
    v->cursor_dirty = 1;
    v->direct_cursor_dirty = 1;
    pthread_mutex_unlock(&v->scanout_lock);
}

static _Atomic uint64_t display_generation;

static void draw_cursor(HvVulkan *v) {
    if (v->frame_ready < 0) return;
    const uint8_t *page = hv_pvg_lite_display_page(v->lite);
    uint32_t at = page && v->cursor && (v->cursor_shown || page[0xe04])
                      ? __atomic_load_n((const uint32_t *)(page + 0xe00), __ATOMIC_ACQUIRE) : UINT32_MAX;
    if (!v->cursor_dirty && at == v->cursor_at) return;
    v->cursor_at = at;
    v->cursor_dirty = 0;
    if (!v->cursor_draw_h && at == UINT32_MAX) return;
    v->frame_generation = atomic_fetch_add(&display_generation, 1) + 1;
    size_t stride = (size_t)v->frame_w * 4;
    for (int y = v->cursor_y; y < v->cursor_y + v->cursor_draw_h; y++) {
        size_t off = (size_t)y * stride + (size_t)v->cursor_x * 4;
        memcpy(v->frame[1] + off, v->frame[0] + off, (size_t)v->cursor_draw_w * 4);
    }
    v->cursor_draw_h = 0;
    if (at == UINT32_MAX) return;
    const int scale = 2; /* keep the pointer visible when fitting the desktop to the phone */
    int x = (int)(at & 0xffff) - v->cursor_hot_x * scale;
    int y = (int)(at >> 16) - v->cursor_hot_y * scale;
    int x0 = x < 0 ? 0 : x, y0 = y < 0 ? 0 : y;
    int x1 = x + (int)v->cursor_w * scale, y1 = y + (int)v->cursor_h * scale;
    if (x1 > (int)v->frame_w) x1 = (int)v->frame_w;
    if (y1 > (int)v->frame_h) y1 = (int)v->frame_h;
    if (x1 <= x0 || y1 <= y0) return;
    for (int py = y0; py < y1; py++) {
        const uint8_t *row = v->cursor + (size_t)((py - y) / scale) * v->cursor_stride;
        uint8_t *dst = v->frame[1] + (size_t)py * stride + (size_t)x0 * 4;
        for (int px = x0; px < x1; px++, dst += 4) {
            const uint8_t *src = row + (size_t)((px - x) / scale) * 4;
            for (int c = 0; c < 3; c++) dst[c] = (uint8_t)(src[c] + (dst[c] * (255u - src[3]) + 127) / 255);
        }
    }
    v->cursor_x = x0;
    v->cursor_y = y0;
    v->cursor_draw_w = x1 - x0;
    v->cursor_draw_h = y1 - y0;
}

/* The shown surface as the app's picture of the screen. */
static void update_frame(HvVulkan *v) {
    if (!v->scanout_pending) return;
    uint32_t w = v->scanout_w, h = v->scanout_h;
    size_t n = (size_t)w * h;
    if (w != v->frame_w || h != v->frame_h) {
        uint8_t *base = malloc(n * 4), *shown = malloc(n * 4);
        if (!base || !shown) {
            free(base);
            free(shown);
            return;
        }
        free(v->frame[0]);
        free(v->frame[1]);
        v->frame[0] = base;
        v->frame[1] = shown;
        v->frame_w = w;
        v->frame_h = h;
    }
    v->scanout_pending = 0;
    uint8_t *out = v->frame[0];
    const uint8_t *in = v->scanout[v->scanout_index].map;
    if (v->scanout_bpp == 4) memcpy(out, in, n * 4);
    else {
        pthread_once(&display_half_once, init_display_half);
        for (size_t i = 0; i < n; i++) {
            const uint16_t *px = (const uint16_t *)(in + i * 8);
            out[i * 4] = display_half[px[2]], out[i * 4 + 1] = display_half[px[1]], out[i * 4 + 2] = display_half[px[0]], out[i * 4 + 3] = 255;
        }
    }
    memcpy(v->frame[1], out, n * 4);
    v->cursor_draw_h = 0;
    v->cursor_dirty = 1;
    v->frame_generation = atomic_fetch_add(&display_generation, 1) + 1;
    v->frame_ready = 1;
}

/* Debugging (SPIRV_DIR/dumpall): every live surface as the GPU holds it, to SHOT_DIR/surf-ID-WxH.ppm. */
static void dump_all_surfaces(HvVulkan *v) {
    drain_in_flight(v);
    for (Surf *sf = v->surfaces; sf; sf = sf->next) {
        if (sf->w < 32 || sf->h < 32 || !sf->image || !readback(v, sf)) continue;
        char path[700];
        snprintf(path, sizeof path, "%s/surf-%llu-%ux%u-b%u%s.ppm", v->shot_dir, (unsigned long long)sf->mapping, sf->w, sf->h, sf->bpp,
                 sf->gpu_owned ? "-gpu" : "");
        FILE *f = fopen(path, "wb");
        if (!f) continue;
        fprintf(f, "P6\n%u %u\n255\n", sf->w, sf->h);
        const uint8_t *in = sf->staging_map;
        uint8_t *row = malloc((size_t)sf->w * 3);
        for (uint32_t y = 0; row && y < sf->h; y++) {
            for (uint32_t x = 0; x < sf->w; x++) {
                size_t i = (size_t)y * sf->w + x;
                uint8_t *o = row + x * 3;
                if (sf->bpp == 4) o[0] = in[i * 4 + 2], o[1] = in[i * 4 + 1], o[2] = in[i * 4];
                else if (sf->bpp == 8) {
                    const uint16_t *px = (const uint16_t *)(in + i * 8);
                    o[0] = half_byte(px[0]), o[1] = half_byte(px[1]), o[2] = half_byte(px[2]);
                } else o[0] = o[1] = o[2] = in[i * sf->bpp];
            }
            fwrite(row, 1, (size_t)sf->w * 3, f);
        }
        free(row);
        fclose(f);
        if (sf->bpp == 8) { /* debugging the black background: NaN and infinite halves, which the dump shows white */
            uint64_t nan = 0, inf = 0, one = 0;
            const uint16_t *hp = (const uint16_t *)in;
            for (size_t i = 0; i < (size_t)sf->w * sf->h * 4; i++) {
                uint16_t q = hp[i];
                if ((q & 0x7c00) == 0x7c00) { if (q & 0x3ff) nan++; else inf++; }
                else if ((q & 0x7fff) == 0x3c00) one++;
            }
            say(v, "dump: surface %llu %ux%u halves: %llu NaN, %llu infinite, %llu exactly 1; first pixel %04x %04x %04x %04x",
                (unsigned long long)sf->mapping, sf->w, sf->h, (unsigned long long)nan, (unsigned long long)inf, (unsigned long long)one,
                hp[0], hp[1], hp[2], hp[3]);
        }
        if (sf->bpp == 4) { /* and the alpha, where text on a transparent layer shows */
            snprintf(path, sizeof path, "%s/surf-%llu-%ux%u-alpha.pgm", v->shot_dir, (unsigned long long)sf->mapping, sf->w, sf->h);
            FILE *a = fopen(path, "wb");
            if (!a) continue;
            fprintf(a, "P5\n%u %u\n255\n", sf->w, sf->h);
            for (size_t i = 0; i < (size_t)sf->w * sf->h; i++) fputc(in[i * 4 + 3], a);
            fclose(a);
        }
    }
}

/* ---- hv_pvg_metal_* ---- */
typedef struct {
    int kind; /* 1 Vulkan, 2 recorder */
    HvVulkan *vk;
    Recorder *rec;
} Side;

static pthread_mutex_t active_vk_lock = PTHREAD_MUTEX_INITIALIZER;
static HvVulkan *active_vk;

HvPvgMetal *hv_pvg_metal_create(HvPvgLite *lite) {
    const char *want = getenv("TRILITH_PVG_VULKAN");
    if (want && *want == '1') {
        HvVulkan *v = calloc(1, sizeof *v);
        Side *s = calloc(1, sizeof *s);
        if (!v || !s) return free(v), free(s), NULL;
        pthread_mutex_init(&v->gpu_lock, NULL);
        pthread_mutex_init(&v->scanout_lock, NULL);
        v->lite = lite;
        v->started = time(NULL);
        v->frame_ready = -1;
        v->trace_left = getenv("TRILITH_VK_TRACE") ? atoi(getenv("TRILITH_VK_TRACE")) : 0;
        const char *dir = getenv("TRILITH_SPIRV_DIR");
        snprintf(v->spirv_dir, sizeof v->spirv_dir, "%s", dir ? dir : ".");
        const char *shot = getenv("TRILITH_PVG_SHOTS");
        if (shot) snprintf(v->shot_dir, sizeof v->shot_dir, "%s", shot), mkdir(shot, 0755);
        if (vulkan_init(v)) {
            say(v, "not available: drawing nothing");
            pthread_mutex_destroy(&v->scanout_lock);
            pthread_mutex_destroy(&v->gpu_lock);
            free(v), free(s);
            return NULL;
        }
        pthread_once(&gpu_queue_once, init_gpu_queue);
        s->kind = 1, s->vk = v;
        pthread_mutex_lock(&active_vk_lock);
        active_vk = v;
        pthread_mutex_unlock(&active_vk_lock);
        say(v, "replaying the guest's GPU work (shaders from %s)", v->spirv_dir);
        return (HvPvgMetal *)s;
    }
    Recorder *r = pvg_record_create(lite);
    if (!r) return NULL;
    Side *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->kind = 2, s->rec = r;
    return (HvPvgMetal *)s;
}

void hv_pvg_metal_destroy(HvPvgMetal *m) {
    Side *s = (Side *)m;
    if (!s) return;
    if (s->kind == 2) pvg_record_destroy(s->rec);
    if (s->kind == 1) {
        HvVulkan *v = s->vk;
        pthread_mutex_lock(&active_vk_lock);
        if (active_vk == v) active_vk = NULL;
        pthread_mutex_unlock(&active_vk_lock);
        hv_pvg_metal_quiesce(m);
        drain_in_flight(v);
        if (v->comp_started) {
            pthread_mutex_lock(&v->comp_lock);
            v->comp_stop = 1;
            pthread_cond_broadcast(&v->comp_cv);
            pthread_mutex_unlock(&v->comp_lock);
            pthread_join(v->comp_thread, NULL);
            v->comp_started = 0;
        }
        vkDeviceWaitIdle(v->dev);
        if (v->cache && v->pipelines != v->cache_saved_at) save_cache(v);
        for (uint32_t i = 0; i < MAX_TASKS; i++) release_task(v, i);
        while (v->retired_objects) {
            Obj *o = v->retired_objects;
            v->retired_objects = o->next_retired;
            free(o);
        }
        while (v->surfaces) {
            Surf *sf = v->surfaces;
            v->surfaces = sf->next;
            surf_free(v, sf);
            dig(v);
        }
        for (uint32_t i = 0; i < EXEC_SLOTS; i++) {
            dig_slot(v, &v->slots[i]);
            if (v->slots[i].fence) vkDestroyFence(v->dev, v->slots[i].fence, NULL);
            if (v->slots[i].dpool) vkDestroyDescriptorPool(v->dev, v->slots[i].dpool, NULL);
            if (v->slots[i].arena) vkDestroyBuffer(v->dev, v->slots[i].arena, NULL);
            if (v->slots[i].arena_memory) vkUnmapMemory(v->dev, v->slots[i].arena_memory), vkFreeMemory(v->dev, v->slots[i].arena_memory, NULL);
        }
        pthread_mutex_destroy(&v->comp_lock);
        pthread_cond_destroy(&v->comp_cv);
        say(v, "%llu execs, %llu passes, %llu draws (%llu skipped), %llu pipelines (%llu failed), %llu other encoders skipped",
            (unsigned long long)v->execs, (unsigned long long)v->passes, (unsigned long long)v->draws, (unsigned long long)v->draws_skipped,
            (unsigned long long)v->pipelines, (unsigned long long)v->pipeline_failures, (unsigned long long)v->skipped_encoders);
        free(v->cmd_scratch);
        free(v->cursor);
        free(v->frame[0]);
        free(v->frame[1]);
        free_scanout_buffer(v, &v->scanout[0]);
        free_scanout_buffer(v, &v->scanout[1]);
        free_scanout_buffer(v, &v->scanout[2]);
        if (v->scanout_blit_img) vkDestroyImage(v->dev, v->scanout_blit_img, NULL), vkFreeMemory(v->dev, v->scanout_blit_mem, NULL);
        pthread_mutex_destroy(&v->scanout_lock);
        pthread_mutex_destroy(&v->gpu_lock);
        for (size_t i = 0; i < sizeof v->dest / sizeof v->dest[0]; i++) {
            if (!v->dest[i].image) continue;
            vkDestroyImageView(v->dev, v->dest[i].view, NULL);
            vkDestroyImage(v->dev, v->dest[i].image, NULL);
            vkFreeMemory(v->dev, v->dest[i].memory, NULL);
        }
        for (size_t i = 0; i < sizeof v->zero_dest / sizeof v->zero_dest[0]; i++) {
            if (!v->zero_dest[i].image) continue;
            vkDestroyImageView(v->dev, v->zero_dest[i].view, NULL);
            vkDestroyImage(v->dev, v->zero_dest[i].image, NULL);
            vkFreeMemory(v->dev, v->zero_dest[i].memory, NULL);
        }
        vkDestroyImageView(v->dev, v->dummy_storage_view, NULL);
        for (int i = 0; i < DIM_COUNT; i++) {
            vkDestroyImageView(v->dev, v->dummy_view[i], NULL);
            vkDestroyImage(v->dev, v->dummy_images[i], NULL);
            vkFreeMemory(v->dev, v->dummy_image_memory[i], NULL);
        }
        vkDestroySampler(v->dev, v->default_sampler, NULL);
        vkDestroyBuffer(v->dev, v->dummy_buffer.buffer, NULL);
        vkFreeMemory(v->dev, v->dummy_buffer.memory, NULL);
        vkDestroyPipelineCache(v->dev, v->cache, NULL);
        vkDestroyCommandPool(v->dev, v->pool, NULL);
        vkDestroyDevice(v->dev, NULL);
        vkDestroyInstance(v->instance, NULL);
        free(v);
    }
    free(s);
}

/* 0x34: {task, count, {ref, u8 host invalid, host valid, guest invalid, guest valid, u16}}: the guest wrote
   these (host invalid): bring our copies from guest memory before they are used again. */
static void invalidate(HvVulkan *v, const uint32_t *a, uint32_t n) {
    if (n < 8 || n < 8 + a[1] * 8ull) return;
    const uint8_t *e = (const uint8_t *)(a + 2);
    for (uint32_t i = 0; i < a[1]; i++, e += 8) {
        uint32_t ref;
        memcpy(&ref, e, 4);
        Obj *o = object(v, ref, a[0]);
        if (!o) continue;
        if (e[6]) o->guest_stale = 1; /* as Apple's host: {ref, host invalid, host valid, guest invalid, guest valid} */
        if (e[7]) o->guest_stale = 0;
        if (e[4]) o->host_stale = 1, v->invalidated++;
        if (e[5]) o->host_stale = 0;
    }
}

/* 0x35, 0x3e: {task, count, refs}: our copies (what the GPU drew) back to guest memory, which the guest
   then reads (Metal's synchronizeResource; shared memory on Apple's host). Execs are synchronous, so the
   GPU is done with them. */
static void synchronize(HvVulkan *v, const uint32_t *a, uint32_t n) {
    if (n < 8 || n < 8 + a[1] * 4ull) return;
    if (g_win_seen) { /* debugging the stall: what the guest asks to see after the window */
        static int told;
        char t[600] = "";
        for (uint32_t i = 0; i < a[1] && i < 12; i++) {
            Obj *o = object(v, a[2 + i], a[0]);
            size_t u = strlen(t);
            if (!o) { snprintf(t + u, sizeof t - u, " [%u: none]", a[2 + i]); continue; }
            snprintf(t + u, sizeof t - u, " [%u: kind %d %s len %llu %ux%u gpu_wrote %d stale %d]", a[2 + i], o->kind,
                     o->surf ? "surface" : o->tex_layout ? "private" : o->over ? "over" : o->map ? "buffer" : "-", (unsigned long long)o->length,
                     o->w, o->h, o->kind == 1 ? o->gpu_wrote : o->surf ? o->surf->gpu_owned : o->gpu_wrote, o->host_stale);
        }
        if (told++ < 30) say(v, "synchronize after the window: task %u, %u objects:%s", a[0], a[1], t);
    }
    for (uint32_t i = 0; i < a[1]; i++) {
        Obj *o = object(v, a[2 + i], a[0]);
        if (o && o->kind == 2 && o->tex_layout && !o->surf && o->w == 800 && o->h == 600) { /* debugging the black window */
            static int told_sync;
            uint32_t pg = 0;
            hv_pvg_lite_task_pages(v->lite, a[0], o->vpage, 1, &pg);
            if (told_sync++ < 40) say(v, "synchronize private 800x600 texture: task %u page %x stale %d gpu_wrote %d", a[0], pg, o->host_stale, o->gpu_wrote);
        }
        if (!o || o->host_stale) continue; /* ours is older than the guest's: nothing to give back */
        /* only what the GPU wrote: anything else, guest memory holds the newer bytes (the CPU writes shared
           memory without telling), and writing ours back corrupted macOS (the hello screen stopped) */
        if (o->kind == 1 ? !o->gpu_wrote : o->surf ? !o->surf->gpu_owned : !o->gpu_wrote) continue;
        if (o->kind == 1 && o->map && o->vpage) {
            guest_buffer_copy(v, a[0], o, 1);
            v->synchronized++;
        } else if (o->kind == 2 && o->surf) {
            if (o->surf->plane == SURFACE_X420_RGB || !readback(v, o->surf)) continue;
            surface_copy(v, o->surf, 1);
            o->surf->hash = surface_hash(v, o->surf);
            invalidate_surface_aliases(v, o->surf);
            v->synchronized++;
        } else if (o->kind == 2 && o->tex_layout && o->image && o->length && o->length <= (1ull << 30)) {
            if (!o->guest_buf &&
                make_buffer(v, (o->length + 0x3fff) & ~0x3fffull,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            &o->guest_buf, &o->guest_mem, &o->guest_map))
                continue;
            int was;
            oneshot_begin(v, &was);
            barrier(v);
            uint32_t bpp = format_bytes(o->format);
            for (uint32_t m = 0; m < o->tex_mips && m < o->mips; m++) {
                const uint8_t *mip = o->tex_layout + m * 36;
                uint64_t off, row;
                uint32_t w, h;
                memcpy(&off, mip, 8), memcpy(&row, mip + 0x10, 8), memcpy(&w, mip + 0x18, 4), memcpy(&h, mip + 0x1c, 4);
                uint64_t at = o->tex_base + off;
                if (!w || !h || row % bpp || at + row * h > o->length) continue;
                VkBufferImageCopy c = {.bufferOffset = at, .bufferRowLength = (uint32_t)(row / bpp),
                                       .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1}, .imageExtent = {w, h, 1}};
                vkCmdCopyImageToBuffer(v->cb, o->image, VK_IMAGE_LAYOUT_GENERAL, o->guest_buf, 1, &c);
            }
            barrier(v);
            oneshot_end(v, was);
            void *keep = o->map;
            o->map = o->guest_map;
            guest_buffer_copy(v, a[0], o, 1);
            o->map = keep;
            o->guest_stale = 0;
            v->synchronized++;
        } else if (o->kind == 2 && o->over && o->over->kind == 1 && o->over->buffer && o->over->map &&
                   o->over->vpage && o->over_row && o->image && !is_depth(o->format)) {
            uint32_t bpp = format_bytes(o->format);
            uint64_t width_bytes = (uint64_t)o->w * bpp;
            if (!bpp || o->over_row < width_bytes || (o->over_row % bpp) ||
                o->over_offset > o->over->length || width_bytes > o->over->length - o->over_offset ||
                (o->h && o->h - 1 > (o->over->length - o->over_offset - width_bytes) / o->over_row))
                continue;
            int was;
            oneshot_begin(v, &was);
            barrier(v);
            VkBufferImageCopy c = {.bufferOffset = o->over_offset, .bufferRowLength = (uint32_t)(o->over_row / bpp),
                                   .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {o->w, o->h, 1}};
            vkCmdCopyImageToBuffer(v->cb, o->image, VK_IMAGE_LAYOUT_GENERAL, o->over->buffer, 1, &c);
            barrier(v);
            oneshot_end(v, was);
            guest_buffer_copy(v, a[0], o->over, 1);
            o->over->version++;
            o->copied_version = o->over->version;
            v->synchronized++;
        }
    }
}

/* WindowServer keeps several screen buffers and, for most frames, redraws only the rectangles that changed since it
   last drew the buffer it is drawing into (it copies them from its composite texture). One of our buffers that ever
   missed a change kept it missing: a black icon from the first frames, pages left unclipped by a slide, coming back
   every third frame (the flicker, the "looping" and torn images). So at each swap the frame just shown is copied to
   the other screen buffers WindowServer has not started drawing into since: drawing only what changed over the newest
   frame gives the same picture as over an older one, so this is always safe, and every buffer is then up to date. */
static void sync_screen_buffers(HvVulkan *v, Surf *shown) {
    if (!shown || !shown->image || shown->w < 640) return;
    { /* testing: SPIRV_DIR/no-screen-sync */
        static int checked, off;
        if (!checked++) {
            char f[600];
            snprintf(f, sizeof f, "%s/no-screen-sync", v->spirv_dir);
            off = !access(f, F_OK);
            if (off) say(v, "screen buffers not brought up to date");
        }
        if (off) return;
    }
    shown->shown = 1, shown->gen_at_swap = shown->gpu_gen;
    if (shown->mapping == v->screen_sync_mapping && shown->gpu_gen == v->screen_sync_gen) return;
    int was = -1;
    for (Surf *o = v->surfaces; o; o = o->next) {
        if (o == shown || !o->shown || !o->image || o->unmapped || o->w != shown->w || o->h != shown->h || o->format != shown->format)
            continue;
        if (o->gpu_gen != o->gen_at_swap) continue; /* WindowServer is drawing its next frame into it: leave that alone */
        if (was < 0) oneshot_begin(v, &was), barrier(v);
        VkImageCopy ic = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .extent = {shown->w, shown->h, 1}};
        vkCmdCopyImage(v->cb, shown->image, VK_IMAGE_LAYOUT_GENERAL, o->image, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
        o->gpu_owned = 1, o->uploaded = 1;
        o->gpu_gen++, o->gen_at_swap = o->gpu_gen;
        v->screen_syncs++;
    }
    if (was >= 0) {
        barrier(v);
        if (oneshot_end(v, was) != VK_SUCCESS) return;
    }
    v->screen_sync_mapping = shown->mapping;
    v->screen_sync_gen = shown->gpu_gen;
}

static uint8_t half_byte(uint16_t h);
static void submit_locked(HvVulkan *v, HvPvgLite *lite, uint32_t ch, uint32_t *cmd, uint32_t len);
static void unmap_locked(HvVulkan *v, uint32_t mapping);

typedef struct {
    HvVulkan *vk;
    HvPvgLite *lite;
    uint32_t *cmd;
    uint32_t channel, size, mapping;
} GpuWork;

static void run_gpu_work(void *opaque) {
    static int gpu_pinned;
    if (gpu_queue && !gpu_pinned) {
        gpu_pinned = 1;
        trilith_pin_big_cores();
        setpriority(PRIO_PROCESS, 0, -4);
    }
    GpuWork *work = opaque;
    pthread_mutex_lock(&work->vk->gpu_lock);
    if (work->cmd) submit_locked(work->vk, work->lite, work->channel, work->cmd, work->size);
    else unmap_locked(work->vk, work->mapping);
    pthread_mutex_unlock(&work->vk->gpu_lock);
}

static void run_queued_gpu_work(void *opaque) {
    run_gpu_work(opaque);
    free(opaque);
}

static void queue_gpu_work(GpuWork work) {
    if (!gpu_queue) {
        run_gpu_work(&work);
        return;
    }
    GpuWork *pending = malloc(sizeof *pending);
    if (!pending) {
        dispatch_sync_f(gpu_queue, &work, run_gpu_work);
        return;
    }
    *pending = work;
    dispatch_async_f(gpu_queue, pending, run_queued_gpu_work);
}

void hv_pvg_metal_submit(HvPvgMetal *m, HvPvgLite *lite, uint32_t ch, uint32_t *cmd, uint32_t len) {
    Side *side = (Side *)m;
    if (side->kind == 2) {
        pvg_record_submit(side->rec, lite, ch, cmd, len);
        return;
    }
    queue_gpu_work((GpuWork){.vk = side->vk, .lite = lite, .cmd = cmd, .channel = ch, .size = len});
}

static void submit_locked(HvVulkan *v, HvPvgLite *lite, uint32_t ch, uint32_t *cmd, uint32_t len) {
    if (v->nan_pending) nan_scan(v);
    uint32_t op = cmd[0] & 0xffff, skip = (cmd[0] >> 16) * 8;
    {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        uint64_t ms = (uint64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
        uint32_t k = v->nlast++ % 32;
        v->last_ops[k].op = op, v->last_ops[k].ch = ch, v->last_ops[k].len = len, v->last_ops[k].stamp = cmd[2], v->last_ops[k].ms = ms;
        v->last_submit_ms = ms, v->stall_told = 0;
    }
    const uint32_t *args = (const uint32_t *)((const uint8_t *)cmd + 12 + skip);
    uint32_t n = len > 12 + skip ? len - 12 - skip : 0;
    int completed_async = 0;
    if ((op == 0x43 || op == 0x45) && n >= 12) {
        if (args[0] < 16) v->task_execs[args[0]]++, v->task_channel[args[0]] = ch; /* debugging: execs by task */
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        completed_async = exec(v, lite, ch, cmd, args, n) == 1;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        { /* a slow exec holds the guest's GPU watchdog: over a few seconds its driver calls the GPU hung */
            double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
            static int told;
            if (ms > 300 && told++ < 60) say(v, "slow exec: %.0f ms (task %u, %llu pipelines so far)", ms, args[0], (unsigned long long)v->pipelines);
        }
    } else if (op == 0x37 || op == 0x3f) {
        /* macOS 13's exec and purgeable hints: no GPU work or barrier needed. */
    } else if (op == 4) {
        set_cursor(v, args, n);
        hv_pvg_lite_command(lite, cmd, len);
    } else if (op == 5 && n >= 8) {
        pthread_mutex_lock(&v->scanout_lock);
        v->cursor_shown = args[1] & 1;
        pthread_mutex_unlock(&v->scanout_lock);
        hv_pvg_lite_command(lite, cmd, len);
    } else if ((op == 0x25 && n >= 8) || (op == 0x28 && n >= 16)) {
        /* A wrapped slot can still be executing an older batch. Its fence
           must never release resources used by a more recent submission. */
        wait_slot(v, v->cur_slot);
        if (v->slots[v->cur_slot].ngrave >= 1536) {
            drain_in_flight(v);
            bind_slot(v, v->cur_slot);
            dig(v);
        }
        release_object(v, args[0], op == 0x25 ? args[1] : args[3]);
    } else {
        drain_in_flight(v);
        bind_slot(v, v->cur_slot);
        if (!v->recording) dig(v);
        if (op == 0x34) {
            invalidate(v, args, n);
        } else if (op == 0x35 || op == 0x3e) {
            synchronize(v, args, n);
        } else if (op == 0x20 && n >= 4) {
            release_task(v, args[0] >> 1);
        } else {
            if (op == 8 && n >= 16) {
                v->swaps++;
                uint64_t shown = (uint64_t)args[3] << 32 | args[2];
                time_t t = time(NULL);
                Surf *shown_surf = surface(v, shown);
                capture_scanout(v, shown_surf);
                sync_screen_buffers(v, shown_surf);
                { /* debugging the flicker (SPIRV_DIR/swapdump): the next 80 swapped frames, small, to SPIRV_DIR/../swaps */
                    static int left;
                    static time_t checked;
                    time_t now = time(NULL);
                    if (now != checked) {
                        checked = now;
                        char df[600];
                        snprintf(df, sizeof df, "%s/swapdump", v->spirv_dir);
                        if (!access(df, F_OK)) {
                            unlink(df), left = 80;
                            char dd[600];
                            snprintf(dd, sizeof dd, "%s/../swaps", v->spirv_dir);
                            mkdir(dd, 0755);
                        }
                    }
                    if (left > 0 && shown_surf && shown_surf->w >= 640 && readback(v, shown_surf)) {
                        left--;
                        char path[700];
                        snprintf(path, sizeof path, "%s/../swaps/swap-%05llu-s%llu-x%llu.ppm", v->spirv_dir, (unsigned long long)v->swaps,
                                 (unsigned long long)shown, (unsigned long long)v->exec_serial);
                        FILE *f = fopen(path, "wb");
                        if (f) {
                            uint32_t W = shown_surf->w / 4, H = shown_surf->h / 4;
                            fprintf(f, "P6\n%u %u\n255\n", W, H);
                            const uint8_t *in = shown_surf->staging_map;
                            for (uint32_t y = 0; y < H; y++)
                                for (uint32_t x = 0; x < W; x++) {
                                    size_t i = (size_t)(y * 4) * shown_surf->w + x * 4;
                                    uint8_t o[3];
                                    if (shown_surf->bpp == 4) o[0] = in[i * 4 + 2], o[1] = in[i * 4 + 1], o[2] = in[i * 4];
                                    else {
                                        const uint16_t *px = (const uint16_t *)(in + i * 8);
                                        o[0] = half_byte(px[0]), o[1] = half_byte(px[1]), o[2] = half_byte(px[2]);
                                    }
                                    fwrite(o, 1, 3, f);
                                }
                            fclose(f);
                        }
                    }
                }
                if (!v->shot_dir[0] && t - v->last_shot >= 5) { /* SPIRV_DIR/shots made while running */
                    char sf2[600];
                    snprintf(sf2, sizeof sf2, "%s/shots", v->spirv_dir);
                    if (!access(sf2, F_OK)) snprintf(v->shot_dir, sizeof v->shot_dir, "%s/../shots", v->spirv_dir), mkdir(v->shot_dir, 0755);
                    else v->last_shot = t;
                }
                if (v->shot_dir[0] && t - v->last_shot >= 5) {
                    v->last_shot = t;
                    char df[600];
                    snprintf(df, sizeof df, "%s/dumpall", v->spirv_dir);
                    if (!access(df, F_OK)) dump_all_surfaces(v);
                    Surf *sf = surface(v, shown);
                    say(v, "swap to surface %llu (%s, %ux%u); prims 0:%llu 1:%llu 2:%llu 3:%llu 4:%llu other:%llu", (unsigned long long)shown,
                        sf ? "known" : "unknown", sf ? sf->w : 0, sf ? sf->h : 0, (unsigned long long)v->prims[0], (unsigned long long)v->prims[1],
                        (unsigned long long)v->prims[2], (unsigned long long)v->prims[3], (unsigned long long)v->prims[4], (unsigned long long)v->prims[7]);
                    if (sf && sf->plane != SURFACE_X420_RGB && readback(v, sf)) {
                        surface_copy(v, sf, 1);
                        sf->hash = surface_hash(v, sf);
                    }
                    char name[64];
                    snprintf(name, sizeof name, "screen-%04ld-s%llu.ppm", (long)(t - v->started), (unsigned long long)shown);
                    if (sf && sf->w >= 640) pvg_dump_surface(lite, v->shot_dir, shown, name);
                }
            }
            hv_pvg_lite_command(lite, cmd, len);
        }
    }
    time_t t = time(NULL);
    if (t - v->last_log >= 15) {
        v->last_log = t;
        if (v->cache && v->pipelines != v->cache_saved_at) save_cache(v);
        if (stale_on > 0 || stale_checked[0] || stale_checked[1])
            say(v, "stale buffers used: gpu-written %llu of %llu checks (%llu KB differ), over 4 MB %llu of %llu (%llu KB)",
                (unsigned long long)stale_count[0], (unsigned long long)stale_checked[0], (unsigned long long)(stale_bytes[0] >> 10),
                (unsigned long long)stale_count[1], (unsigned long long)stale_checked[1], (unsigned long long)(stale_bytes[1] >> 10));
        say(v, "%llu execs, %llu passes, %llu draws (%llu skipped: no pass %llu, no pipeline %llu, broken %llu, variant %llu, points/lines %llu, index %llu), %llu pipelines (%llu failed), %llu swaps",
            (unsigned long long)v->execs, (unsigned long long)v->passes, (unsigned long long)v->draws, (unsigned long long)v->draws_skipped,
            (unsigned long long)v->skip_why[0], (unsigned long long)v->skip_why[1], (unsigned long long)v->skip_why[2],
            (unsigned long long)v->skip_why[3], (unsigned long long)v->skip_why[4], (unsigned long long)v->skip_why[5],
            (unsigned long long)v->pipelines, (unsigned long long)v->pipeline_failures, (unsigned long long)v->swaps);
        {
            uint32_t mask = 0, pend = 0;
            uint64_t untaken = 0, vb = hv_pvg_lite_vblanks(v->lite, &mask, &pend, &untaken);
            say(v, "display events: %llu refresh interrupts (%llu ticks already pending), mask %x, pending %x", (unsigned long long)vb,
                (unsigned long long)untaken, mask, pend);
            char t[300] = "";
            for (int k = 0; k < 16; k++)
                if (v->task_execs[k]) snprintf(t + strlen(t), sizeof t - strlen(t), " task %d (ch %u): %llu", k, v->task_channel[k], (unsigned long long)v->task_execs[k]);
            say(v, "execs by task:%s; %llu GPU writes put back in guest memory", t, (unsigned long long)v->written_back);
            hv_pvg_lite_reg_report();
        }
        uint32_t live = 0;
        for (Surf *sf = v->surfaces; sf; sf = sf->next) live++;
        say(v, "%llu objects replaced, %llu MB of buffers made in all, %u surfaces live, %llu unmapped, %llu blits (%llu skipped), %llu screen buffers brought up to date, %llu held frames shown late",
            (unsigned long long)v->objects_replaced, (unsigned long long)(v->buffer_bytes >> 20), live,
            (unsigned long long)v->surfaces_unmapped, (unsigned long long)v->blits, (unsigned long long)v->blits_skipped, (unsigned long long)v->screen_syncs,
            (unsigned long long)v->held_shown);
        say(v, "%llu render-target copies for shaders that read them (%llu MiB), %llu draws that sample their own target, "
            "%llu pipelines specialized on a configuration (%llu configurations unreadable), %llu texture writes lost, "
            "%llu GPU surfaces redrawn by the CPU, %llu objects invalidated, %llu synchronized back, %llu queries answered (%llu not), "
            "%llu other encoders skipped, %llu dispatches (%llu skipped, %llu compute pipelines)",
            (unsigned long long)v->dest_copies, (unsigned long long)(v->dest_bytes >> 20),
            (unsigned long long)v->feedback_draws, (unsigned long long)v->spec_variants,
            (unsigned long long)v->spec_unread, (unsigned long long)v->writes_lost, (unsigned long long)v->cpu_redraws,
            (unsigned long long)v->invalidated, (unsigned long long)v->synchronized, (unsigned long long)v->info_answered,
            (unsigned long long)v->info_unanswered, (unsigned long long)v->skipped_encoders, (unsigned long long)v->dispatches,
            (unsigned long long)v->dispatches_skipped, (unsigned long long)v->compute_pipelines);
    }
    if (!completed_async) complete_in_channel_order(v, lite, ch, cmd[2]);
    free(cmd);
}

int hv_pvg_metal_snapshot(HvPvgMetal *m, uint8_t *bgra, uint32_t width, uint32_t height) {
    (void)m, (void)bgra, (void)width, (void)height;
    return -1;
}
/* Debugging (SPIRV_DIR/ramgrep, a comma-separated list of words): lines of text in guest RAM with any of them
   (macOS's kernel log buffer, crash reasons) to SPIRV_DIR/../ramgrep.txt, as the command-line host's HV_RAM_GREP;
   the trigger file is removed. Run from the app's frame polling, so it works while macOS draws nothing. */
static void ram_grep(HvVulkan *v) {
    static time_t last;
    time_t t = time(NULL);
    if (t - last < 5) return;
    last = t;
    char trig[600], outp[600], words[512] = "";
    snprintf(trig, sizeof trig, "%s/ramgrep", v->spirv_dir);
    FILE *tf = fopen(trig, "r");
    if (!tf) return;
    if (!fgets(words, sizeof words, tf)) words[0] = 0;
    fclose(tf);
    unlink(trig);
    words[strcspn(words, "\r\n")] = 0;
    HvVmapple *bd = hv_vm_board();
    if (!bd || !bd->ram || !words[0]) return;
    const char *w[16];
    int nw = 0;
    for (char *k = strtok(words, ","); k && nw < 16; k = strtok(NULL, ",")) w[nw++] = k;
    snprintf(outp, sizeof outp, "%s/../ramgrep.txt", v->spirv_dir);
    FILE *out = fopen(outp, "w");
    uint64_t hits = 0;
    for (uint64_t i = 0; out && i < bd->ram_size && hits < 20000;) {
        uint64_t j = i;
        while (j < bd->ram_size && j - i < 1024 && bd->ram[j] >= 32 && bd->ram[j] < 127) j++;
        if (j - i >= 12)
            for (int k = 0; k < nw; k++)
                if (memmem(bd->ram + i, j - i, w[k], strlen(w[k]))) {
                    fprintf(out, "%llx: %.*s\n", (unsigned long long)(0x70000000ull + i), (int)(j - i), bd->ram + i);
                    hits++;
                    break;
                }
        i = j + 1;
    }
    if (out) fclose(out);
    say(v, "RAM grep: %llu lines to %s", (unsigned long long)hits, outp);
}

int hv_pvg_metal_frame(HvPvgMetal *m, const uint8_t **pixels, uint32_t *width, uint32_t *height, uint64_t *generation) {
    Side *s = (Side *)m;
    if (!s || s->kind != 1) return -1;
    HvVulkan *v = s->vk;
    ram_grep(v);
    /* The renderer writes the inactive buffer. It only needs this lock when
       publishing an index, so presenting the last completed swap stays independent of GPU work. */
    pthread_mutex_lock(&v->scanout_lock);
    update_frame(v);
    draw_cursor(v);
    pthread_mutex_unlock(&v->scanout_lock);
    if (pthread_mutex_trylock(&v->gpu_lock) == 0) {
        /* The command history and surface list share the submission lock. */
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        uint64_t ms = (uint64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
        if (v->last_submit_ms && ms - v->last_submit_ms > 20000ull * (1 + 3 * v->stall_told) && v->stall_told < 3) {
            v->stall_told++; /* at 20 s, 80 s, 140 s */
            char t[1200] = "";
            uint32_t n = v->nlast < 32 ? v->nlast : 32;
            for (uint32_t i = 0; i < n; i++) {
                uint32_t k = (v->nlast - n + i) % 32;
                size_t u = strlen(t);
                snprintf(t + u, sizeof t - u, " %x/ch%u/%u@-%llus", v->last_ops[k].op, v->last_ops[k].ch, v->last_ops[k].len,
                         (unsigned long long)((ms - v->last_ops[k].ms) / 1000));
            }
            say(v, "no command for %llu s; the last ones (op/channel/length/age):%s", (unsigned long long)((ms - v->last_submit_ms) / 1000), t);
            {
                uint32_t mask = 0, pend = 0;
                uint64_t untaken = 0, vb = hv_pvg_lite_vblanks(v->lite, &mask, &pend, &untaken);
                say(v, "display events: %llu refresh interrupts (%llu ticks already pending), mask %x, pending %x, swaps %llu", (unsigned long long)vb,
                    (unsigned long long)untaken, mask, pend, (unsigned long long)v->swaps);
            }
            for (uint64_t k = v->exec_summaries > 24 ? v->exec_summaries - 24 : 0; k < v->exec_summaries; k++) say(v, "last execs: %s", v->sum_ring[k % 24]);
            if (v->stall_told == 1 && v->shot_dir[0]) {
                dump_all_surfaces(v);
                say(v, "surfaces written to %s", v->shot_dir);
            }
        }
        pthread_mutex_unlock(&v->gpu_lock);
    }
    int i = v->frame_ready;
    if (i < 0 || !v->frame[i]) return -1;
    *pixels = v->frame[i], *width = v->frame_w, *height = v->frame_h;
    *generation = v->frame_generation;
    return 0;
}

/* Direct scanout conversion into an ANativeWindow RGBA_8888 buffer (zero intermediate frame copies). */
int hv_pvg_vulkan_present_rgba(uint8_t *dst, int dst_stride, int dst_w, int dst_h, uint64_t *generation, int *out_w, int *out_h) {
    pthread_mutex_lock(&active_vk_lock);
    HvVulkan *v = active_vk;
    if (!v) {
        pthread_mutex_unlock(&active_vk_lock);
        return -1;
    }
    ram_grep(v);
    if (v->held_mapping) { /* the last swap was held back and nothing came after it: show it */
        struct timespec hts;
        clock_gettime(CLOCK_MONOTONIC, &hts);
        uint64_t hnow = (uint64_t)hts.tv_sec * 1000 + (uint64_t)hts.tv_nsec / 1000000;
        if (hnow - v->held_ms > 500 && pthread_mutex_trylock(&v->gpu_lock) == 0) {
            Surf *held = NULL;
            for (Surf *o = v->surfaces; o && v->held_mapping; o = o->next)
                if (o->mapping == v->held_mapping && o->image && !o->unmapped) held = o;
            v->held_mapping = 0;
            if (held) {
                v->forcing_scanout = 1;
                capture_scanout(v, held);
                v->forcing_scanout = 0;
                if (v->held_shown++ < 20) say(v, "held frame of surface %llu shown late", (unsigned long long)held->mapping);
            }
            pthread_mutex_unlock(&v->gpu_lock);
        }
    }
    pthread_mutex_lock(&v->scanout_lock);
    if (!v->scanout_w || !v->scanout_h || !v->scanout[v->scanout_index].map) {
        pthread_mutex_unlock(&v->scanout_lock);
        pthread_mutex_unlock(&active_vk_lock);
        return -1;
    }
    uint32_t w = v->scanout_w, h = v->scanout_h;
    const uint8_t *page = hv_pvg_lite_display_page(v->lite);
    uint32_t at = page && v->cursor && (v->cursor_shown || page[0xe04])
                      ? __atomic_load_n((const uint32_t *)(page + 0xe00), __ATOMIC_ACQUIRE) : UINT32_MAX;
    if (v->direct_pending || v->direct_cursor_dirty || at != v->direct_cursor_at || !v->direct_generation) {
        v->direct_pending = 0;
        v->direct_cursor_dirty = 0;
        v->direct_cursor_at = at;
        v->direct_generation = atomic_fetch_add(&display_generation, 1) + 1;
    }
    if (out_w) *out_w = (int)w;
    if (out_h) *out_h = (int)h;
    if (generation && *generation && *generation == v->direct_generation) {
        pthread_mutex_unlock(&v->scanout_lock);
        pthread_mutex_unlock(&active_vk_lock);
        return 1;
    }
    if (!dst || dst_w <= 0 || dst_h <= 0 || dst_stride / 4 < dst_w) {
        pthread_mutex_unlock(&v->scanout_lock);
        pthread_mutex_unlock(&active_vk_lock);
        return -2;
    }
    const uint8_t *in = v->scanout[v->scanout_index].map;
    uint32_t scanout_bpp = v->scanout_bpp;
    uint64_t out_gen = v->direct_generation;
    v->presenting_index = (int)v->scanout_index;
    pthread_mutex_unlock(&v->scanout_lock);
    uint32_t source_w = w;
    if (dst_w != (int)w || dst_h != (int)h) {
        /* A SurfaceView can resize between probing the frame and locking its buffer. */
        w = (uint32_t)dst_w < w ? (uint32_t)dst_w : w;
        h = (uint32_t)dst_h < h ? (uint32_t)dst_h : h;
        for (int y = 0; y < dst_h; y++) {
            uint32_t start = y < (int)h ? w : 0;
            uint32_t *row = (uint32_t *)(dst + (size_t)y * dst_stride);
            for (uint32_t x = start; x < (uint32_t)dst_w; x++) row[x] = 0xff000000u;
        }
    }
    if (scanout_bpp == 4) {
#ifdef __aarch64__
        const uint8x16_t alpha = vdupq_n_u8(255);
#endif
        for (uint32_t y = 0; y < h; y++) {
            const uint8_t *src = in + (size_t)y * source_w * 4;
            uint8_t *row = dst + (size_t)y * dst_stride;
            uint32_t x = 0;
#ifdef __aarch64__
            for (; x + 16 <= w; x += 16) {
                uint8x16x4_t bgra = vld4q_u8(src + x * 4);
                uint8x16x4_t rgba = {{bgra.val[2], bgra.val[1], bgra.val[0], alpha}};
                vst4q_u8(row + x * 4, rgba);
            }
#endif
            for (; x < w; x++) {
                row[x * 4 + 0] = src[x * 4 + 2];
                row[x * 4 + 1] = src[x * 4 + 1];
                row[x * 4 + 2] = src[x * 4 + 0];
                row[x * 4 + 3] = 255;
            }
        }
    } else {
        pthread_once(&display_half_once, init_display_half);
        for (uint32_t y = 0; y < h; y++) {
            const uint16_t *px = (const uint16_t *)(in + (size_t)y * source_w * 8);
            uint8_t *row = dst + (size_t)y * dst_stride;
            uint32_t x = 0;
            for (; x + 4 <= w; x += 4, px += 16, row += 16) {
                row[0] = display_half[px[0]]; row[1] = display_half[px[1]]; row[2] = display_half[px[2]]; row[3] = 255;
                row[4] = display_half[px[4]]; row[5] = display_half[px[5]]; row[6] = display_half[px[6]]; row[7] = 255;
                row[8] = display_half[px[8]]; row[9] = display_half[px[9]]; row[10] = display_half[px[10]]; row[11] = 255;
                row[12] = display_half[px[12]]; row[13] = display_half[px[13]]; row[14] = display_half[px[14]]; row[15] = 255;
            }
            for (; x < w; x++, px += 4, row += 4) {
                row[0] = display_half[px[0]];
                row[1] = display_half[px[1]];
                row[2] = display_half[px[2]];
                row[3] = 255;
            }
        }
    }
    pthread_mutex_lock(&v->scanout_lock);
    v->presenting_index = -1;
    if (at != UINT32_MAX && v->cursor) {
        const int scale = 2;
        int x = (int)(at & 0xffff) - v->cursor_hot_x * scale;
        int y = (int)(at >> 16) - v->cursor_hot_y * scale;
        int x0 = x < 0 ? 0 : x, y0 = y < 0 ? 0 : y;
        int x1 = x + (int)v->cursor_w * scale, y1 = y + (int)v->cursor_h * scale;
        if (x1 > (int)w) x1 = (int)w;
        if (y1 > (int)h) y1 = (int)h;
        for (int py = y0; py < y1; py++) {
            const uint8_t *crow = v->cursor + (size_t)((py - y) / scale) * v->cursor_stride;
            uint8_t *drow = dst + (size_t)py * dst_stride + (size_t)x0 * 4;
            for (int px = x0; px < x1; px++, drow += 4) {
                const uint8_t *src = crow + (size_t)((px - x) / scale) * 4;
                uint32_t inv_a = 255u - src[3];
                drow[0] = (uint8_t)(src[2] + (drow[0] * inv_a + 127) / 255);
                drow[1] = (uint8_t)(src[1] + (drow[1] * inv_a + 127) / 255);
                drow[2] = (uint8_t)(src[0] + (drow[2] * inv_a + 127) / 255);
            }
        }
    }
    if (generation) *generation = out_gen;
    pthread_mutex_unlock(&v->scanout_lock);
    pthread_mutex_unlock(&active_vk_lock);
    return 0;
}
uint64_t hv_pvg_metal_gpu_frames(HvPvgMetal *m) {
    Side *s = (Side *)m;
    return s && s->kind == 1 && (s->vk->frame_ready >= 0 || s->vk->direct_generation) ? s->vk->swaps : 0;
}
/* The guest let a surface go: off the list, freed once no texture is made over it. */
static void unmap_locked(HvVulkan *v, uint32_t mapping) {
    drain_in_flight(v);
    bind_slot(v, v->cur_slot);
    Surf **pp = &v->surfaces;
    while (*pp) {
        Surf *s = *pp;
        if (s->mapping == mapping) {
            *pp = s->next;
            s->unmapped = 1;
            v->surfaces_unmapped++;
            if (s->refs <= 0) surf_free(v, s);
        } else pp = &s->next;
    }
    if (!v->recording) dig(v);
}

void hv_pvg_metal_unmap(HvPvgMetal *m, uint32_t mapping) {
    Side *side = (Side *)m;
    if (side && side->kind == 1) queue_gpu_work((GpuWork){.vk = side->vk, .mapping = mapping});
}
void hv_pvg_metal_cursor_moved(HvPvgMetal *m) { (void)m; }
void hv_pvg_metal_set_layer(HvPvgMetal *m, void *layer) { (void)m, (void)layer; }
void hv_pvg_metal_quiesce(HvPvgMetal *m) {
    Side *side = (Side *)m;
    if (side && side->kind == 1 && gpu_queue) dispatch_sync_f(gpu_queue, NULL, gpu_queue_barrier);
}
size_t hv_pvg_metal_display_state(HvPvgMetal *m, void *out, size_t cap) { (void)m, (void)out, (void)cap; return 0; }
void hv_pvg_metal_set_display_state(HvPvgMetal *m, const void *in, size_t len) { (void)m, (void)in, (void)len; }

static pthread_once_t vk_probe_once = PTHREAD_ONCE_INIT;
static int vk_probe_ok;
static char vk_probe_desc[192];

static void run_vk_probe(void) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "Trilith", .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ii, NULL, &inst) != VK_SUCCESS || !inst) {
        snprintf(vk_probe_desc, sizeof vk_probe_desc, "no Vulkan instance");
        return;
    }
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceProperties props;
    if (pick_vulkan_gpu(inst, &phys, &qfam, &props) != 0) {
        snprintf(vk_probe_desc, sizeof vk_probe_desc, "no Vulkan 1.3 GPU");
        vkDestroyInstance(inst, NULL);
        return;
    }
    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 have = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f13};
    vkGetPhysicalDeviceFeatures2(phys, &have);
    if (!f13.dynamicRendering) {
        snprintf(vk_probe_desc, sizeof vk_probe_desc, "%s lacks dynamicRendering", props.deviceName);
        vkDestroyInstance(inst, NULL);
        return;
    }
    vk_probe_ok = 1;
    snprintf(vk_probe_desc, sizeof vk_probe_desc, "%s · Vulkan %u.%u", props.deviceName,
             VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion));
    vkDestroyInstance(inst, NULL);
}

int hv_pvg_vulkan_probe(char *out, size_t cap) {
    pthread_once(&vk_probe_once, run_vk_probe);
    if (out && cap) snprintf(out, cap, "%s", vk_probe_desc);
    return vk_probe_ok;
}

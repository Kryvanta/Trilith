#include "reims_gfx.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The transport of QEMU's reims-graphics-pci, cut down: BAR 0 the registers (the library's) with the MSI-X table
   and PBA (ours), BAR 2 the library's region as guest memory, BAR 4 the doorbell pages. No Shared pool, no guest
   RAM map (the balloon may discard RAM), no window: the display is headless at the given mode, read back for the
   app (hv_reims_gfx_frame). The library's types are declared here only as far as they are used: each struct
   carries its size, and the library reads nothing past it (reims_vgpu.h). */

typedef struct RvgGraphicsDevice RvgGraphicsDevice;

typedef struct { uint16_t x, y; } RvgCoord;

typedef struct RvgCursorGlyph {
    uint32_t struct_size, width, height;
    RvgCoord hot_spot;
    const uint8_t *rgba; /* straight alpha, width * 4 bytes a row */
    size_t rgba_length;
} RvgCursorGlyph;

typedef struct {
    uint32_t struct_size;
    void *ctx;
    void (*destroy)(void *ctx);
    void (*raise_interrupt)(void *ctx, uint32_t vector);
    void (*cursor_glyph)(void *ctx, const RvgCursorGlyph *glyph);
    void (*cursor_show)(void *ctx, uint8_t show);
    void (*cursor_move)(void *ctx); /* the table's first version ends here */
} RvgCallbacks;


typedef struct {
    uint32_t struct_size;
    const RvgCallbacks *callbacks;
    const void *window, *memory_map, *memory_files;
    uint32_t guest_arch, doorbell_pages, display_count;
    const void *display_windows;
    uint64_t pool_physical_address, pool_physical_length;
    uint32_t pool_host_memory;
    uint16_t headless_mode_width, headless_mode_height;
} RvgConfig;

enum {
    RVG_VENDOR = 0x1234, RVG_DEVICE = 0x5247, RVG_CLASS = 0x0380,
    BAR_REGS = 0, BAR_REGION = 2, BAR_DOORBELLS = 4,
    REGS_SIZE = 4096, MSIX_OFFSET = 2048, PBA_OFFSET = MSIX_OFFSET + 0x400,
    DOORBELLS_SIZE = 4 << 20, GUEST_ARCH_ARM64 = 1,
};

struct HvReimsGfx {
    HvPciDev pci;
    HvMachine *m;
    void *lib;
    RvgGraphicsDevice *dev;
    RvgCallbacks callbacks;
    uint8_t *region;
    uint64_t region_size;
    HvRam *region_ram; /* the region as guest RAM once the guest placed BAR 2 */
    uint32_t (*create)(const RvgConfig *, RvgGraphicsDevice **);
    void (*release)(RvgGraphicsDevice *);
    const char *(*status_message)(uint32_t);
    void *(*device_region)(const RvgGraphicsDevice *, uint64_t *);
    uint32_t (*mmio_read)(RvgGraphicsDevice *, uint64_t);
    void (*mmio_write)(RvgGraphicsDevice *, uint64_t, uint32_t);
    void (*doorbell_write)(RvgGraphicsDevice *, uint64_t, uint32_t);
    uint32_t (*read_display)(RvgGraphicsDevice *, uint8_t *, size_t, uint32_t *, uint32_t *);
    RvgCoord (*cursor_position)(const RvgGraphicsDevice *);
    pthread_mutex_t frame_mu;
    uint8_t *frame;
    size_t frame_cap;
    uint32_t frame_w, frame_h;
    uint64_t frame_gen;
    double frame_at;
    /* The hardware cursor, which a headless read-back leaves out: drawn over each frame (under frame_mu). */
    uint8_t *cursor; /* straight-alpha RGBA */
    uint32_t cursor_w, cursor_h, cursor_hot_x, cursor_hot_y;
    int cursor_shown;
    int released; /* the machine is going: interrupts the library still raises go nowhere */
};

static void raise_interrupt(void *ctx, uint32_t vector) {
    HvReimsGfx *g = ctx;
    if (!__atomic_load_n(&g->released, __ATOMIC_ACQUIRE)) hv_pci_msix_notify(&g->pci, (int)vector);
}

static void cursor_glyph(void *ctx, const RvgCursorGlyph *glyph) {
    HvReimsGfx *g = ctx;
    size_t need = (size_t)glyph->width * glyph->height * 4;
    uint8_t *c = need && glyph->rgba_length >= need ? malloc(need) : NULL;
    if (c) memcpy(c, glyph->rgba, need);
    pthread_mutex_lock(&g->frame_mu);
    free(g->cursor);
    g->cursor = c;
    g->cursor_w = c ? glyph->width : 0, g->cursor_h = c ? glyph->height : 0;
    g->cursor_hot_x = glyph->hot_spot.x, g->cursor_hot_y = glyph->hot_spot.y;
    pthread_mutex_unlock(&g->frame_mu);
}

static void cursor_show(void *ctx, uint8_t show) {
    HvReimsGfx *g = ctx;
    pthread_mutex_lock(&g->frame_mu);
    g->cursor_shown = show;
    pthread_mutex_unlock(&g->frame_mu);
}

static void cursor_move(void *ctx) { (void)ctx; /* read at each frame */ }

/* Blend the cursor (straight-alpha RGBA) into the BGRA frame at the guest's hot spot. */
static void draw_cursor(HvReimsGfx *g) {
    if (!g->cursor_shown || !g->cursor) return;
    RvgCoord at = g->cursor_position(g->dev);
    int ox = (int)at.x - (int)g->cursor_hot_x, oy = (int)at.y - (int)g->cursor_hot_y;
    for (uint32_t y = 0; y < g->cursor_h; y++) {
        int fy = oy + (int)y;
        if (fy < 0 || fy >= (int)g->frame_h) continue;
        for (uint32_t x = 0; x < g->cursor_w; x++) {
            int fx = ox + (int)x;
            if (fx < 0 || fx >= (int)g->frame_w) continue;
            const uint8_t *s = g->cursor + ((size_t)y * g->cursor_w + x) * 4;
            uint8_t *d = g->frame + ((size_t)fy * g->frame_w + fx) * 4;
            unsigned a = s[3];
            if (!a) continue;
            d[0] = (uint8_t)((s[2] * a + d[0] * (255 - a)) / 255);
            d[1] = (uint8_t)((s[1] * a + d[1] * (255 - a)) / 255);
            d[2] = (uint8_t)((s[0] * a + d[2] * (255 - a)) / 255);
        }
    }
}

/* After the library's threads' last callback, which may come after the release returned. */
static void destroyed(void *ctx) {
    HvReimsGfx *g = ctx;
    free(g->frame);
    free(g->cursor);
    free(g);
}

static uint64_t bar_read(HvPciDev *d, int bar, uint64_t off, unsigned size) {
    HvReimsGfx *g = d->opaque;
    uint64_t v = 0;
    if (hv_pci_msix_read(d, bar, off, size, &v)) return v;
    if (bar == BAR_REGS && off < MSIX_OFFSET) {
        v = g->mmio_read(g->dev, off & ~3ull) >> ((off & 3) * 8);
        if (size == 8) v |= (uint64_t)g->mmio_read(g->dev, (off & ~3ull) + 4) << 32;
        return v;
    }
    if (bar == BAR_REGION && off + size <= g->region_size) memcpy(&v, g->region + off, size); /* before BAR 2 is RAM */
    return v; /* the doorbell pages read 0 */
}

static void bar_write(HvPciDev *d, int bar, uint64_t off, uint64_t v, unsigned size) {
    HvReimsGfx *g = d->opaque;
    if (hv_pci_msix_write(d, bar, off, v, size)) return;
    if (bar == BAR_REGS && off < MSIX_OFFSET && size >= 4) {
        g->mmio_write(g->dev, off, (uint32_t)v);
        if (size == 8) g->mmio_write(g->dev, off + 4, (uint32_t)(v >> 32));
    } else if (bar == BAR_DOORBELLS && size >= 4) {
        g->doorbell_write(g->dev, off, (uint32_t)v);
    } else if (bar == BAR_REGION && off + size <= g->region_size) {
        memcpy(g->region + off, &v, size);
    }
}

/* BAR 2 placed (or moved) with memory decoding on: the region becomes guest RAM there, so the guest's accesses
   run at memory speed rather than through the window. */
static void config_written(HvPciDev *d) {
    HvReimsGfx *g = d->opaque;
    HvPcie *p = d->bus;
    uint64_t base = hv_pci_bar_addr(d, BAR_REGION);
    uint16_t cmd;
    memcpy(&cmd, d->config + 0x04, 2);
    if (!(cmd & 0x2) || !base || base < p->mmio_base || base + g->region_size > p->mmio_base + p->mmio_size) return;
    if (!g->region_ram) {
        if (hv_machine_add_ram(g->m, base, g->region_size, g->region, 0) != 0) {
            fprintf(stderr, "trilithvm: reims-graphics: no room to map BAR 2 as RAM; it stays slow\n");
            d->config_written = NULL;
            return;
        }
        g->region_ram = &g->m->ram[g->m->nram - 1];
        fprintf(stderr, "trilithvm: reims-graphics: BAR 2 (%llu MiB) at %llx\n", (unsigned long long)(g->region_size >> 20),
                (unsigned long long)base);
    } else if (g->region_ram->pa != base) {
        /* shortcut: a moved BAR keeps its host pages, so the CPUs' TLBs (VA to host) stay right; only translations the
           guest made through the old address would be stale, and it remaps after a move. Revisit if a guest moves it live. */
        fprintf(stderr, "trilithvm: reims-graphics: BAR 2 moved %llx -> %llx\n", (unsigned long long)g->region_ram->pa,
                (unsigned long long)base);
        g->region_ram->pa = base;
    }
}

static void *sym(HvReimsGfx *g, const char *name, int *missing) {
    void *f = dlsym(g->lib, name);
    if (!f) {
        fprintf(stderr, "trilithvm: reims-graphics: the library has no %s\n", name);
        *missing = 1;
    }
    return f;
}

HvReimsGfx *hv_reims_gfx_create(HvMachine *m, HvPcie *bus, const char *lib_path, uint16_t width, uint16_t height) {
    void *lib = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "trilithvm: reims-graphics: %s\n", dlerror());
        return NULL;
    }
    HvReimsGfx *g = calloc(1, sizeof *g);
    if (!g) {
        dlclose(lib);
        return NULL;
    }
    g->m = m;
    g->lib = lib;
    pthread_mutex_init(&g->frame_mu, NULL); /* before create: the cursor callbacks take it */
    int missing = 0;
    g->create = sym(g, "rvg_graphics_device_create", &missing);
    g->release = sym(g, "rvg_graphics_device_release", &missing);
    g->status_message = sym(g, "rvg_status_message", &missing);
    g->device_region = sym(g, "rvg_graphics_device_region", &missing);
    g->mmio_read = sym(g, "rvg_graphics_device_mmio_read", &missing);
    g->mmio_write = sym(g, "rvg_graphics_device_mmio_write_taking", &missing);
    g->doorbell_write = sym(g, "rvg_graphics_device_doorbell_write", &missing);
    g->read_display = sym(g, "rvg_graphics_device_read_display", &missing);
    g->cursor_position = sym(g, "rvg_graphics_device_cursor_position", &missing);
    if (missing) goto fail;

    g->callbacks = (RvgCallbacks){.struct_size = sizeof g->callbacks, .ctx = g, .destroy = destroyed,
                                 .raise_interrupt = raise_interrupt, .cursor_glyph = cursor_glyph,
                                 .cursor_show = cursor_show, .cursor_move = cursor_move};
    RvgConfig config = {
        .struct_size = sizeof config,
        .callbacks = &g->callbacks,
        .guest_arch = GUEST_ARCH_ARM64,
        .doorbell_pages = 1,
        .display_count = 1,
        .headless_mode_width = width,
        .headless_mode_height = height,
    };
    uint32_t st = g->create(&config, &g->dev);
    if (st != 0) {
        /* A refusal after the config was read runs destroy, which freed g. */
        fprintf(stderr, "trilithvm: reims-graphics: the device was refused: %s\n", g->status_message(st));
        return NULL;
    }
    g->region = g->device_region(g->dev, &g->region_size);

    HvPciDev *d = &g->pci;
    hv_pci_init(d, RVG_VENDOR, RVG_DEVICE, (uint32_t)RVG_CLASS << 16, 0x1af4, 0x1100);
    d->config[0x3d] = 0; /* no INTx: the guest's driver takes MSI-X alone */
    hv_pci_add_bar(d, BAR_REGS, REGS_SIZE, 0);
    hv_pci_add_bar(d, BAR_REGION, g->region_size, 1);
    d->config[0x10 + BAR_REGION * 4] |= 0x8; /* prefetchable */
    hv_pci_add_bar(d, BAR_DOORBELLS, DOORBELLS_SIZE, 0);
    d->config[0x34] = 0x40;
    hv_pci_add_msix(d, 0x40, 0, BAR_REGS, MSIX_OFFSET, PBA_OFFSET, 1);
    d->opaque = g;
    d->bar_read = bar_read;
    d->bar_write = bar_write;
    d->self_locked = 1; /* the library locks for itself; a STATUS reset waits for the GPU and must not hold every device */
    d->config_written = config_written;
    if (hv_pcie_attach(bus, d) < 0) {
        fprintf(stderr, "trilithvm: reims-graphics: no free PCI slot\n");
        g->released = 1;
        g->release(g->dev); /* frees g (destroyed) */
        return NULL;
    }
    fprintf(stderr, "trilithvm: reims-graphics: slot %d, %ux%u, region %llu MiB\n", d->slot, width, height,
            (unsigned long long)(g->region_size >> 20));
    return g;
fail:
    dlclose(lib);
    free(g);
    return NULL;
}

int hv_reims_gfx_frame(HvReimsGfx *g, const uint8_t **pixels, uint32_t *width, uint32_t *height, uint64_t *generation) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double now = ts.tv_sec + ts.tv_nsec * 1e-9;
    pthread_mutex_lock(&g->frame_mu);
    if (!g->frame || now - g->frame_at >= 0.016) {
        uint32_t w = 0, h = 0;
        g->read_display(g->dev, NULL, 0, &w, &h);
        size_t need = (size_t)w * h * 4;
        if (need > g->frame_cap) {
            uint8_t *f = realloc(g->frame, need);
            if (f) g->frame = f, g->frame_cap = need;
        }
        if (need && need <= g->frame_cap && g->read_display(g->dev, g->frame, g->frame_cap, &w, &h) == 0) {
            g->frame_w = w, g->frame_h = h;
            draw_cursor(g);
            g->frame_gen++;
        }
        g->frame_at = now;
    }
    int ok = g->frame_gen != 0;
    if (ok) *pixels = g->frame, *width = g->frame_w, *height = g->frame_h, *generation = g->frame_gen;
    pthread_mutex_unlock(&g->frame_mu);
    return ok ? 0 : -1;
}

void hv_reims_gfx_free(HvReimsGfx *g) {
    if (!g) return;
    __atomic_store_n(&g->released, 1, __ATOMIC_RELEASE);
    /* g goes in destroyed; the library stays loaded, as its threads end after the release returns (reims_vgpu.h). */
    g->release(g->dev);
}

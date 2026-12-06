/* Trilith: the GPU side of devices/pvg_lite.c as a recorder, the first step of milestone 5.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * The command layout follows the engine's devices/pvg_metal.m.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * With TRILITH_PVG_RECORD=DIR set, this stands in for the Metal replay: every command the guest's GPU driver
 * sends is decoded as pvg_metal.m decodes it, nothing is drawn, and each command is completed at once, so
 * the guest runs on as with the stub. What it keeps, to plan the Vulkan replay on real data:
 *   DIR/lib-HASH.metallib    each shader library macOS sends (AIR), once
 *   DIR/pipe-TAG-HASH.bin    each serialized pipeline / sampler / depth-stencil description, once
 *   DIR/surf-ID.ppm          a surface (IOSurface) as its pixels are in guest memory: those the swaps show, every
 *                            few seconds, and those textures are made over, once (TRILITH_PVG_SURFACES=0: none)
 *   DIR/objects.txt          task, ref, kind and (for libraries and descriptions) the file it was kept in
 *   DIR/summary.txt          object kinds, serialized tags, encoder types, render/compute/blit tags, swaps
 * android/pvg_vulkan.c owns hv_pvg_metal_* and hands work here when recording is asked for.
 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "pvg_lite.h"
#include "pvg_record.h"

enum { OBJ_BUFFER = 1, OBJ_TEXTURE = 2, OBJ_FUNCTION = 6, OBJ_SERIALIZED = 7, OBJ_LINEAR_TEXTURE = 8, OBJ_MAPPED_TEXTURE = 0xb };
enum { MAX_TASKS = 512, MAX_SEEN = 1 << 16, TAGS = 1024 };

typedef struct Recorder Recorder;
struct Recorder {
    HvPvgLite *lite;
    char dir[512];
    pthread_mutex_t mu;
    uint64_t seen[MAX_SEEN]; /* hashes of what was written, open addressing */
    uint32_t walked_at[MAX_TASKS];
    uint64_t obj_kinds[32], serialized_tags[256], enc_types[8], tags[3][TAGS], ops[256];
    uint64_t execs, swaps, libs, pipes, cmd_bufs, unreadable, objects;
    time_t started, last_summary, last_shot;
};

static uint64_t fnv(const void *p, size_t n) {
    const uint8_t *b = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h ? h : 1;
}

/* 1 the first time this hash is seen. */
static int first_time(Recorder *m, uint64_t h) {
    for (uint32_t i = (uint32_t)h & (MAX_SEEN - 1), n = 0; n < MAX_SEEN; i = (i + 1) & (MAX_SEEN - 1), n++) {
        if (m->seen[i] == h) return 0;
        if (!m->seen[i]) {
            m->seen[i] = h;
            return 1;
        }
    }
    return 0;
}

static void keep(Recorder *m, const char *name, const void *data, size_t n) {
    char path[700];
    snprintf(path, sizeof path, "%s/%s", m->dir, name);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    ssize_t w = write(fd, data, n);
    (void)w;
    close(fd);
}

/* ---- Surfaces: linear pixels in guest memory (macOS 15's description: u32 page list at 0, fourcc at 4,
   u64 allocation, width, height, row at 0x18..0x30, first byte at 0x60; the list is a u32 per 16 KB page,
   physical address >> 12 with bit 0 meaning present). ---- */
static float half_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 0x3ff, f;
    if (!e) f = m ? (s | ((m << 13) + (113u << 23))) : s; /* denormals: close enough for a picture */
    else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float v;
    memcpy(&v, &f, 4);
    return v;
}

int pvg_dump_surface(HvPvgLite *lite, const char *dir, uint64_t mapping, const char *name) {
    const uint8_t *desc = hv_pvg_lite_surface(lite, (uint32_t)mapping);
    if (!desc) return -1;
    uint32_t list, fourcc, first;
    uint64_t alloc, w, h, row;
    memcpy(&list, desc, 4), memcpy(&fourcc, desc + 4, 4), memcpy(&alloc, desc + 0x18, 8), memcpy(&w, desc + 0x20, 8);
    memcpy(&h, desc + 0x28, 8), memcpy(&row, desc + 0x30, 8), memcpy(&first, desc + 0x60, 4);
    int half = fourcc == 0x52476841 /* 'RGhA' */, bgra = fourcc == 0x42475241 /* 'BGRA' */;
    if (!(list & 1) || !w || !h || w > 8192 || h > 8192 || (!half && !bgra)) return -1;
    uint64_t length = (alloc + first + 0x3fff) & ~0x3fffull, n = length >> 14;
    const uint32_t *pages = hv_pvg_lite_phys(lite, (uint64_t)(list & ~1u) << 12, n * 4);
    if (!pages) return -1;
    char path[700];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "P6\n%llu %llu\n255\n", (unsigned long long)w, (unsigned long long)h);
    uint8_t *line = malloc(w * 3);
    for (uint64_t y = 0; y < h && line; y++) {
        for (uint64_t x = 0; x < w; x++) {
            uint64_t at = first + y * row + x * (half ? 8 : 4);
            uint32_t pg = pages[at >> 14];
            const uint8_t *px = (pg & 1) ? hv_pvg_lite_phys(lite, ((uint64_t)(pg & ~1u) << 12) + (at & 0x3fff), half ? 8 : 4) : NULL;
            uint8_t *o = line + x * 3;
            if (!px) { o[0] = o[1] = o[2] = 0; continue; }
            if (bgra) o[0] = px[2], o[1] = px[1], o[2] = px[0];
            else
                for (int c = 0; c < 3; c++) {
                    uint16_t hv;
                    memcpy(&hv, px + 2 * c, 2);
                    float v = half_to_float(hv);
                    v = v < 0 ? 0 : v > 1 ? 1 : v;
                    o[c] = (uint8_t)(v * 255 + 0.5f);
                }
        }
        fwrite(line, 1, w * 3, f);
    }
    free(line);
    fclose(f);
    return 0;
}

static int surfaces_on(void) {
    const char *e = getenv("TRILITH_PVG_SURFACES");
    return !e || *e != '0';
}

/* One object of a task: a library or a serialized description is kept the first time it is seen. */
static void index_line(Recorder *m, uint32_t task, uint32_t ref, uint32_t type, const char *file) {
    char path[700];
    snprintf(path, sizeof path, "%s/objects.txt", m->dir);
    FILE *f = fopen(path, "a");
    if (!f) return;
    fprintf(f, "%u %u %u %s\n", task, ref, type, file ? file : "-");
    fclose(f);
}

static void note_object(Recorder *m, uint32_t task, uint32_t ref, const uint32_t e[3]) {
    uint32_t type = e[0] & 0xff, size = e[0] >> 8;
    uint64_t at = (uint64_t)e[2] << 32 | e[1];
    if (!first_time(m, fnv(e, 12) ^ ((uint64_t)task << 48) ^ ((uint64_t)ref << 32))) return;
    char file[64] = "";
    m->objects++;
    m->obj_kinds[type < 32 ? type : 31]++;
    if (type == OBJ_FUNCTION) {
        struct __attribute__((packed)) { uint64_t off; uint32_t len, tag, size; } h;
        if (hv_pvg_lite_task_read(m->lite, task, at, &h, sizeof h) || !h.len || h.len > (64u << 20)) return;
        uint8_t *lib = malloc(h.len);
        if (lib && !hv_pvg_lite_task_read(m->lite, task, h.off, lib, h.len)) {
            uint64_t hash = fnv(lib, h.len);
            snprintf(file, sizeof file, "lib-%016llx.metallib", (unsigned long long)hash);
            if (first_time(m, hash)) {
                keep(m, file, lib, h.len);
                m->libs++;
            }
        }
        free(lib);
    } else if (type == OBJ_MAPPED_TEXTURE && surfaces_on()) {
        uint64_t mapping;
        if (!hv_pvg_lite_task_read(m->lite, task, at, &mapping, 8) && first_time(m, 0x5355524600000000ull ^ mapping)) {
            char name[64];
            snprintf(name, sizeof name, "surf-%llu.ppm", (unsigned long long)mapping);
            pvg_dump_surface(m->lite, m->dir, mapping, name);
            snprintf(file, sizeof file, "%s", name);
        }
    } else if (type == OBJ_SERIALIZED && size >= 8 && size <= (16u << 20)) {
        uint8_t *all = malloc(size);
        if (all && !hv_pvg_lite_task_read(m->lite, task, at, all, size)) {
            uint32_t tag;
            memcpy(&tag, all, 4);
            m->serialized_tags[tag < 256 ? tag : 255]++;
            uint64_t hash = fnv(all, size);
            snprintf(file, sizeof file, "pipe-%02x-%016llx.bin", tag & 0xff, (unsigned long long)hash);
            if (first_time(m, hash)) {
                keep(m, file, all, size);
                m->pipes++;
            }
        }
        free(all);
    }
    index_line(m, task, ref, type, file[0] ? file : NULL);
}

/* Every object a task has (its list is a table of 12-byte entries): pipelines name their functions inside
   Apple's serialized format, so the libraries are found here rather than through the resources of an exec. */
static void walk_task(Recorder *m, uint32_t task) {
    uint64_t list = hv_pvg_lite_task_objects(m->lite, task);
    if (!list) return;
    for (uint32_t ref = 1, empty = 0; ref < 65536 && empty < 256; ref++) {
        uint32_t e[3];
        if (hv_pvg_lite_task_read(m->lite, task, list + (uint64_t)ref * 12, e, 12)) break;
        if (!(e[0] & 0xff)) {
            empty++;
            continue;
        }
        empty = 0;
        note_object(m, task, ref, e);
    }
}

/* One command buffer: its segments, each an encoder of a type, holding {tag, size} records. */
static void read_command_buffer(Recorder *m, uint32_t task, uint64_t off, uint64_t blen) {
    if (blen < 8 || blen > (64u << 20)) return;
    uint8_t *copy = malloc(blen);
    if (!copy) return;
    if (hv_pvg_lite_task_read(m->lite, task, off, copy, (uint32_t)blen)) {
        m->unreadable++;
        free(copy);
        return;
    }
    m->cmd_bufs++;
    const uint8_t *p = copy, *end = p + blen;
    uint32_t seglen, info;
    memcpy(&seglen, p, 4), memcpy(&info, p + 4, 4);
    p += 8;
    if ((info & 0xff) == 5) { /* protection options, then the real header */
        p += 8;
        if (p + 8 <= end) {
            memcpy(&seglen, p, 4), memcpy(&info, p + 4, 4);
            p += 8;
        }
    }
    uint32_t type = info & 0xff;
    m->enc_types[type < 8 ? type : 7]++;
    if (p + seglen < end) end = p + seglen;
    while (p + 8 <= end) {
        uint32_t tag, size;
        memcpy(&tag, p, 4), memcpy(&size, p + 4, 4);
        if (size < 8 || p + size > end) break;
        if (type <= 2) m->tags[type][tag < TAGS ? tag : TAGS - 1]++;
        p += size;
    }
    free(copy);
}

static void exec(Recorder *m, const uint32_t *a, uint32_t len) {
    uint32_t task = a[0], nres = a[1], nbuf = a[2];
    if (12 + nres * 8ull + nbuf * 16ull > len || task >= MAX_TASKS) return;
    m->execs++;
    if (!m->walked_at[task] || m->execs - m->walked_at[task] > 500) {
        walk_task(m, task);
        m->walked_at[task] = (uint32_t)m->execs;
    }
    const uint8_t *bufs = (const uint8_t *)(a + 3 + nres * 2);
    for (uint32_t b = 0; b < nbuf; b++) {
        uint64_t off, blen;
        memcpy(&off, bufs + b * 16, 8);
        memcpy(&blen, bufs + b * 16 + 8, 8);
        read_command_buffer(m, task, off, blen);
    }
}

static void summary(Recorder *m) {
    char path[700];
    snprintf(path, sizeof path, "%s/summary.txt", m->dir);
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "after %lds: %llu execs, %llu command buffers (%llu unreadable), %llu swaps\n", (long)(time(NULL) - m->started),
            (unsigned long long)m->execs, (unsigned long long)m->cmd_bufs, (unsigned long long)m->unreadable,
            (unsigned long long)m->swaps);
    fprintf(f, "objects %llu; libraries kept %llu, serialized descriptions kept %llu\n", (unsigned long long)m->objects,
            (unsigned long long)m->libs, (unsigned long long)m->pipes);
    fprintf(f, "object kinds:");
    for (int i = 0; i < 32; i++) if (m->obj_kinds[i]) fprintf(f, " %d:%llu", i, (unsigned long long)m->obj_kinds[i]);
    fprintf(f, "\nserialized tags:");
    for (int i = 0; i < 256; i++) if (m->serialized_tags[i]) fprintf(f, " 0x%x:%llu", i, (unsigned long long)m->serialized_tags[i]);
    fprintf(f, "\ncommand ops:");
    for (int i = 0; i < 256; i++) if (m->ops[i]) fprintf(f, " 0x%x:%llu", i, (unsigned long long)m->ops[i]);
    fprintf(f, "\nencoder types (0 render, 1 compute, 2 blit, 4 info):");
    for (int i = 0; i < 8; i++) if (m->enc_types[i]) fprintf(f, " %d:%llu", i, (unsigned long long)m->enc_types[i]);
    static const char *names[3] = {"render", "compute", "blit"};
    for (int t = 0; t < 3; t++) {
        fprintf(f, "\n%s tags:", names[t]);
        for (int i = 0; i < TAGS; i++) if (m->tags[t][i]) fprintf(f, " %d:%llu", i, (unsigned long long)m->tags[t][i]);
    }
    fprintf(f, "\n");
    fclose(f);
}

Recorder *pvg_record_create(HvPvgLite *lite) {
    const char *dir = getenv("TRILITH_PVG_RECORD");
    if (!dir || !*dir) return NULL;
    Recorder *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->lite = lite;
    snprintf(m->dir, sizeof m->dir, "%s", dir);
    mkdir(m->dir, 0755);
    pthread_mutex_init(&m->mu, NULL);
    m->started = time(NULL);
    fprintf(stderr, "trilith: pvg recorder: keeping the guest's GPU objects in %s\n", m->dir);
    return m;
}

void pvg_record_destroy(Recorder *m) {
    if (!m) return;
    summary(m);
    fprintf(stderr, "trilith: pvg recorder: %llu execs, %llu swaps, %llu libraries, %llu descriptions\n", (unsigned long long)m->execs,
            (unsigned long long)m->swaps, (unsigned long long)m->libs, (unsigned long long)m->pipes);
    pthread_mutex_destroy(&m->mu);
    free(m);
}

void pvg_record_submit(Recorder *m, HvPvgLite *lite, uint32_t ch, uint32_t *cmd, uint32_t len) {
    uint32_t op = cmd[0] & 0xffff, skip = (cmd[0] >> 16) * 8;
    const uint32_t *args = (const uint32_t *)((const uint8_t *)cmd + 12 + skip);
    uint32_t n = len > 12 + skip ? len - 12 - skip : 0;
    pthread_mutex_lock(&m->mu);
    m->ops[op & 0xff]++;
    if ((op == 0x43 || op == 0x45) && n >= 12) {
        exec(m, args, n);
    } else if (op == 0x37 || op == 0x25 || op == 0x28 || op == 0x35 || op == 0x3e || op == 0x34 || op == 0x3f || op == 0x20) {
        /* macOS 13's exec shape, object release, synchronize/invalidate, purgeable, task gone: nothing to record */
    } else {
        hv_pvg_lite_command(lite, cmd, len); /* the display: scan-out page, ack, swap */
        if (op == 8) {
            m->swaps++;
            uint64_t shown = (uint64_t)args[3] << 32 | args[2];
            time_t t = time(NULL);
            if (surfaces_on() && n >= 16 && t - m->last_shot >= 5) { /* what the screen shows now, in guest memory */
                m->last_shot = t;
                char name[64];
                snprintf(name, sizeof name, "screen-%04ld.ppm", (long)(t - m->started));
                if (!pvg_dump_surface(m->lite, m->dir, shown, name)) fprintf(stderr, "trilith: pvg recorder: screen at %lds is surface %llu\n", (long)(t - m->started), (unsigned long long)shown);
            }
        }
    }
    time_t now = time(NULL);
    if (now - m->last_summary >= 10) {
        m->last_summary = now;
        summary(m);
    }
    pthread_mutex_unlock(&m->mu);
    hv_pvg_lite_complete(lite, ch, cmd[2]); /* nothing was drawn: done at once */
    free(cmd);
}


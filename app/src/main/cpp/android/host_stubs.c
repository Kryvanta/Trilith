/* Trilith: host services on Android - low-latency AAudio backend for virtio-snd.
 * Networking (virtio-net NAT + DNS) lives in android/android_net.c;
 * WebDAV shared folder and clipboard live in engine/host/share.c.
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#include <aaudio/AAudio.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "audio_mac.h"

/* Low-latency Android AAudio backend for AppleVirtIOSound (virtio-snd) */

typedef aaudio_result_t (*PFN_AAudio_createStreamBuilder)(AAudioStreamBuilder **builder);
typedef void (*PFN_AAudioStreamBuilder_setDirection)(AAudioStreamBuilder *builder, aaudio_direction_t direction);
typedef void (*PFN_AAudioStreamBuilder_setSharingMode)(AAudioStreamBuilder *builder, aaudio_sharing_mode_t mode);
typedef void (*PFN_AAudioStreamBuilder_setPerformanceMode)(AAudioStreamBuilder *builder, aaudio_performance_mode_t mode);
typedef void (*PFN_AAudioStreamBuilder_setUsage)(AAudioStreamBuilder *builder, aaudio_usage_t usage);
typedef void (*PFN_AAudioStreamBuilder_setContentType)(AAudioStreamBuilder *builder, aaudio_content_type_t type);
typedef void (*PFN_AAudioStreamBuilder_setSampleRate)(AAudioStreamBuilder *builder, int32_t sampleRate);
typedef void (*PFN_AAudioStreamBuilder_setChannelCount)(AAudioStreamBuilder *builder, int32_t channelCount);
typedef void (*PFN_AAudioStreamBuilder_setFormat)(AAudioStreamBuilder *builder, aaudio_format_t format);
typedef void (*PFN_AAudioStreamBuilder_setDataCallback)(AAudioStreamBuilder *builder, AAudioStream_dataCallback callback, void *userData);
typedef void (*PFN_AAudioStreamBuilder_setErrorCallback)(AAudioStreamBuilder *builder, AAudioStream_errorCallback callback, void *userData);
typedef aaudio_result_t (*PFN_AAudioStreamBuilder_openStream)(AAudioStreamBuilder *builder, AAudioStream **stream);
typedef aaudio_result_t (*PFN_AAudioStreamBuilder_delete)(AAudioStreamBuilder *builder);
typedef aaudio_result_t (*PFN_AAudioStream_requestStart)(AAudioStream *stream);
typedef aaudio_result_t (*PFN_AAudioStream_requestStop)(AAudioStream *stream);
typedef aaudio_result_t (*PFN_AAudioStream_close)(AAudioStream *stream);
typedef int32_t (*PFN_AAudioStream_getFramesPerBurst)(AAudioStream *stream);
typedef aaudio_result_t (*PFN_AAudioStream_setBufferSizeInFrames)(AAudioStream *stream, int32_t numFrames);

static struct {
    int loaded;
    PFN_AAudio_createStreamBuilder createBuilder;
    PFN_AAudioStreamBuilder_setDirection setDirection;
    PFN_AAudioStreamBuilder_setSharingMode setSharingMode;
    PFN_AAudioStreamBuilder_setPerformanceMode setPerformanceMode;
    PFN_AAudioStreamBuilder_setUsage setUsage;
    PFN_AAudioStreamBuilder_setContentType setContentType;
    PFN_AAudioStreamBuilder_setSampleRate setSampleRate;
    PFN_AAudioStreamBuilder_setChannelCount setChannelCount;
    PFN_AAudioStreamBuilder_setFormat setFormat;
    PFN_AAudioStreamBuilder_setDataCallback setDataCallback;
    PFN_AAudioStreamBuilder_setErrorCallback setErrorCallback;
    PFN_AAudioStreamBuilder_openStream openStream;
    PFN_AAudioStreamBuilder_delete deleteBuilder;
    PFN_AAudioStream_requestStart requestStart;
    PFN_AAudioStream_requestStop requestStop;
    PFN_AAudioStream_close closeStream;
    PFN_AAudioStream_getFramesPerBurst getFramesPerBurst;
    PFN_AAudioStream_setBufferSizeInFrames setBufferSizeInFrames;
} g_aa;

static pthread_once_t g_aa_once = PTHREAD_ONCE_INIT;

static void init_aaudio_syms(void) {
    void *lib = dlopen("libaaudio.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return;
#define LOAD_SYM(field, name) do { g_aa.field = (PFN_##name)dlsym(lib, #name); if (!g_aa.field) return; } while (0)
    LOAD_SYM(createBuilder, AAudio_createStreamBuilder);
    LOAD_SYM(setDirection, AAudioStreamBuilder_setDirection);
    LOAD_SYM(setSharingMode, AAudioStreamBuilder_setSharingMode);
    LOAD_SYM(setPerformanceMode, AAudioStreamBuilder_setPerformanceMode);
    LOAD_SYM(setUsage, AAudioStreamBuilder_setUsage);
    LOAD_SYM(setContentType, AAudioStreamBuilder_setContentType);
    LOAD_SYM(setSampleRate, AAudioStreamBuilder_setSampleRate);
    LOAD_SYM(setChannelCount, AAudioStreamBuilder_setChannelCount);
    LOAD_SYM(setFormat, AAudioStreamBuilder_setFormat);
    LOAD_SYM(setDataCallback, AAudioStreamBuilder_setDataCallback);
    LOAD_SYM(setErrorCallback, AAudioStreamBuilder_setErrorCallback);
    LOAD_SYM(openStream, AAudioStreamBuilder_openStream);
    LOAD_SYM(deleteBuilder, AAudioStreamBuilder_delete);
    LOAD_SYM(requestStart, AAudioStream_requestStart);
    LOAD_SYM(requestStop, AAudioStream_requestStop);
    LOAD_SYM(closeStream, AAudioStream_close);
    LOAD_SYM(getFramesPerBurst, AAudioStream_getFramesPerBurst);
    LOAD_SYM(setBufferSizeInFrames, AAudioStream_setBufferSizeInFrames);
#undef LOAD_SYM
    g_aa.loaded = 1;
}

static pthread_mutex_t g_audio_lock = PTHREAD_MUTEX_INITIALIZER;
static AAudioStream *g_stream;
static HvVirtioSnd *g_snd;
static _Atomic unsigned g_channels, g_format;
static unsigned g_rate;
static int g_running;

static int open_and_start_locked(HvVirtioSnd *d, unsigned channels, unsigned format, unsigned rate_hz);

static aaudio_data_callback_result_t aaudio_data_cb(AAudioStream *stream, void *userData, void *audioData, int32_t numFrames) {
    (void)stream;
    HvVirtioSnd *d = (HvVirtioSnd *)userData;
    if (!d || numFrames <= 0 || !audioData) return AAUDIO_CALLBACK_RESULT_CONTINUE;
    unsigned ch = atomic_load_explicit(&g_channels, memory_order_acquire);
    if (!ch) ch = 2;
    unsigned fmt = atomic_load_explicit(&g_format, memory_order_acquire);
    if (fmt == HV_VSND_FMT_S16) {
        hv_virtio_snd_pull(d, audioData, (uint32_t)numFrames * ch * 2u);
    } else if (fmt == HV_VSND_FMT_FLOAT) {
        hv_virtio_snd_pull(d, audioData, (uint32_t)numFrames * ch * 4u);
    } else if (fmt == HV_VSND_FMT_S32) {
        /* Convert signed 32-bit PCM in-place into normalized float [-1, 1] for API 29 compatibility. */
        int32_t *s32 = (int32_t *)audioData;
        float *f32 = (float *)audioData;
        size_t samples = (size_t)numFrames * ch;
        hv_virtio_snd_pull(d, s32, (uint32_t)(samples * 4u));
        const float scale = 1.0f / 2147483648.0f;
        size_t i = 0;
#ifdef __aarch64__
        for (; i + 4 <= samples; i += 4) {
            int32x4_t vi = vld1q_s32(s32 + i);
            vst1q_f32(f32 + i, vcvtq_n_f32_s32(vi, 31));
        }
#endif
        for (; i < samples; i++) f32[i] = (float)s32[i] * scale;
    } else {
        memset(audioData, 0, (size_t)numFrames * ch * 4u);
    }
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

static void *reopen_audio_thread(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_audio_lock);
    if (g_stream) {
        g_aa.closeStream(g_stream);
        g_stream = NULL;
    }
    unsigned ch = atomic_load_explicit(&g_channels, memory_order_relaxed);
    unsigned fmt = atomic_load_explicit(&g_format, memory_order_relaxed);
    if (g_snd && g_running && ch && g_rate) {
        open_and_start_locked(g_snd, ch, fmt, g_rate);
    }
    pthread_mutex_unlock(&g_audio_lock);
    return NULL;
}

static void aaudio_error_cb(AAudioStream *stream, void *userData, aaudio_result_t error) {
    (void)stream, (void)userData;
    if (error == AAUDIO_ERROR_DISCONNECTED) {
        /* Output route changed (e.g. external HDMI/USB-C display or Bluetooth headphones connected): reopen asynchronously. */
        pthread_t t;
        if (pthread_create(&t, NULL, reopen_audio_thread, NULL) == 0) pthread_detach(t);
    }
}

static int open_and_start_locked(HvVirtioSnd *d, unsigned channels, unsigned format, unsigned rate_hz) {
    AAudioStreamBuilder *b = NULL;
    if (g_aa.createBuilder(&b) != AAUDIO_OK || !b) return -1;
    aaudio_format_t afmt = (format == HV_VSND_FMT_S16) ? AAUDIO_FORMAT_PCM_I16 : AAUDIO_FORMAT_PCM_FLOAT;
    g_aa.setDirection(b, AAUDIO_DIRECTION_OUTPUT);
    g_aa.setSharingMode(b, AAUDIO_SHARING_MODE_SHARED);
    g_aa.setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    g_aa.setUsage(b, AAUDIO_USAGE_MEDIA);
    g_aa.setContentType(b, AAUDIO_CONTENT_TYPE_MUSIC);
    g_aa.setSampleRate(b, (int32_t)rate_hz);
    g_aa.setChannelCount(b, (int32_t)channels);
    g_aa.setFormat(b, afmt);
    g_aa.setDataCallback(b, aaudio_data_cb, d);
    g_aa.setErrorCallback(b, aaudio_error_cb, d);
    AAudioStream *s = NULL;
    aaudio_result_t r = g_aa.openStream(b, &s);
    g_aa.deleteBuilder(b);
    if (r != AAUDIO_OK || !s) {
        fprintf(stderr, "trilithvm: sound: AAudio open failed (%d) for %u ch, fmt %u, %u Hz\n", r, channels, format, rate_hz);
        return -1;
    }
    int32_t burst = g_aa.getFramesPerBurst(s);
    if (burst > 0) g_aa.setBufferSizeInFrames(s, burst * 4);
    atomic_store_explicit(&g_channels, channels, memory_order_release);
    atomic_store_explicit(&g_format, format, memory_order_release);
    g_rate = rate_hz;
    if (g_aa.requestStart(s) != AAUDIO_OK) {
        g_aa.closeStream(s);
        return -1;
    }
    g_stream = s;
    g_running = 1;
    fprintf(stderr, "trilithvm: sound: AAudio output started (%u ch, fmt %u, %u Hz)\n", channels, format, rate_hz);
    return 0;
}

static int android_audio_start(void *opaque, unsigned channels, unsigned format, unsigned rate_hz) {
    pthread_once(&g_aa_once, init_aaudio_syms);
    if (!g_aa.loaded || !channels || !rate_hz) return -1;
    HvVirtioSnd *d = (HvVirtioSnd *)opaque;
    pthread_mutex_lock(&g_audio_lock);
    g_snd = d;
    unsigned cur_ch = atomic_load_explicit(&g_channels, memory_order_relaxed);
    unsigned cur_fmt = atomic_load_explicit(&g_format, memory_order_relaxed);
    if (g_stream && (channels != cur_ch || format != cur_fmt || rate_hz != g_rate)) {
        g_aa.requestStop(g_stream);
        g_aa.closeStream(g_stream);
        g_stream = NULL;
        g_running = 0;
    }
    int rc = 0;
    if (!g_stream) {
        rc = open_and_start_locked(d, channels, format, rate_hz);
    } else if (!g_running) {
        if (g_aa.requestStart(g_stream) == AAUDIO_OK) g_running = 1;
        else rc = -1;
    }
    pthread_mutex_unlock(&g_audio_lock);
    return rc;
}

static void android_audio_stop(void *opaque) {
    (void)opaque;
    pthread_mutex_lock(&g_audio_lock);
    g_running = 0;
    if (g_stream && g_aa.loaded) g_aa.requestStop(g_stream);
    pthread_mutex_unlock(&g_audio_lock);
}

void hv_audio_attach(HvVirtioSnd *d) {
    if (!d) return;
    pthread_mutex_lock(&g_audio_lock);
    g_snd = d;
    pthread_mutex_unlock(&g_audio_lock);
    d->backend = (HvVirtioSndBackend){android_audio_start, android_audio_stop, d};
}

void hv_audio_detach(void) {
    pthread_mutex_lock(&g_audio_lock);
    g_running = 0;
    g_snd = NULL;
    if (g_stream && g_aa.loaded) {
        g_aa.requestStop(g_stream);
        g_aa.closeStream(g_stream);
        g_stream = NULL;
    }
    atomic_store_explicit(&g_channels, 0, memory_order_release);
    atomic_store_explicit(&g_format, 0, memory_order_release);
    g_rate = 0;
    pthread_mutex_unlock(&g_audio_lock);
}

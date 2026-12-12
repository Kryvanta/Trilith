/* Trilith JNI bridge and engine self-test (timer, JIT region, minimal HvMachine).
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#include <dlfcn.h>
#include <jni.h>
#include <sys/syscall.h>
#include <linux/memfd.h>
#include <unistd.h>

#include <android/bitmap.h>
#include <android/data_space.h>
#include <android/log.h>
#include <android/native_window_jni.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <stdarg.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "cpu_features.h"
#include "jit_region.h"
#include "machine.h"
#include "sysreg.h"

#define TAG "TrilithCore"

uint64_t trilith_counter_freq(void);
extern int trilith_jit_mode;
extern int trilith_commpage_type;

typedef struct {
    char buf[2048];
    size_t len;
    int failed;
} Report;

static void say(Report *r, int ok, const char *fmt, ...) {
    char line[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (!ok) r->failed = 1;
    __android_log_print(ok ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR, TAG, "%s", line);
    int n = snprintf(r->buf + r->len, sizeof r->buf - r->len, "%s %s\n", ok ? "[OK]" : "[FAIL]", line);
    if (n > 0 && r->len + (size_t)n < sizeof r->buf) r->len += (size_t)n;
}

static void probe_timer(Report *r) {
    uint64_t a = hv_counter();
    usleep(10000);
    uint64_t b = hv_counter();
    double ms = (double)(b - a) / 24000.0;
    say(r, ms > 5 && ms < 200, "host counter %.1f MHz, rescaled to 24 MHz: 10 ms slept read as %.1f ms",
        (double)trilith_counter_freq() / 1e6, ms);
    say(r, 1, "commpage stand-in at 0xfffffc000: guest counter reads %s",
        trilith_commpage_type == 1 ? "inline (CNTVCT_EL0)"
                                   : trilith_commpage_type == 0 ? "through the helper (rescaled)"
                                                                : "through the helper (fallback; commpage unmapped)");
}

static void probe_cpu(Report *r) {
    char missing[512];
    int n = trilith_cpu_missing(missing, sizeof missing);
    if (n) say(r, 0, "CPU lacks %d of the %d features the engine promises macOS: %s", n, trilith_cpu_checked(), missing);
    else say(r, 1, "CPU has all %d instruction features the engine promises macOS", trilith_cpu_checked());
}

/* Guest instructions are copied directly into translated blocks. Check before
   creating a machine, while all Android host code can run on baseline ARM64. */
static jstring guest_cpu_error(JNIEnv *env) {
    char missing[512];
    if (!trilith_cpu_missing(missing, sizeof missing)) return NULL;
    char error[640];
    snprintf(error, sizeof error, "This CPU lacks instructions required by the macOS guest: %s", missing);
    __android_log_print(ANDROID_LOG_WARN, TAG, "%s", error);
    return (*env)->NewStringUTF(env, error);
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_guestCpuError(JNIEnv *env, jclass cls) {
    (void)cls;
    return guest_cpu_error(env);
}

static void probe_jit(Report *r) {
    HvJitRegion region;
    if (hv_jit_region_open(&region, 1 << 20) != 0) {
        say(r, 0, "JIT region: no executable memory");
        return;
    }
    uint32_t *code = hv_jit_reserve(&region, 2);
    static const uint32_t body[2] = {0xd2800540, 0xd65f03c0}; /* mov x0, #42; ret */
    hv_jit_write(&region, code, body, sizeof body);
    hv_jit_finish(&region, code, 2);
    long got = ((long (*)(void))code)();
    say(r, got == 42, "JIT region (%s): a written block ran and returned %ld",
        trilith_jit_mode == 1 ? "memfd, RX + RW alias" : "anonymous RWX", got);
    hv_jit_region_close(&region);
}

static void probe_machine(Report *r) {
    HvMachine *m = calloc(1, sizeof *m);
    HvCpu *cpu = calloc(1, sizeof *cpu);
    if (!m || !cpu) {
        say(r, 0, "HvMachine: out of memory (%zu + %zu bytes)", sizeof *m, sizeof *cpu);
        free(m), free(cpu);
        return;
    }
    if (hv_machine_init(m, 16u << 20) != 0) {
        say(r, 0, "HvMachine: init failed");
        free(m), free(cpu);
        return;
    }
    const uint64_t ram_size = 64u << 20;
    void *ram = mmap(NULL, ram_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    int added = ram != MAP_FAILED && hv_machine_add_ram(m, 0x70000000ull, ram_size, ram, 0) == 0;
    hv_cpu_reset(cpu, m);
    say(r, added, "HvMachine: initialised with a 16 MB JIT cache, 64 MB of guest RAM and CPU 0 at EL%u (%zu KB of state)",
        cpu->el, (sizeof *m + sizeof *cpu) >> 10);
    uint32_t probe = 0x48656e67; /* "Heng" */
    uint32_t back = 0;
    int rw = added && hv_phys_write(m, 0x70001000ull, &probe, 4) == 0 && hv_phys_read(m, 0x70001000ull, &back, 4) == 0;
    say(r, rw && back == probe, "guest physical memory: wrote and read back %08x", back);
    hv_machine_free(m);
    if (ram != MAP_FAILED) munmap(ram, ram_size);
    free(m);
    free(cpu);
}

extern int hv_pvg_vulkan_probe(char *out, size_t cap);
extern int hv_pvg_air2spv_available(void);
extern int hv_pvg_vulkan_wait_frame(uint64_t previous_generation, int timeout_ms);
extern void hv_pvg_vulkan_wake_frame(void);
extern void hv_pvg_vulkan_trim_memory(int aggressive);

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_selfTest(JNIEnv *env, jclass cls) {
    (void)cls;
    Report r = {.len = 0};
    say(&r, 1, "Trilith engine for Android, page size %ld KB", sysconf(_SC_PAGESIZE) >> 10);
    probe_timer(&r);
    probe_cpu(&r);
    probe_jit(&r);
    probe_machine(&r);
    char gpu[192] = "";
    int gpu_ok = hv_pvg_vulkan_probe(gpu, sizeof gpu);
    say(&r, gpu_ok, "Vulkan 1.3 GPU: %s", gpu[0] ? gpu : (gpu_ok ? "available" : "not available"));
    int spv_ok = hv_pvg_air2spv_available();
    say(&r, spv_ok, "Metal -> SPIR-V shader compiler: %s", spv_ok ? "on-device (libair2spv.so)" : "external cache only");
    say(&r, !r.failed, r.failed ? "core did not initialise" : "core initialised");
    return (*env)->NewStringUTF(env, r.buf);
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_gpuStatus(JNIEnv *env, jclass cls) {
    (void)cls;
    char gpu[192] = "";
    int ok = hv_pvg_vulkan_probe(gpu, sizeof gpu);
    char out[224];
    snprintf(out, sizeof out, "%s:%s", ok ? "OK" : "NO", gpu);
    return (*env)->NewStringUTF(env, out);
}

JNIEXPORT jboolean JNICALL Java_dev_kryvanta_trilith_TrilithCore_hasShaderCompiler(JNIEnv *env, jclass cls) {
    (void)env, (void)cls;
    return hv_pvg_air2spv_available() ? JNI_TRUE : JNI_FALSE;
}

/* Virtual Mac VM lifecycle (trilith-vm.h). */
#include <pthread.h>

#include "trilith-jit.h"
#include "trilith-vm.h"
#include "pvg_lite.h"
#include "vm.h"

JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_setCrashLogPath(JNIEnv *env, jclass cls, jstring jpath) {
    (void)cls;
    if (!jpath) {
        hv_vm_set_crash_log(NULL);
        return;
    }
    const char *path = (*env)->GetStringUTFChars(env, jpath, NULL);
    if (path) {
        hv_vm_set_crash_log(path);
        (*env)->ReleaseStringUTFChars(env, jpath, path);
    }
}

static pthread_mutex_t display_lock = PTHREAD_MUTEX_INITIALIZER;

/* The engine and the restore tools write to stdout and stderr; an app's go nowhere, so a thread copies
   them to logcat ("Trilith"), a line at a time. */
static void *log_pump(void *arg) {
    int fd = (int)(intptr_t)arg;
    char buf[4096];
    size_t have = 0;
    for (;;) {
        ssize_t n = read(fd, buf + have, sizeof buf - 1 - have);
        if (n <= 0) break;
        have += (size_t)n;
        size_t start = 0;
        for (size_t i = 0; i < have; i++)
            if (buf[i] == '\n') {
                buf[i] = 0;
                __android_log_write(ANDROID_LOG_INFO, "Trilith", buf + start);
                start = i + 1;
            }
        if (start == 0 && have == sizeof buf - 1) { /* a line longer than the buffer */
            buf[have] = 0;
            __android_log_write(ANDROID_LOG_INFO, "Trilith", buf);
            have = 0;
        } else {
            memmove(buf, buf + start, have - start);
            have -= start;
        }
    }
    return NULL;
}

static void log_pump_init(void) {
    signal(SIGPIPE, SIG_IGN);
    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IOLBF, 0);
    int p[2];
    if (pipe(p) != 0) return;
    dup2(p[1], 1);
    dup2(p[1], 2);
    close(p[1]);
    pthread_t t;
    if (pthread_create(&t, NULL, log_pump, (void *)(intptr_t)p[0]) == 0) pthread_detach(t);
}

static void start_log_pump(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, log_pump_init);
}

static uint64_t read_ecid(const char *path) {
    unsigned long long ecid = 0;
    FILE *f = fopen(path, "r");
    if (f) {
        if (fscanf(f, "%llx", &ecid) != 1) ecid = 0;
        fclose(f);
    }
    return ecid;
}

/* The board duplicates the descriptor during creation and owns that copy.
   Close our copy after startup so a stopped VM's pages can be reclaimed. */
static pthread_mutex_t ram_config_lock = PTHREAD_MUTEX_INITIALIZER;

static int configure_guest_ram(const char *file, const char *name) {
    int fd = name ? (int)syscall(__NR_memfd_create, name, MFD_CLOEXEC) : -1;
    unsetenv("HV_RAM_FD");
    if (fd >= 0) {
        char fdnum[16];
        snprintf(fdnum, sizeof fdnum, "%d", fd);
        setenv("HV_RAM_FD", fdnum, 1);
        setenv("HV_RAM_NO_PREFAULT", "1", 1);
    } else {
        unsetenv("HV_RAM_NO_PREFAULT");
    }
    setenv("HV_RAM_FILE", file, 1);
    return fd;
}

static void release_ram_config(int fd) {
    unsetenv("HV_RAM_FD");
    if (fd >= 0) close(fd);
    pthread_mutex_unlock(&ram_config_lock);
}

static int prewarm_jit_for_ram(int ram_mb) {
    if (ram_mb >= 6144 && trilith_ios_jit_prewarm(768u << 20)) return 1;
    return trilith_ios_jit_prewarm(512u << 20) ? 1 : 0;
}

/* The experimental GPU: Ambrosia with reims-vgpu's GPU, where the APK carries its libraries (packaged with -Preims):
   Turnip through iDroid's Vulkan shim, the library and its compile helper. NULL when it can run here, else why not. */
static const char *reims_unavailable(char *libdir, size_t cap) {
    Dl_info info;
    if (!dladdr((void *)reims_unavailable, &info) || !info.dli_fname) return "the app's library folder is unknown";
    snprintf(libdir, cap, "%s", info.dli_fname);
    char *slash = strrchr(libdir, '/');
    if (!slash) return "the app's library folder is unknown";
    *slash = 0;
    char path[1100];
    snprintf(path, sizeof path, "%s/libreims_vgpu.so", libdir);
    if (access(path, R_OK) != 0) return "this build does not include it";
    /* Turnip drives Adreno 6xx and 7xx; Qualcomm's own driver lacks what reims-vgpu needs (shaderInt64). */
    char gpu[192] = "";
    hv_pvg_vulkan_probe(gpu, sizeof gpu);
    const char *a = strstr(gpu, "Adreno");
    while (a && *a && (*a < '0' || *a > '9')) a++;
    int model = a && *a ? atoi(a) : 0;
    if (model < 600 || model >= 800) return "it needs an Adreno 6xx or 7xx GPU";
    return NULL;
}

/* vmapple.c attaches the device when TRILITH_REIMS_LIB names the library. */
static void reims_setup(const char *mac_dir, const char *libdir) {
    char path[1100], shim[1100], helper[1100], home[1100], libdir_slash[1100];
    snprintf(path, sizeof path, "%s/libreims_vgpu.so", libdir);
    snprintf(libdir_slash, sizeof libdir_slash, "%s/", libdir); /* the shim appends file names to its directories */
    setenv("IDROID_VULKAN_DRIVER_DIR", libdir_slash, 1);
    setenv("IDROID_VULKAN_DRIVER_NAME", "libvulkan_freedreno.so", 1);
    setenv("IDROID_VULKAN_HOOK_DIR", libdir_slash, 1);
    /* The shim's soname is libvulkan.so.1, the name the library opens first: once loaded, that name finds it. */
    snprintf(shim, sizeof shim, "%s/libidroid_vulkan.so", libdir);
    if (!dlopen(shim, RTLD_NOW | RTLD_GLOBAL)) fprintf(stderr, "trilith: reims: %s\n", dlerror());
    snprintf(helper, sizeof helper, "%s/libreims_vgpu_compile.so", libdir);
    setenv("REIMS_VGPU_HELPER", helper, 1);
    snprintf(home, sizeof home, "%s/../../reims-home", mac_dir); /* where the library keeps its shader cache */
    setenv("HOME", home, 1);
    setenv("TRILITH_REIMS_LIB", path, 1);
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_experimentalGpuUnavailable(JNIEnv *env, jclass cls) {
    (void)cls;
    char libdir[1024];
    const char *why = reims_unavailable(libdir, sizeof libdir);
    return why ? (*env)->NewStringUTF(env, why) : NULL;
}

/* Boots (or resumes from snapshot) the Mac in folder dir (AVPBooter.vmapple2.bin, disk.img, aux.img, disk.img.ecid).
   Returns null when it runs, else why not. */
static jstring boot_or_resume_jni(JNIEnv *env, jstring jdir, jint ram_mb, jint cpus,
                                  jint external_width, jint external_height,
                                  jstring jsnap, jstring jident) {
    jstring cpu_error = guest_cpu_error(env);
    if (cpu_error) return cpu_error;
    start_log_pump();
    char snap_buf[1024] = "";
    char ident_buf[1024] = "";
    if (jsnap) {
        const char *s = (*env)->GetStringUTFChars(env, jsnap, NULL);
        if (s) {
            snprintf(snap_buf, sizeof snap_buf, "%s", s);
            (*env)->ReleaseStringUTFChars(env, jsnap, s);
        }
    }
    if (jident) {
        const char *s = (*env)->GetStringUTFChars(env, jident, NULL);
        if (s) {
            snprintf(ident_buf, sizeof ident_buf, "%s", s);
            (*env)->ReleaseStringUTFChars(env, jident, s);
        }
    }
    const char *dir = jdir ? (*env)->GetStringUTFChars(env, jdir, NULL) : NULL;
    if (!dir) return (*env)->NewStringUTF(env, "Missing Mac folder path.");
    char rom[1024], disk[1024], aux[1024], ecid_path[1024], err[256] = "";
    /* The experimental GPU: an Ambrosia.bin beside the disk (MacService puts it there) boots through Ambrosia instead
       of AVPBooter (vm.c picks its layout), where the GPU can run here. Not for a resume: a snapshot holds AVPBooter's. */
    char reims_dir[1024];
    unsetenv("TRILITH_REIMS_LIB");
    snprintf(rom, sizeof rom, "%s/Ambrosia.bin", dir);
    const char *reims_why = jsnap || access(rom, F_OK) != 0 ? "" : reims_unavailable(reims_dir, sizeof reims_dir);
    if (reims_why) {
        if (*reims_why) __android_log_print(ANDROID_LOG_WARN, TAG, "experimental GPU off: %s", reims_why);
        snprintf(rom, sizeof rom, "%s/AVPBooter.vmapple2.bin", dir);
    } else {
        reims_setup(dir, reims_dir);
    }
    snprintf(disk, sizeof disk, "%s/disk.img", dir);
    snprintf(aux, sizeof aux, "%s/aux.img", dir);
    snprintf(ecid_path, sizeof ecid_path, "%s/disk.img.ecid", dir);
    /* Guest RAM in a shared mapping: Samsung's memory guard ("Heimdall") kills an app past 4 GB
       of anonymous memory, so a file or memfd (HV_RAM_FD) avoids the anonymous cap. */
    char ram_file[1024], ram_flag[1024];
    snprintf(ram_file, sizeof ram_file, "%s/guest-ram", dir);
    snprintf(ram_flag, sizeof ram_flag, "%s/ram-on-flash", dir);
    /* The display's refresh event (event 8) while the guest asks for it: what animations driven by the display's
       timing wait for (Setup Assistant's window stopped after its first frame without it). */
    setenv("HV_PVG_VBLANK", "1", 0);
    { char sf[1100]; snprintf(sf, sizeof sf, "%s/stats", dir); if (access(sf, F_OK) == 0) setenv("HV_STATS", "10", 1); else unsetenv("HV_STATS"); } /* DIAG */
    { /* experiment: which status bit carries the display's events (a file "vblank-status" holds it) */
        char vf[1100], b[16] = "";
        snprintf(vf, sizeof vf, "%s/vblank-status", dir);
        FILE *f = fopen(vf, "r");
        if (f) { if (fgets(b, sizeof b, f)) setenv("HV_PVG_VBLANK_STATUS", b, 1); fclose(f); }
        else unsetenv("HV_PVG_VBLANK_STATUS");
    }
    {
        char cf[1100], b[64] = "";
        snprintf(cf, sizeof cf, "%s/irq-cause", dir);
        FILE *f = fopen(cf, "r");
        if (f) {
            if (fgets(b, sizeof b, f)) setenv("HV_PVG_CAUSE", b, 1);
            if (strstr(b, "only")) setenv("HV_PVG_CAUSE_VBLANK_ONLY", "1", 1); else unsetenv("HV_PVG_CAUSE_VBLANK_ONLY");
            fclose(f);
        }
        else unsetenv("HV_PVG_CAUSE");
    }
    /* The sound card stays: with no audio backend it plays by the wall clock. Without a card, Language Chooser's
       welcome sound found no output device ("Prime: failed (-66680)") and its window never came on screen.
       A file "no-sound" beside the disk image leaves the card out. */
    {
        char nf[1100];
        snprintf(nf, sizeof nf, "%s/no-sound", dir);
        if (access(nf, F_OK) == 0) setenv("HV_NO_SOUND", "1", 1);
        else unsetenv("HV_NO_SOUND");
    }
    /* The GPU: enable Vulkan replay whenever Vulkan 1.3 hardware is supported (ensuring files/spirv exists
       so pre-bundled shaders and newly recorded .metallib shaders both work out of the box). */
    char spirv[1024], cpu_only_flag[1100], gpu_desc[192] = "";
    snprintf(spirv, sizeof spirv, "%s/../../spirv", dir);
    snprintf(cpu_only_flag, sizeof cpu_only_flag, "%s/cpu-only", dir);
    mkdir(spirv, 0755);
    if (access(cpu_only_flag, F_OK) != 0 && hv_pvg_vulkan_probe(gpu_desc, sizeof gpu_desc)) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "enabling Vulkan GPU backend: %s (spirv=%s)", gpu_desc, spirv);
        setenv("TRILITH_PVG_VULKAN", "1", 1);
        setenv("TRILITH_SPIRV_DIR", spirv, 1);
    } else {
        __android_log_print(ANDROID_LOG_WARN, TAG, "Vulkan GPU backend disabled (%s)", gpu_desc[0] ? gpu_desc : "cpu-only");
        unsetenv("TRILITH_PVG_VULKAN");
    }
    {
        uint32_t width = 1280, height = 720;
        char path[1100];
        snprintf(path, sizeof path, "%s/display-size", dir);
        FILE *file = fopen(path, "r");
        if (file) {
            unsigned w, h;
            if (fscanf(file, "%u %u", &w, &h) == 2 && w >= 640 && w <= 3840 && h >= 480 && h <= 2160) {
                width = w;
                height = h;
            }
            fclose(file);
        }
        int use_external = external_width >= 640 && external_width <= 3840 &&
                           external_height >= 480 && external_height <= 2160;
        if (use_external) {
            width = (uint32_t)external_width;
            height = (uint32_t)external_height;
        }
        hv_pvg_lite_set_mode(width, height);
        __android_log_print(ANDROID_LOG_INFO, TAG, "Mac display mode: %ux%u (%s)",
                            width, height, use_external ? "external display" : "machine settings");
    }
    {
        char hf[1100], hb[16] = "";
        snprintf(hf, sizeof hf, "%s/refresh-hz", dir);
        FILE *f = fopen(hf, "r");
        if (f) {
            unsigned hz = 0;
            if (fscanf(f, "%u", &hz) == 1 && hz >= 15 && hz <= 120) {
                snprintf(hb, sizeof hb, "%u", hz);
                setenv("HV_HZ", hb, 1);
            } else {
                setenv("HV_HZ", "24", 1);
            }
            fclose(f);
        } else {
            setenv("HV_HZ", "24", 1);
        }
    }
    {
        char shared_dir[1100], share_sock[1100];
        snprintf(shared_dir, sizeof shared_dir, "%s/../../shared", dir);
        snprintf(share_sock, sizeof share_sock, "%s/../../share.sock", dir);
        mkdir(shared_dir, 0755);
        trilith_vm_share(shared_dir, share_sock, NULL);
        __android_log_print(ANDROID_LOG_INFO, TAG, "shared WebDAV folder at %s (10.0.2.4)", shared_dir);
    }
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    uint64_t ecid = read_ecid(ecid_path);
    if (!ecid) return (*env)->NewStringUTF(env, "This Mac has no identity (disk.img.ecid).");
    if (!prewarm_jit_for_ram(ram_mb)) return (*env)->NewStringUTF(env, "No JIT region.");
    pthread_mutex_lock(&ram_config_lock);
    int ram_fd = configure_guest_ram(ram_file, access(ram_flag, F_OK) ? "trilith-guest-ram" : NULL);
    int rc = (snap_buf[0] && ident_buf[0])
        ? trilith_vm_resume(rom, disk, aux, ecid, 0, (uint64_t)ram_mb, cpus, snap_buf, ident_buf, err, sizeof err)
        : trilith_vm_boot(rom, disk, aux, ecid, 0, (uint64_t)ram_mb, cpus, err, sizeof err);
    release_ram_config(ram_fd);
    if (rc != 0)
        return (*env)->NewStringUTF(env, err[0] ? err : "The Mac did not start.");
    return NULL;
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_boot(JNIEnv *env, jclass cls, jstring jdir, jint ram_mb,
                                                                      jint cpus, jint external_width, jint external_height) {
    (void)cls;
    return boot_or_resume_jni(env, jdir, ram_mb, cpus, external_width, external_height, NULL, NULL);
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_resumeSnapshot(JNIEnv *env, jclass cls, jstring jdir,
                                                                                jint ram_mb, jint cpus,
                                                                                jint external_width, jint external_height,
                                                                                jstring jsnap, jstring jident) {
    (void)cls;
    return boot_or_resume_jni(env, jdir, ram_mb, cpus, external_width, external_height, jsnap, jident);
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_suspend(JNIEnv *env, jclass cls,
                                                                         jstring jpath, jstring jident) {
    (void)cls;
    const char *path = jpath ? (*env)->GetStringUTFChars(env, jpath, NULL) : NULL;
    const char *ident = jident ? (*env)->GetStringUTFChars(env, jident, NULL) : NULL;
    char err[256] = "";
    int rc = -1;
    if (path && ident && path[0] && ident[0]) {
        rc = trilith_vm_suspend(path, ident, err, sizeof err);
    } else {
        snprintf(err, sizeof err, "Missing snapshot path or identity.");
    }
    if (path) (*env)->ReleaseStringUTFChars(env, jpath, path);
    if (ident) (*env)->ReleaseStringUTFChars(env, jident, ident);
    if (rc == 0) {
        hv_pvg_vulkan_wake_frame();
        return NULL;
    }
    return (*env)->NewStringUTF(env, err[0] ? err : "Could not suspend the Mac.");
}

JNIEXPORT jlongArray JNICALL Java_dev_kryvanta_trilith_TrilithCore_checkSnapshot(JNIEnv *env, jclass cls,
                                                                                jstring jpath, jstring jident) {
    (void)cls;
    const char *path = jpath ? (*env)->GetStringUTFChars(env, jpath, NULL) : NULL;
    const char *ident = jident ? (*env)->GetStringUTFChars(env, jident, NULL) : NULL;
    uint64_t bytes = 0;
    int64_t saved_at = 0;
    int rc = (path && ident && path[0] && ident[0]) ? trilith_vm_saved_ok(path, ident, &bytes, &saved_at) : -1;
    if (path) (*env)->ReleaseStringUTFChars(env, jpath, path);
    if (ident) (*env)->ReleaseStringUTFChars(env, jident, ident);
    if (rc != 0) return NULL;
    jlong out[2] = {(jlong)bytes, (jlong)saved_at};
    jlongArray arr = (*env)->NewLongArray(env, 2);
    if (arr) (*env)->SetLongArrayRegion(env, arr, 0, 2, out);
    return arr;
}

JNIEXPORT jint JNICALL Java_dev_kryvanta_trilith_TrilithCore_state(JNIEnv *env, jclass cls) {
    (void)env, (void)cls;
    return trilith_vm_state();
}

JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_stop(JNIEnv *env, jclass cls) {
    (void)env, (void)cls;
    trilith_vm_stop();
    hv_pvg_vulkan_wake_frame();
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_pause(JNIEnv *env, jclass cls) {
    (void)cls;
    char err[256] = "";
    int rc = trilith_vm_pause(err, sizeof err);
    if (rc == 0) {
        hv_pvg_vulkan_wake_frame();
        __android_log_print(ANDROID_LOG_INFO, TAG, "VM paused (state=%d)", trilith_vm_state());
        return NULL;
    }
    __android_log_print(ANDROID_LOG_WARN, TAG, "VM pause failed: %s", err[0] ? err : "unknown error");
    return (*env)->NewStringUTF(env, err[0] ? err : "Could not pause the Mac.");
}

JNIEXPORT jboolean JNICALL Java_dev_kryvanta_trilith_TrilithCore_resume(JNIEnv *env, jclass cls) {
    (void)env, (void)cls;
    int rc = trilith_vm_continue();
    if (rc == 0) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "VM resumed (state=%d)", trilith_vm_state());
        return JNI_TRUE;
    }
    __android_log_print(ANDROID_LOG_WARN, TAG, "VM resume failed (state=%d)", trilith_vm_state());
    return JNI_FALSE;
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_exitReason(JNIEnv *env, jclass cls) {
    (void)cls;
    const char *r = trilith_vm_exit_reason();
    return r ? (*env)->NewStringUTF(env, r) : NULL;
}

/* {blocks entered, CPUs on, guest at EL0 now}. */
JNIEXPORT jlongArray JNICALL Java_dev_kryvanta_trilith_TrilithCore_stats(JNIEnv *env, jclass cls) {
    (void)cls;
    jlong v[3] = {(jlong)trilith_vm_blocks(), trilith_vm_cpus_on(), trilith_vm_guest_el0()};
    jlongArray a = (*env)->NewLongArray(env, 3);
    if (a) (*env)->SetLongArrayRegion(env, a, 0, 3, v);
    return a;
}

/* {tx_frames, rx_frames, dns_answered}. */
JNIEXPORT jlongArray JNICALL Java_dev_kryvanta_trilith_TrilithCore_netStats(JNIEnv *env, jclass cls) {
    (void)cls;
    jlong v[3] = {(jlong)trilith_vm_net_frames(1), (jlong)trilith_vm_net_frames(0), (jlong)trilith_vm_dns(0)};
    jlongArray a = (*env)->NewLongArray(env, 3);
    if (a) (*env)->SetLongArrayRegion(env, a, 0, 3, v);
    return a;
}

JNIEXPORT jboolean JNICALL Java_dev_kryvanta_trilith_TrilithCore_makeAux(JNIEnv *env, jclass cls, jstring jpath) {
    (void)cls;
    const char *path = (*env)->GetStringUTFChars(env, jpath, NULL);
    int ok = path && trilith_make_aux(path) == 0;
    if (path) (*env)->ReleaseStringUTFChars(env, jpath, path);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_install(JNIEnv *env, jclass cls, jstring jrom, jstring jdisk,
                                                                         jstring jaux, jlong ecid, jstring jipsw,
                                                                         jstring jworkdir, jint ram_mb, jint cpus) {
    (void)cls;
    jstring cpu_error = guest_cpu_error(env);
    if (cpu_error) return cpu_error;
    start_log_pump();
    const char *rom = jrom ? (*env)->GetStringUTFChars(env, jrom, NULL) : NULL;
    const char *disk = jdisk ? (*env)->GetStringUTFChars(env, jdisk, NULL) : NULL;
    const char *aux = jaux ? (*env)->GetStringUTFChars(env, jaux, NULL) : NULL;
    const char *ipsw = jipsw ? (*env)->GetStringUTFChars(env, jipsw, NULL) : NULL;
    const char *workdir = jworkdir ? (*env)->GetStringUTFChars(env, jworkdir, NULL) : NULL;
    if (!rom || !disk || !aux || !ipsw || !workdir) {
        if (rom) (*env)->ReleaseStringUTFChars(env, jrom, rom);
        if (disk) (*env)->ReleaseStringUTFChars(env, jdisk, disk);
        if (aux) (*env)->ReleaseStringUTFChars(env, jaux, aux);
        if (ipsw) (*env)->ReleaseStringUTFChars(env, jipsw, ipsw);
        if (workdir) (*env)->ReleaseStringUTFChars(env, jworkdir, workdir);
        return (*env)->NewStringUTF(env, "Missing installer path arguments.");
    }
    char ram_file[1024];
    snprintf(ram_file, sizeof ram_file, "%s/install-ram", workdir);
    setenv("HV_WRITE_CACHE", "0", 1);
    char err[256] = "";
    int rc = -1;
    if (!trilith_ios_jit_prewarm(512u << 20)) snprintf(err, sizeof err, "No JIT region.");
    else {
        pthread_mutex_lock(&ram_config_lock);
        int ram_fd = configure_guest_ram(ram_file, "trilith-install-ram");
        rc = trilith_vm_install(rom, disk, aux, (uint64_t)ecid, ipsw, workdir, (uint64_t)ram_mb, cpus, err, sizeof err);
        unsetenv("HV_WRITE_CACHE");
        release_ram_config(ram_fd);
    }
    (*env)->ReleaseStringUTFChars(env, jrom, rom);
    (*env)->ReleaseStringUTFChars(env, jdisk, disk);
    (*env)->ReleaseStringUTFChars(env, jaux, aux);
    (*env)->ReleaseStringUTFChars(env, jipsw, ipsw);
    (*env)->ReleaseStringUTFChars(env, jworkdir, workdir);
    if (rc == 0) return NULL;
    return (*env)->NewStringUTF(env, err[0] ? err : "Could not start the macOS installer.");
}

JNIEXPORT jint JNICALL Java_dev_kryvanta_trilith_TrilithCore_installStep(JNIEnv *env, jclass cls) {
    (void)env, (void)cls;
    return trilith_install_step();
}

JNIEXPORT jdouble JNICALL Java_dev_kryvanta_trilith_TrilithCore_installProgress(JNIEnv *env, jclass cls) {
    (void)env, (void)cls;
    return trilith_install_progress();
}


extern int hv_pvg_vulkan_present_rgba(uint8_t *dst, int dst_stride, int dst_w, int dst_h, uint64_t *generation, int *out_w, int *out_h);
extern int hv_pvg_vulkan_present_swapchain(ANativeWindow *win, uint64_t *generation, int *out_w, int *out_h);
extern int hv_pvg_vulkan_present_boot_bgra(ANativeWindow *win, const uint8_t *px, int w, int h, int stride);
extern void hv_pvg_vulkan_release_surface(void);

static void copy_bgra_to_rgba(const uint8_t *px, int w, int h, int src_stride, void *dst_bits, int dst_stride) {
#ifdef __aarch64__
    const uint8x16_t alpha = vdupq_n_u8(255);
#endif
    for (int y = 0; y < h; y++) {
        const uint8_t *src = px + (size_t)y * src_stride;
        uint8_t *dst = (uint8_t *)dst_bits + (size_t)y * dst_stride;
        int x = 0;
#ifdef __aarch64__
        for (; x + 16 <= w; x += 16) {
            uint8x16x4_t bgra = vld4q_u8(src + x * 4);
            uint8x16x4_t rgba = {{bgra.val[2], bgra.val[1], bgra.val[0], alpha}};
            vst4q_u8(dst + x * 4, rgba);
        }
#endif
        for (; x < w; x++) {
            dst[x * 4 + 0] = src[x * 4 + 2];
            dst[x * 4 + 1] = src[x * 4 + 1];
            dst[x * 4 + 2] = src[x * 4 + 0];
            dst[x * 4 + 3] = 255;
        }
    }
}

/* Fill a reusable RGBA_8888 Bitmap directly with NEON BGRA->RGBA conversion, avoiding IntArray churn. */
JNIEXPORT jlong JNICALL Java_dev_kryvanta_trilith_TrilithCore_fillFrame(JNIEnv *env, jclass cls, jobject jbitmap, jlong previous_generation,
                                                                jintArray jdims) {
    (void)cls;
    const uint8_t *px;
    int w, h, stride;
    uint64_t generation = (uint64_t)previous_generation;
    pthread_mutex_lock(&display_lock);
    int result = trilith_vm_boot_display_since(&px, &w, &h, &stride, &generation);
    pthread_mutex_unlock(&display_lock);
    if (result != 0) return 0;
    AndroidBitmapInfo info;
    if (!jbitmap || w <= 0 || h <= 0 || w > 8192 || h > 8192 ||
        AndroidBitmap_getInfo(env, jbitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        (int)info.width != w || (int)info.height != h || info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        if (jdims && (*env)->GetArrayLength(env, jdims) >= 2) {
            jint dims[2] = {w, h};
            (*env)->SetIntArrayRegion(env, jdims, 0, 2, dims);
        }
        trilith_vm_free_display(px);
        return -1;
    }
    void *bmp_pixels = NULL;
    int locked = AndroidBitmap_lockPixels(env, jbitmap, &bmp_pixels) == ANDROID_BITMAP_RESULT_SUCCESS;
    if (locked) {
        if (bmp_pixels) copy_bgra_to_rgba(px, w, h, stride, bmp_pixels, (int)info.stride);
        AndroidBitmap_unlockPixels(env, jbitmap);
    }
    trilith_vm_free_display(px);
    return locked && bmp_pixels ? (jlong)generation : 0;
}

/* Present directly into a SurfaceView's ANativeWindow buffer, bypassing Bitmap/HWUI uploads. */
JNIEXPORT jlong JNICALL Java_dev_kryvanta_trilith_TrilithCore_presentSurface(JNIEnv *env, jclass cls, jobject jsurface,
                                                                     jlong previous_generation, jintArray jdims) {
    (void)cls;
    if (!jsurface) return 0;
    ANativeWindow *win = ANativeWindow_fromSurface(env, jsurface);
    if (!win) return 0;
    int sw_w = 0, sw_h = 0;
    uint64_t sw_gen = (uint64_t)previous_generation;
    int sp = hv_pvg_vulkan_present_swapchain(win, &sw_gen, &sw_w, &sw_h);
    if (sp == 1) {
        ANativeWindow_release(win);
        return 0;
    }
    if (sp == 0) {
        if (jdims && (*env)->GetArrayLength(env, jdims) >= 2) {
            jint dims[2] = {sw_w, sw_h};
            (*env)->SetIntArrayRegion(env, jdims, 0, 2, dims);
        }
        ANativeWindow_release(win);
        return (jlong)sw_gen;
    }
    int vw = 0, vh = 0;
    uint64_t gen = (uint64_t)previous_generation;
    int pr = hv_pvg_vulkan_present_rgba(NULL, 0, 0, 0, &gen, &vw, &vh);
    if (pr == 1) {
        ANativeWindow_release(win);
        return 0;
    }
    if (pr == -2 && vw > 0 && vh > 0) {
        if (ANativeWindow_getWidth(win) != vw || ANativeWindow_getHeight(win) != vh ||
            ANativeWindow_getFormat(win) != WINDOW_FORMAT_RGBA_8888) {
            if (ANativeWindow_setBuffersGeometry(win, vw, vh, WINDOW_FORMAT_RGBA_8888) != 0) {
                ANativeWindow_release(win);
                return 0;
            }
            ANativeWindow_setBuffersDataSpace(win, ADATASPACE_SRGB);
        }
        ANativeWindow_Buffer buf;
        if (ANativeWindow_lock(win, &buf, NULL) == 0) {
            int cw = vw, ch = vh;
            pr = hv_pvg_vulkan_present_rgba((uint8_t *)buf.bits, buf.stride * 4, buf.width, buf.height, &gen, &cw, &ch);
            if (pr == 0 && jdims && (*env)->GetArrayLength(env, jdims) >= 2) {
                jint dims[2] = {cw, ch};
                (*env)->SetIntArrayRegion(env, jdims, 0, 2, dims);
            }
            ANativeWindow_unlockAndPost(win);
            ANativeWindow_release(win);
            return pr == 0 ? (jlong)gen : 0;
        }
        ANativeWindow_release(win);
        return 0;
    }
    if (pr == -1) {
        const uint8_t *px = NULL;
        int w = 0, h = 0, stride = 0;
        uint64_t bgen = (uint64_t)previous_generation;
        pthread_mutex_lock(&display_lock);
        int result = trilith_vm_boot_display_since(&px, &w, &h, &stride, &bgen);
        pthread_mutex_unlock(&display_lock);
        if (result == 0 && w > 0 && h > 0 && w <= 8192 && h <= 8192) {
            int bsp = hv_pvg_vulkan_present_boot_bgra(win, px, w, h, stride);
            if (bsp == 1) {
                trilith_vm_free_display(px);
                ANativeWindow_release(win);
                return 0;
            }
            if (bsp == 0) {
                if (jdims && (*env)->GetArrayLength(env, jdims) >= 2) {
                    jint dims[2] = {w, h};
                    (*env)->SetIntArrayRegion(env, jdims, 0, 2, dims);
                }
                trilith_vm_free_display(px);
                ANativeWindow_release(win);
                return (jlong)bgen;
            }
            int geom_ok = 1;
            if (ANativeWindow_getWidth(win) != w || ANativeWindow_getHeight(win) != h ||
                ANativeWindow_getFormat(win) != WINDOW_FORMAT_RGBA_8888) {
                geom_ok = ANativeWindow_setBuffersGeometry(win, w, h, WINDOW_FORMAT_RGBA_8888) == 0;
                if (geom_ok) ANativeWindow_setBuffersDataSpace(win, ADATASPACE_SRGB);
            }
            ANativeWindow_Buffer buf;
            if (geom_ok && ANativeWindow_lock(win, &buf, NULL) == 0) {
                int cw = w < buf.width ? w : buf.width;
                int ch = h < buf.height ? h : buf.height;
                copy_bgra_to_rgba(px, cw, ch, stride, buf.bits, buf.stride * 4);
                ANativeWindow_unlockAndPost(win);
                if (jdims && (*env)->GetArrayLength(env, jdims) >= 2) {
                    jint dims[2] = {w, h};
                    (*env)->SetIntArrayRegion(env, jdims, 0, 2, dims);
                }
                trilith_vm_free_display(px);
                ANativeWindow_release(win);
                return (jlong)bgen;
            }
            trilith_vm_free_display(px);
        }
    }
    ANativeWindow_release(win);
    return 0;
}

JNIEXPORT jboolean JNICALL Java_dev_kryvanta_trilith_TrilithCore_waitFrame(JNIEnv *env, jclass cls, jlong previous_generation,
                                                                           jint timeout_ms) {
    (void)env, (void)cls;
    return hv_pvg_vulkan_wait_frame((uint64_t)previous_generation, (int)timeout_ms) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_wakeFrame(JNIEnv *env, jclass cls) {
    (void)env, (void)cls;
    hv_pvg_vulkan_wake_frame();
}

JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_releaseSurface(JNIEnv *env, jclass cls) {
    (void)env, (void)cls;
    hv_pvg_vulkan_release_surface();
}

JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_trimMemory(JNIEnv *env, jclass cls, jboolean aggressive) {
    (void)env, (void)cls;
    hv_pvg_vulkan_trim_memory(aggressive ? 1 : 0);
}

/* Input: the Mac's Magic Trackpad 2, its mouse buttons and its keyboard (trilith-vm.h) */
JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_mouseMove(JNIEnv *env, jclass cls, jint dx, jint dy) {
    (void)env, (void)cls;
    trilith_vm_mouse_move(dx, dy);
}
JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_mouseScroll(JNIEnv *env, jclass cls, jint dx, jint dy) {
    (void)env, (void)cls;
    trilith_vm_mouse_scroll(dx, dy);
}
JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_touch(JNIEnv *env, jclass cls, jint finger, jint phase, jint x, jint y,
                                                                    jint ts) {
    (void)env, (void)cls;
    trilith_vm_touch(finger, phase, x, y, (uint32_t)ts);
}
JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_touchFrame(JNIEnv *env, jclass cls, jint ts) {
    (void)env, (void)cls;
    trilith_vm_touch_frame((uint32_t)ts);
}
JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_mouseButton(JNIEnv *env, jclass cls, jint button, jboolean down) {
    (void)env, (void)cls;
    trilith_vm_mouse_button(button, down ? 1 : 0);
}
JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_key(JNIEnv *env, jclass cls, jint code, jboolean down) {
    (void)env, (void)cls;
    trilith_vm_key((uint16_t)code, down ? 1 : 0);
}

JNIEXPORT void JNICALL Java_dev_kryvanta_trilith_TrilithCore_shareSetClipboard(JNIEnv *env, jclass cls, jstring jtext) {
    (void)cls;
    if (!jtext) return;
    const char *text = (*env)->GetStringUTFChars(env, jtext, NULL);
    if (text) {
        trilith_share_set_clipboard(text);
        (*env)->ReleaseStringUTFChars(env, jtext, text);
    }
}

JNIEXPORT jstring JNICALL Java_dev_kryvanta_trilith_TrilithCore_shareTakeClipboard(JNIEnv *env, jclass cls) {
    (void)cls;
    char *text = trilith_share_take_clipboard();
    if (!text) return NULL;
    jstring res = (*env)->NewStringUTF(env, text);
    free(text);
    return res;
}

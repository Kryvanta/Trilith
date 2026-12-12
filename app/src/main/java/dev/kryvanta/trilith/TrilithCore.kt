// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

/** Native Trilith virtual Mac engine (`libtrilith.so`) JNI bridge. */
object TrilithCore {
    init {
        System.loadLibrary("trilith")
    }

    /** Starts the timer, the JIT region and an HvMachine without a guest; returns what happened, a line each. */
    @JvmStatic external fun selfTest(): String

    /** A compatibility error if host CPU instructions required by macOS are unavailable. */
    @JvmStatic external fun guestCpuError(): String?

    /** Probes Vulkan 1.3 GPU capability ("OK:<deviceName - Vulkan X.Y>" or "NO:<reason>"). */
    @JvmStatic external fun gpuStatus(): String

    /** Null when the experimental GPU (Ambrosia with reims-vgpu) can run on this device, else why not. */
    @JvmStatic external fun experimentalGpuUnavailable(): String?

    /** True when the built-in on-device Metal AIR -> Vulkan SPIR-V compiler (libair2spv.so) is present. */
    @JvmStatic external fun hasShaderCompiler(): Boolean

    /** Sets the async-signal-safe native crash log file path for SIGILL/SIGBUS/SIGSEGV. */
    @JvmStatic external fun setCrashLogPath(path: String)

    /** Boots the Mac kept in [dir] (AVPBooter.vmapple2.bin, disk.img, aux.img, disk.img.ecid). Null when it runs. */
    @JvmStatic external fun boot(dir: String, ramMB: Int, cpus: Int, displayWidth: Int, displayHeight: Int): String?

    /** Instant suspend/resume snapshot helpers backed by engine/host/snapshot.c. */
    @JvmStatic external fun suspend(path: String, ident: String): String?
    @JvmStatic external fun resumeSnapshot(dir: String, ramMB: Int, cpus: Int, displayWidth: Int, displayHeight: Int, path: String, ident: String): String?
    @JvmStatic external fun checkSnapshot(path: String, ident: String): LongArray?

    /** 0 not started, 1 running, 2 stopped, 3 starting/stopping, 4 paused. */
    @JvmStatic external fun state(): Int
    @JvmStatic external fun stop()
    @JvmStatic external fun pause(): String?
    @JvmStatic external fun resume(): Boolean
    @JvmStatic external fun exitReason(): String?

    /** Blocks entered, CPUs on, guest in user space now. */
    @JvmStatic external fun stats(): LongArray
    /** Ethernet TX frames, RX frames, DNS answers. */
    @JvmStatic external fun netStats(): LongArray

    /** Unpacks the boot ROM from the downloaded block of Apple's restore image. */
    @JvmStatic external fun extractBootRom(blockPath: String, romPath: String): Boolean

    /** Installer helpers (trilith-vm.h). */
    @JvmStatic external fun makeAux(path: String): Boolean
    @JvmStatic external fun install(
        rom: String, disk: String, aux: String, ecid: Long, ipsw: String, workdir: String, ramMB: Int, cpus: Int
    ): String?
    @JvmStatic external fun installStep(): Int
    @JvmStatic external fun installProgress(): Double

    /** The Magic Trackpad 2 the Mac sees: phase 0 down, 1 move, 2 up; x, y in sensor units 0..8134, 0..5206. */
    @JvmStatic external fun touch(finger: Int, phase: Int, x: Int, y: Int, ts: Int)
    @JvmStatic external fun touchFrame(ts: Int)
    @JvmStatic external fun mouseMove(dx: Int, dy: Int)
    @JvmStatic external fun mouseScroll(dx: Int, dy: Int)
    /** Mouse buttons: 0 left, 1 right, 2 middle. */
    @JvmStatic external fun mouseButton(button: Int, down: Boolean)
    /** A Linux key code (KEY_A = 30), as the Mac's keyboard. */
    @JvmStatic external fun key(code: Int, down: Boolean)

    /** Host <-> Guest clipboard bridge (over 10.0.2.4 WebDAV /.trilith/clipboard). */
    @JvmStatic external fun shareSetClipboard(text: String)
    @JvmStatic external fun shareTakeClipboard(): String?

    /** Fill [bitmap] directly with the next frame; returns new generation, 0 if unchanged, or -1 (writing [outDims]) if resize needed. */
    @JvmStatic external fun fillFrame(bitmap: android.graphics.Bitmap?, previousGeneration: Long, outDims: IntArray): Long

    /** Present the next frame directly into a SurfaceView's Surface; returns new generation or 0 if unchanged. */
    @JvmStatic external fun presentSurface(surface: android.view.Surface, previousGeneration: Long, outDims: IntArray): Long

    /** Block until a newer GPU frame or cursor update is ready, or [timeoutMs] elapses. */
    @JvmStatic external fun waitFrame(previousGeneration: Long, timeoutMs: Int): Boolean

    /** Wake any thread blocked in [waitFrame] (called on pause, stop, or surface teardown). */
    @JvmStatic external fun wakeFrame()

    /** Release any active Vulkan surface/swapchain before Android destroys the Surface. */
    @JvmStatic external fun releaseSurface()

    /** Release cached GPU pools and shader caches when Android signals memory pressure. */
    @JvmStatic external fun trimMemory(aggressive: Boolean)
}

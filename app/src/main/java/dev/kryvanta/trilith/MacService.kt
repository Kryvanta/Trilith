// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Process
import android.util.Log
import dev.kryvanta.trilith.privilege.TrilithPrivilegeManager
import java.io.File
import java.util.concurrent.Executors
import kotlin.concurrent.thread

/**
 * Keeps the process in the foreground while a Mac runs: Android's low-memory killer stops background
 * apps, and a virtual Mac holds gigabytes. The Mac itself runs on the engine's own threads.
 */
class MacService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        ensureChannel(this)
        val st = TrilithCore.state()
        startForeground(1, buildNotification(this, paused = st == 4), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        val dir = intent?.getStringExtra(EXTRA_DIR)
        if (dir != null && (st == 0 || st == 2)) {
            cancelPendingPause()
            autoPausedInBackground = false
            lastError = null
            thread(name = "Trilith root boost", isDaemon = true) {
                TrilithPrivilegeManager.applyRootVmBoost(Process.myPid())
            }
            val ramMb = intent.getIntExtra(EXTRA_RAM, MacConfig.defaultRamMb(this))
            val cpus = intent.getIntExtra(EXTRA_CPUS, 2)
            val displayW = intent.getIntExtra(EXTRA_DISPLAY_WIDTH, 0)
            val displayH = intent.getIntExtra(EXTRA_DISPLAY_HEIGHT, 0)
            val snapPath = intent.getStringExtra(EXTRA_SNAPSHOT_PATH)
            val snapIdent = intent.getStringExtra(EXTRA_SNAPSHOT_IDENT)
            activeDisplayW = displayW
            activeDisplayH = displayH
            val appCtx = applicationContext
            lifecycleExecutor.execute {
                val cur = TrilithCore.state()
                if (cur != 0 && cur != 2) return@execute
                MacConfig.syncBundledShaders(appCtx)
                syncAmbrosia(appCtx, File(dir))
                AppUpdates.recordVmMemory(appCtx, "Mac boot", ramMb, cpus)
                val err = if (!snapPath.isNullOrEmpty() && !snapIdent.isNullOrEmpty()) {
                    TrilithCore.resumeSnapshot(dir, ramMb, cpus, displayW, displayH, snapPath, snapIdent)
                } else {
                    TrilithCore.boot(dir, ramMb, cpus, displayW, displayH)
                }
                lastError = err
                if (err != null) stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    /**
     * The experimental GPU: with its flag on, Ambrosia.bin and its Ambrosia.cpio bundle go beside the disk, so the
     * Mac boots through Ambrosia with reims-vgpu instead of AVPBooter (trilith_jni.c, engine/host/vm.c); with it off
     * they are removed. They come from the APK (packaged with -Preims), or from the app's shared folder when there
     * (adb push), which lets a firmware or bundle be tried without a rebuild.
     */
    private fun syncAmbrosia(ctx: Context, macDir: File) {
        val enabled = File(macDir, MacConfig.EXPERIMENTAL_GPU_FLAG).exists()
        val shared = ctx.getExternalFilesDir(null)
        for (name in listOf("Ambrosia.bin", "Ambrosia.cpio")) {
            val dst = File(macDir, name)
            if (!enabled) {
                if (dst.exists()) dst.delete()
                continue
            }
            runCatching {
                val src = shared?.let { File(it, name) }?.takeIf { it.isFile }
                if (src != null) src.copyTo(dst, overwrite = true)
                else ctx.assets.open("ambrosia/$name").use { input -> dst.outputStream().use { input.copyTo(it) } }
            }.onFailure {
                Log.w("MacService", "Cannot place $name: ${it.message}")
                dst.delete()
            }
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        trimMemoryAsync(level)
    }

    override fun onLowMemory() {
        super.onLowMemory()
        trimMemoryAsync(ComponentCallbacks2.TRIM_MEMORY_BACKGROUND, forceAggressive = true)
    }

    override fun onDestroy() {
        cancelPendingPause()
        autoPausedInBackground = false
        val st = TrilithCore.state()
        if (st == 1 || st == 3 || st == 4) TrilithCore.stop()
        super.onDestroy()
    }

    companion object {
        const val CHANNEL = "mac"
        const val EXTRA_DIR = "dir"
        const val EXTRA_RAM = "ram"
        const val EXTRA_CPUS = "cpus"
        const val EXTRA_DISPLAY_WIDTH = "displayWidth"
        const val EXTRA_DISPLAY_HEIGHT = "displayHeight"
        const val EXTRA_SNAPSHOT_PATH = "snapshotPath"
        const val EXTRA_SNAPSHOT_IDENT = "snapshotIdent"
        private const val BACKGROUND_PAUSE_DELAY_MS = 3000L

        @Volatile var lastError: String? = null
        @Volatile private var appInForeground = false
        @Volatile var autoPausedInBackground = false
            private set
        @Volatile var suspending = false
            private set
        @Volatile var activeDisplayW = 0
            private set
        @Volatile var activeDisplayH = 0
            private set
        @Volatile private var foregroundCallback: (() -> Unit)? = null

        private val mainHandler = Handler(Looper.getMainLooper())
        private val pauseLock = Any()
        private var pendingPauseRunnable: Runnable? = null
        private val lifecycleExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "Trilith lifecycle").apply { isDaemon = true }
        }

        private fun ensureChannel(context: Context) {
            val nm = context.getSystemService(NotificationManager::class.java)
            nm.createNotificationChannel(NotificationChannel(CHANNEL, "Running Mac", NotificationManager.IMPORTANCE_LOW))
        }

        private fun buildNotification(context: Context, paused: Boolean): Notification {
            val launchIntent = Intent(context, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
            }
            val pi = PendingIntent.getActivity(
                context,
                0,
                launchIntent,
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
            )
            return Notification.Builder(context, CHANNEL)
                .setContentTitle(if (paused) "Mac paused in background" else "A Mac is running")
                .setContentText(
                    if (paused) "CPUs paused to save battery. Tap to resume."
                    else "Tap to open display"
                )
                .setSmallIcon(
                    if (paused) android.R.drawable.ic_media_pause
                    else android.R.drawable.ic_media_play
                )
                .setContentIntent(pi)
                .setOngoing(true)
                .build()
        }

        private fun updateNotification(context: Context, paused: Boolean) {
            runCatching {
                ensureChannel(context)
                context.getSystemService(NotificationManager::class.java)
                    .notify(1, buildNotification(context, paused))
            }.onFailure { e ->
                android.util.Log.w("MacService", "Failed to update notification: ${e.message}")
            }
        }

        fun cancelPendingPause() {
            synchronized(pauseLock) {
                pendingPauseRunnable?.let { mainHandler.removeCallbacks(it) }
                pendingPauseRunnable = null
            }
        }

        @Suppress("DEPRECATION")
        fun trimMemoryAsync(level: Int, forceAggressive: Boolean = false) {
            if (!forceAggressive && level < ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) return
            val st = TrilithCore.state()
            if (st != 1 && st != 4) return
            val aggressive = forceAggressive ||
                level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
                level >= ComponentCallbacks2.TRIM_MEMORY_MODERATE
            lifecycleExecutor.execute {
                val cur = TrilithCore.state()
                if (cur == 1 || cur == 4) {
                    runCatching { TrilithCore.trimMemory(aggressive) }
                }
            }
        }

        fun onBackground(context: Context, enabled: Boolean) {
            appInForeground = false
            foregroundCallback = null
            cancelPendingPause()
            if (suspending || !enabled || TrilithCore.state() != 1) return
            val appCtx = context.applicationContext
            val task = Runnable {
                synchronized(pauseLock) { pendingPauseRunnable = null }
                lifecycleExecutor.execute {
                    if (!appInForeground && TrilithCore.state() == 1) {
                        val err = TrilithCore.pause()
                        if (err == null && TrilithCore.state() == 4) {
                            autoPausedInBackground = true
                            updateNotification(appCtx, paused = true)
                        }
                    }
                    if (appInForeground && TrilithCore.state() == 4) {
                        val resumed = TrilithCore.resume()
                        autoPausedInBackground = !resumed
                        updateNotification(appCtx, paused = !resumed)
                        if (resumed) foregroundCallback?.let { mainHandler.post(it) }
                    }
                }
            }
            synchronized(pauseLock) {
                pendingPauseRunnable = task
                mainHandler.postDelayed(task, BACKGROUND_PAUSE_DELAY_MS)
            }
        }

        fun onForeground(context: Context, onResumed: (() -> Unit)? = null) {
            appInForeground = true
            foregroundCallback = onResumed
            cancelPendingPause()
            if (TrilithCore.state() == 4 || autoPausedInBackground) {
                resumeNow(context, onResumed)
            }
        }

        fun resumeNow(context: Context, onResumed: (() -> Unit)? = null) {
            appInForeground = true
            foregroundCallback = onResumed
            cancelPendingPause()
            val appCtx = context.applicationContext
            lifecycleExecutor.execute {
                if (TrilithCore.state() == 4) {
                    val ok = TrilithCore.resume()
                    if (ok) {
                        autoPausedInBackground = false
                        updateNotification(appCtx, paused = false)
                    }
                } else {
                    autoPausedInBackground = false
                }
                if (onResumed != null) mainHandler.post(onResumed)
            }
        }

        fun pauseNow(context: Context, onPaused: ((String?) -> Unit)? = null) {
            cancelPendingPause()
            val appCtx = context.applicationContext
            lifecycleExecutor.execute {
                val err = if (TrilithCore.state() == 1) TrilithCore.pause() else null
                if (TrilithCore.state() == 4) {
                    updateNotification(appCtx, paused = true)
                }
                if (onPaused != null) mainHandler.post { onPaused(err) }
            }
        }

        fun suspendNow(
            context: Context,
            snapshotPath: String,
            ident: String,
            onDone: (String?) -> Unit
        ) {
            suspending = true
            cancelPendingPause()
            val appCtx = context.applicationContext
            lifecycleExecutor.execute {
                var err: String? = "No Mac is running."
                try {
                    val st = TrilithCore.state()
                    if (st == 1 || st == 4) {
                        err = TrilithCore.suspend(snapshotPath, ident)
                        if (err == null) {
                            autoPausedInBackground = false
                            TrilithCore.stop()
                            appCtx.stopService(Intent(appCtx, MacService::class.java))
                        }
                    }
                } catch (t: Throwable) {
                    err = t.message ?: "Suspend failed."
                } finally {
                    suspending = false
                    mainHandler.post { onDone(err) }
                }
            }
        }
    }
}

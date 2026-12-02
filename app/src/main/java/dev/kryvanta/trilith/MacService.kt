// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder

/**
 * Keeps the process in the foreground while a Mac runs: Android's low-memory killer stops background
 * apps, and a virtual Mac holds gigabytes. The Mac itself runs on the engine's own threads.
 */
class MacService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, "Running Mac", NotificationManager.IMPORTANCE_LOW))
        val n = Notification.Builder(this, CHANNEL)
            .setContentTitle("A Mac is running")
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setOngoing(true)
            .build()
        startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        val dir = intent?.getStringExtra(EXTRA_DIR)
        if (dir != null && TrilithCore.state() != 1) {
            Thread {
                MacConfig.syncBundledShaders(this@MacService)
                lastError = TrilithCore.boot(
                    dir,
                    intent.getIntExtra(EXTRA_RAM, 4096),
                    intent.getIntExtra(EXTRA_CPUS, 4),
                    intent.getIntExtra(EXTRA_DISPLAY_WIDTH, 0),
                    intent.getIntExtra(EXTRA_DISPLAY_HEIGHT, 0)
                )
                if (lastError != null) stopSelf()
            }.start()
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        if (TrilithCore.state() == 1) TrilithCore.stop()
        super.onDestroy()
    }

    companion object {
        const val CHANNEL = "mac"
        const val EXTRA_DIR = "dir"
        const val EXTRA_RAM = "ram"
        const val EXTRA_CPUS = "cpus"
        const val EXTRA_DISPLAY_WIDTH = "displayWidth"
        const val EXTRA_DISPLAY_HEIGHT = "displayHeight"
        @Volatile var lastError: String? = null
    }
}

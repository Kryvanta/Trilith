// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.Presentation
import android.content.Context
import android.content.pm.ActivityInfo
import android.graphics.Color
import android.graphics.PixelFormat
import android.view.Display
import android.view.Gravity
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.Window
import android.view.WindowManager
import android.widget.FrameLayout
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Direct zero-copy sRGB SurfaceView output on an external HDMI / USB-C DisplayPort presentation display.
 * Uses ANativeWindow + ADATASPACE_SRGB instead of HWUI Bitmap composition so external HDR/WCG monitors
 * preserve full sRGB contrast (no washed-out dimming), prefer >=60Hz modes, and match frame pacing.
 */
class MacPresentation(
    context: Context,
    display: Display,
    private val onSurfaceChanged: () -> Unit
) : Presentation(context, display, android.R.style.Theme_DeviceDefault_NoActionBar_Fullscreen) {

    private lateinit var root: FrameLayout
    private lateinit var surfaceView: SurfaceView
    @Volatile var activeSurface: Surface? = null
        private set
    private var guestW = 1280
    private var guestH = 720

    override fun onCreate(savedInstanceState: android.os.Bundle?) {
        super.onCreate(savedInstanceState)
        window?.let { win ->
            win.colorMode = ActivityInfo.COLOR_MODE_DEFAULT
            win.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            applyOptimalDisplayMode(win, display)
        }
        root = FrameLayout(context).apply {
            setBackgroundColor(Color.BLACK)
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> updateAspectLayout() }
        }
        surfaceView = SurfaceView(context).apply {
            holder.setFormat(PixelFormat.OPAQUE)
            holder.addCallback(object : SurfaceHolder.Callback {
                override fun surfaceCreated(holder: SurfaceHolder) {
                    activeSurface = holder.surface
                    onSurfaceChanged()
                }

                override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                    activeSurface = holder.surface
                    onSurfaceChanged()
                }

                override fun surfaceDestroyed(holder: SurfaceHolder) {
                    activeSurface = null
                    runCatching { TrilithCore.releaseSurface() }
                    onSurfaceChanged()
                }
            })
        }
        root.addView(surfaceView, FrameLayout.LayoutParams(-1, -1, Gravity.CENTER))
        setContentView(root)
    }

    fun updateGuestSize(w: Int, h: Int) {
        if (w <= 0 || h <= 0) return
        if (w != guestW || h != guestH) {
            guestW = w
            guestH = h
            updateAspectLayout()
        }
    }

    private fun updateAspectLayout() {
        if (!::root.isInitialized || !::surfaceView.isInitialized) return
        val rw = root.width
        val rh = root.height
        if (rw <= 0 || rh <= 0 || guestW <= 0 || guestH <= 0) return
        val scale = min(rw.toFloat() / guestW.toFloat(), rh.toFloat() / guestH.toFloat())
        val tw = (guestW * scale).roundToInt().coerceAtLeast(1)
        val th = (guestH * scale).roundToInt().coerceAtLeast(1)
        val lp = surfaceView.layoutParams as FrameLayout.LayoutParams
        if (lp.width != tw || lp.height != th) {
            lp.width = tw
            lp.height = th
            lp.gravity = Gravity.CENTER
            surfaceView.layoutParams = lp
        }
    }

    companion object {
        private const val MIN_HIGH_REFRESH_HZ = 58f

        internal fun applyOptimalDisplayMode(window: Window, display: Display?) {
            display ?: return
            val modes = runCatching { display.supportedModes }.getOrNull() ?: return
            val validModes = modes.filter { it.physicalWidth > 0 && it.physicalHeight > 0 }
            if (validModes.isEmpty()) return

            val highRefresh = validModes.filter { it.refreshRate >= MIN_HIGH_REFRESH_HZ }
            val candidates = highRefresh.ifEmpty { validModes }
            val best = candidates.maxWithOrNull { a, b ->
                val hzCmp = a.refreshRate.compareTo(b.refreshRate)
                if (hzCmp != 0) return@maxWithOrNull hzCmp
                val aFhd = a.physicalWidth <= 1920 && a.physicalHeight <= 1080
                val bFhd = b.physicalWidth <= 1920 && b.physicalHeight <= 1080
                if (aFhd != bFhd) return@maxWithOrNull if (aFhd) 1 else -1
                val aPixels = a.physicalWidth.toLong() * a.physicalHeight.toLong()
                val bPixels = b.physicalWidth.toLong() * b.physicalHeight.toLong()
                if (aFhd) aPixels.compareTo(bPixels) else bPixels.compareTo(aPixels)
            } ?: return

            runCatching {
                window.attributes = window.attributes.apply {
                    preferredDisplayModeId = best.modeId
                }
            }
        }
    }
}

// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.Presentation
import android.content.Context
import android.content.pm.ActivityInfo
import android.graphics.Color
import android.view.Display
import android.view.Gravity
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.widget.FrameLayout
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Direct zero-copy sRGB SurfaceView output on an external HDMI / USB-C DisplayPort presentation display.
 * Uses ANativeWindow + ADATASPACE_SRGB instead of HWUI Bitmap composition so external HDR/WCG monitors
 * preserve full sRGB contrast (no washed-out dimming) and match internal 60Hz frame pacing.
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
        window?.colorMode = ActivityInfo.COLOR_MODE_DEFAULT
        root = FrameLayout(context).apply {
            setBackgroundColor(Color.BLACK)
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> updateAspectLayout() }
        }
        surfaceView = SurfaceView(context).apply {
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
}

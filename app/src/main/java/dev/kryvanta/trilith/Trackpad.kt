// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.os.Handler
import android.os.Looper
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * The phone's screen as the Mac's Magic Trackpad 2: each finger goes to the guest, whose own multitouch
 * driver does the pointing, scrolling and gestures. As on iOS: a quick tap clicks, a two-finger tap
 * right-clicks, a four-finger tap reveals hidden controls, and a finger held still presses the button
 * so moving it drags.
 */
class Trackpad : View.OnTouchListener {
    var onFourFingerTap: (() -> Unit)? = null
    var onFirstInteraction: (() -> Unit)? = null

    private val ids = HashMap<Int, Int>() // Android pointer id -> the pad's finger 1..15
    private val positions = HashMap<Int, Pair<Float, Float>>()
    private var started = 0L
    private var travelled = 0f
    private var mostFingers = 0
    private var holding = false
    private var interacted = false
    private var mouseX = Float.NaN
    private var mouseY = Float.NaN
    private var mouseButtons = 0
    private var wheelX = 0f
    private var wheelY = 0f
    private var pendingClickButton = -1
    private var pendingClickRelease: Runnable? = null
    private val ui = Handler(Looper.getMainLooper())
    private val hold = Runnable {
        if (ids.size == 1 && travelled < TAP_DISTANCE) {
            holding = true
            TrilithCore.mouseButton(0, true)
        }
    }

    /** One scale for both axes: the view maps to a centred part of the sensor. */
    private fun sensor(v: View, x: Float, y: Float): Pair<Int, Int> {
        val w = max(v.width.toFloat(), 1f)
        val h = max(v.height.toFloat(), 1f)
        val scale = min(SENSOR_W / w, SENSOR_H / h)
        val sx = (x - w / 2) * scale + SENSOR_W / 2
        val sy = (y - h / 2) * scale + SENSOR_H / 2
        return Pair(sx.coerceIn(0f, SENSOR_W).toInt(), sy.coerceIn(0f, SENSOR_H).toInt())
    }

    override fun onTouch(v: View, e: MotionEvent): Boolean {
        if (e.pointerCount == 0) return false
        if (e.getToolType(0) == MotionEvent.TOOL_TYPE_MOUSE) return onMouse(e)
        if (!interacted && e.actionMasked == MotionEvent.ACTION_DOWN) {
            interacted = true
            onFirstInteraction?.invoke()
        }
        val ts = e.eventTime.toInt()
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> {
                if (ids.isEmpty()) {
                    started = e.eventTime
                    travelled = 0f
                    mostFingers = 0
                    positions.clear()
                }
                val i = e.actionIndex
                val id = (1..15).firstOrNull { it !in ids.values } ?: return true
                ids[e.getPointerId(i)] = id
                positions[e.getPointerId(i)] = Pair(e.getX(i), e.getY(i))
                val (x, y) = sensor(v, e.getX(i), e.getY(i))
                TrilithCore.touch(id, 0, x, y, ts)
                TrilithCore.touchFrame(ts)
                mostFingers = max(mostFingers, ids.size)
                ui.removeCallbacks(hold)
                if (ids.size >= 2) {
                    if (holding) {
                        holding = false
                        TrilithCore.mouseButton(0, false)
                    }
                } else {
                    ui.postDelayed(hold, HOLD_MS)
                }
            }
            MotionEvent.ACTION_MOVE -> {
                for (i in 0 until e.pointerCount) {
                    val pointer = e.getPointerId(i)
                    val id = ids[pointer] ?: continue
                    positions[pointer]?.let { (oldX, oldY) ->
                        travelled += abs(e.getX(i) - oldX) + abs(e.getY(i) - oldY)
                    }
                    positions[pointer] = Pair(e.getX(i), e.getY(i))
                    val (x, y) = sensor(v, e.getX(i), e.getY(i))
                    TrilithCore.touch(id, 1, x, y, ts)
                }
                TrilithCore.touchFrame(ts)
                if (travelled >= TAP_DISTANCE && !holding) ui.removeCallbacks(hold)
            }
            MotionEvent.ACTION_POINTER_UP, MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val lifted = if (e.actionMasked == MotionEvent.ACTION_CANCEL) ids.keys.toList() else listOf(e.getPointerId(e.actionIndex))
                for (p in lifted) {
                    positions.remove(p)
                    ids.remove(p)?.let { TrilithCore.touch(it, 2, 0, 0, ts) }
                }
                TrilithCore.touchFrame(ts)
                if (ids.isEmpty()) {
                    ui.removeCallbacks(hold)
                    val quick = e.eventTime - started < TAP_MS
                    val still = travelled < TAP_DISTANCE
                    when {
                        holding -> {
                            holding = false
                            TrilithCore.mouseButton(0, false)
                            Keys.StickyKeys.releaseAll()
                        }
                        e.actionMasked != MotionEvent.ACTION_CANCEL && quick && still && mostFingers == 1 -> click(0)
                        e.actionMasked != MotionEvent.ACTION_CANCEL && quick && still && mostFingers == 2 -> click(1)
                        e.actionMasked != MotionEvent.ACTION_CANCEL && quick && still && mostFingers >= 4 -> onFourFingerTap?.invoke()
                    }
                }
            }
        }
        return true
    }

    fun onMouse(e: MotionEvent): Boolean {
        if (e.pointerCount == 0 || e.getToolType(0) != MotionEvent.TOOL_TYPE_MOUSE) return false
        when (e.actionMasked) {
            MotionEvent.ACTION_HOVER_ENTER, MotionEvent.ACTION_HOVER_EXIT, MotionEvent.ACTION_CANCEL -> {
                mouseX = Float.NaN
                mouseY = Float.NaN
            }
            MotionEvent.ACTION_HOVER_MOVE, MotionEvent.ACTION_MOVE -> {
                if (!mouseX.isNaN()) {
                    val dx = (e.x - mouseX).roundToInt()
                    val dy = (e.y - mouseY).roundToInt()
                    if (dx != 0 || dy != 0) {
                        TrilithCore.mouseMove(dx, dy)
                        mouseX += dx
                        mouseY += dy
                    }
                } else {
                    mouseX = e.x
                    mouseY = e.y
                }
            }
            MotionEvent.ACTION_SCROLL -> {
                wheelX += e.getAxisValue(MotionEvent.AXIS_HSCROLL)
                wheelY += e.getAxisValue(MotionEvent.AXIS_VSCROLL)
                val dx = wheelX.toInt()
                val dy = wheelY.toInt()
                if (dx != 0 || dy != 0) {
                    TrilithCore.mouseScroll(dx, dy)
                    wheelX -= dx
                    wheelY -= dy
                }
            }
        }
        val buttons = if (e.actionMasked == MotionEvent.ACTION_CANCEL) 0 else e.buttonState
        for (button in 0..2) {
            val mask = 1 shl button
            if ((mouseButtons xor buttons) and mask != 0) TrilithCore.mouseButton(button, buttons and mask != 0)
        }
        mouseButtons = buttons
        return true
    }

    fun releaseInputs() {
        ui.removeCallbacks(hold)
        flushPendingClickRelease()
        if (holding) {
            holding = false
            TrilithCore.mouseButton(0, false)
        }
        if (mouseButtons != 0) {
            for (button in 0..2) {
                if ((mouseButtons and (1 shl button)) != 0) {
                    TrilithCore.mouseButton(button, false)
                }
            }
            mouseButtons = 0
        }
        ids.clear()
        positions.clear()
        mouseX = Float.NaN
        mouseY = Float.NaN
        Keys.StickyKeys.releaseAll()
    }

    fun release() {
        releaseInputs()
    }

    private fun flushPendingClickRelease() {
        val pending = pendingClickRelease ?: return
        ui.removeCallbacks(pending)
        pendingClickRelease = null
        val btn = pendingClickButton
        pendingClickButton = -1
        if (btn >= 0) {
            TrilithCore.mouseButton(btn, false)
            Keys.StickyKeys.releaseAll()
        }
    }

    private fun click(button: Int) {
        flushPendingClickRelease()
        if (button == 1) {
            TrilithCore.mouseButton(button, true)
            TrilithCore.mouseButton(button, false)
            Keys.StickyKeys.releaseAll()
            return
        }
        TrilithCore.mouseButton(button, true)
        pendingClickButton = button
        val r = Runnable {
            if (pendingClickButton == button) {
                pendingClickButton = -1
                pendingClickRelease = null
                TrilithCore.mouseButton(button, false)
                Keys.StickyKeys.releaseAll()
            }
        }
        pendingClickRelease = r
        ui.postDelayed(r, 12L)
    }

    companion object {
        const val SENSOR_W = 8134f
        const val SENSOR_H = 5206f
        const val TAP_MS = 300L
        const val HOLD_MS = 450L
        const val TAP_DISTANCE = 24f // px; Android screens are denser than iOS points
    }
}

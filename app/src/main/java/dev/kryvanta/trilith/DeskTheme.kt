// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import kotlin.math.roundToInt

/** Pure Dark surfaces with the blue and status colors used by the phone controllers. */
object Desk {
    const val PAGE = 0xFF000000.toInt()
    const val CARD = 0xFF101010.toInt()
    const val RAISED = 0xFF212121.toInt()
    const val TEXT = 0xFFFFFFFF.toInt()
    const val DIM = 0xFFABABAB.toInt()
    const val FAINT = 0xFF8E8E8E.toInt()
    const val ACCENT = 0xFF0A84FF.toInt()
    const val ACCENT_LIGHT = 0xFF409CFF.toInt()
    const val ON_ACCENT = 0xFF000000.toInt()
    const val ACCENT_BG = 0x220A84FF
    const val GOOD = 0xFF30D158.toInt()
    const val GOOD_BG = 0x2230D158
    const val WARN = 0xFFFF9F0A.toInt()
    const val WARN_BG = 0x22FF9F0A
    const val BAD = 0xFFFF453A.toInt()
    const val BAD_BG = 0x22FF453A
    const val HAIRLINE = 0xFF262626.toInt()
    const val GLASS_BG = 0xEA101010.toInt()
    const val CONTROL_FILL = 0xFF292929.toInt()
    const val CONTROL_ICON = 0xBFFFFFFF.toInt()
    // Shared radius scale (dp), same values as Olyvexis DeskRadius and iDesk DeskStyle.
    const val R_SMALL = 8f
    const val R_CONTROL = 12f
    const val R_SECTION = 16f
    const val R_CARD = 22f
    const val PAD_RADIUS = R_CARD
    const val CONTROL_SIZE = 42f

    fun dp(ctx: Context, value: Float): Int =
        (value * ctx.resources.displayMetrics.density + 0.5f).roundToInt()

    fun dpf(ctx: Context, value: Float): Float =
        value * ctx.resources.displayMetrics.density

    fun cardBg(
        ctx: Context,
        radiusDp: Float = R_CARD,
        fill: Int = CARD,
        stroke: Int = HAIRLINE,
        strokeWidthDp: Float = 1f
    ): GradientDrawable = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = dpf(ctx, radiusDp)
        setColor(fill)
        if (stroke != 0 && strokeWidthDp > 0f) {
            setStroke(dp(ctx, strokeWidthDp).coerceAtLeast(1), stroke)
        }
    }

    fun capsuleBg(
        ctx: Context,
        fill: Int = ACCENT,
        stroke: Int = 0,
        rippleColor: Int = 0x33FFFFFF
    ): Drawable {
        val base = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dpf(ctx, 999f)
            setColor(fill)
            if (stroke != 0) setStroke(dp(ctx, 1f).coerceAtLeast(1), stroke)
        }
        return RippleDrawable(ColorStateList.valueOf(rippleColor), base, base)
    }

    fun roundedRipple(
        ctx: Context,
        radiusDp: Float = R_CONTROL,
        fill: Int = RAISED,
        stroke: Int = 0,
        rippleColor: Int = 0x33FFFFFF
    ): Drawable {
        val base = cardBg(ctx, radiusDp, fill, stroke, if (stroke != 0) 1f else 0f)
        return RippleDrawable(ColorStateList.valueOf(rippleColor), base, base)
    }
}

/** Minimal geometric vector icons for Trilith's Monolith UI. */
object DeskIcons {
    enum class Kind {
        TRILITH, MAC, PLAY, SETTINGS, DOWNLOAD, EYE_SLASH, KEYBOARD, ZOOM_IN, ZOOM_OUT,
        INFO, POWER, CHEVRON_RIGHT, CLIPBOARD, HIDE_KEYBOARD, SLIDERS
    }

    fun icon(ctx: Context, kind: Kind, sizeDp: Float = 20f, tint: Int = Desk.TEXT): Drawable =
        VectorIcon(kind, Desk.dp(ctx, sizeDp), tint)

    private class VectorIcon(
        private val kind: Kind,
        private val px: Int,
        private val tint: Int
    ) : Drawable() {
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = tint
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }
        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = tint
            style = Paint.Style.FILL
        }

        override fun getIntrinsicWidth(): Int = px
        override fun getIntrinsicHeight(): Int = px

        override fun draw(canvas: Canvas) {
            val b = bounds
            val s = minOf(b.width(), b.height()).toFloat()
            if (s <= 0f) return
            val cx = b.exactCenterX()
            val cy = b.exactCenterY()
            val u = s / 24f
            strokePaint.strokeWidth = 1.75f * u

            canvas.save()
            canvas.translate(cx - 12f * u, cy - 12f * u)
            when (kind) {
                Kind.TRILITH -> {
                    canvas.drawRoundRect(RectF(3f * u, 3.5f * u, 21f * u, 8.2f * u), 1.6f * u, 1.6f * u, fillPaint)
                    canvas.drawRoundRect(RectF(4.2f * u, 10.2f * u, 9.6f * u, 20.5f * u), 1.4f * u, 1.4f * u, fillPaint)
                    canvas.drawRoundRect(RectF(14.4f * u, 10.2f * u, 19.8f * u, 20.5f * u), 1.4f * u, 1.4f * u, fillPaint)
                }
                Kind.MAC -> {
                    canvas.drawRoundRect(RectF(1f * u, 4f * u, 23f * u, 17f * u), 2f * u, 2f * u, strokePaint)
                    canvas.drawLine(8f * u, 21f * u, 16f * u, 21f * u, strokePaint)
                    canvas.drawLine(12f * u, 17f * u, 12f * u, 21f * u, strokePaint)
                }
                Kind.PLAY -> {
                    val p = Path().apply {
                        moveTo(7f * u, 4.5f * u)
                        lineTo(19.5f * u, 12f * u)
                        lineTo(7f * u, 19.5f * u)
                        close()
                    }
                    canvas.drawPath(p, fillPaint)
                }
                Kind.SETTINGS -> {
                    canvas.drawCircle(12f * u, 12f * u, 3f * u, strokePaint)
                    val pts = floatArrayOf(
                        19.4f, 15f, 21f, 16.2f, 19f, 19.7f, 17.1f, 18.9f, 14.5f, 20.4f, 14f, 22.3f,
                        10f, 22.3f, 9.5f, 20.4f, 6.9f, 18.9f, 5f, 19.7f, 3f, 16.2f, 4.6f, 15f,
                        4.6f, 9f, 3f, 7.8f, 5f, 4.3f, 6.9f, 5.1f, 9.5f, 3.6f, 10f, 1.7f,
                        14f, 1.7f, 14.5f, 3.6f, 17.1f, 5.1f, 19f, 4.3f, 21f, 7.8f, 19.4f, 9f
                    )
                    val p = Path().apply {
                        moveTo(pts[0] * u, pts[1] * u)
                        for (i in 2 until pts.size step 2) lineTo(pts[i] * u, pts[i + 1] * u)
                        close()
                    }
                    canvas.drawPath(p, strokePaint)
                }
                Kind.SLIDERS -> {
                    canvas.drawLine(4f * u, 7f * u, 20f * u, 7f * u, strokePaint)
                    canvas.drawLine(4f * u, 12f * u, 20f * u, 12f * u, strokePaint)
                    canvas.drawLine(4f * u, 17f * u, 20f * u, 17f * u, strokePaint)
                    canvas.drawCircle(9f * u, 7f * u, 2f * u, fillPaint)
                    canvas.drawCircle(15f * u, 12f * u, 2f * u, fillPaint)
                    canvas.drawCircle(10f * u, 17f * u, 2f * u, fillPaint)
                }
                Kind.DOWNLOAD -> {
                    canvas.drawCircle(12f * u, 12f * u, 9f * u, strokePaint)
                    canvas.drawLine(12f * u, 7.5f * u, 12f * u, 15.5f * u, strokePaint)
                    val p = Path().apply {
                        moveTo(8.5f * u, 12.5f * u)
                        lineTo(12f * u, 16f * u)
                        lineTo(15.5f * u, 12.5f * u)
                    }
                    canvas.drawPath(p, strokePaint)
                }
                Kind.EYE_SLASH -> {
                    val p = Path().apply {
                        moveTo(3f * u, 12f * u)
                        quadTo(12f * u, 4.5f * u, 21f * u, 12f * u)
                        quadTo(12f * u, 19.5f * u, 3f * u, 12f * u)
                    }
                    canvas.drawPath(p, strokePaint)
                    canvas.drawCircle(12f * u, 12f * u, 2.4f * u, fillPaint)
                    canvas.drawLine(4.5f * u, 4.5f * u, 19.5f * u, 19.5f * u, strokePaint)
                }
                Kind.KEYBOARD -> {
                    canvas.drawRoundRect(RectF(1f * u, 6f * u, 23f * u, 18f * u), 2f * u, 2f * u, strokePaint)
                    for ((x0, x1) in listOf(5f to 7f, 10f to 12f, 15f to 17f, 19f to 19.5f)) {
                        canvas.drawLine(x0 * u, 10f * u, x1 * u, 10f * u, strokePaint)
                    }
                    canvas.drawLine(7f * u, 14f * u, 17f * u, 14f * u, strokePaint)
                }
                Kind.ZOOM_IN, Kind.ZOOM_OUT -> {
                    canvas.drawCircle(10.5f * u, 10.5f * u, 6f * u, strokePaint)
                    canvas.drawLine(15f * u, 15f * u, 20f * u, 20f * u, strokePaint)
                    canvas.drawLine(8f * u, 10.5f * u, 13f * u, 10.5f * u, strokePaint)
                    if (kind == Kind.ZOOM_IN) {
                        canvas.drawLine(10.5f * u, 8f * u, 10.5f * u, 13f * u, strokePaint)
                    }
                }
                Kind.INFO -> {
                    canvas.drawCircle(12f * u, 12f * u, 9.5f * u, strokePaint)
                    canvas.drawLine(12f * u, 11f * u, 12f * u, 16.5f * u, strokePaint)
                    canvas.drawLine(12f * u, 7.5f * u, 12f * u, 7.7f * u, strokePaint)
                }
                Kind.POWER -> {
                    canvas.drawArc(RectF(4.5f * u, 4.5f * u, 19.5f * u, 19.5f * u), -55f, 290f, false, strokePaint)
                    canvas.drawLine(12f * u, 3.5f * u, 12f * u, 11.5f * u, strokePaint)
                }
                Kind.CHEVRON_RIGHT -> {
                    val p = Path().apply {
                        moveTo(9f * u, 6f * u)
                        lineTo(15f * u, 12f * u)
                        lineTo(9f * u, 18f * u)
                    }
                    canvas.drawPath(p, strokePaint)
                }
                Kind.CLIPBOARD -> {
                    canvas.drawRoundRect(RectF(5.5f * u, 5f * u, 18.5f * u, 20f * u), 2f * u, 2f * u, strokePaint)
                    canvas.drawRoundRect(RectF(9f * u, 3f * u, 15f * u, 6.5f * u), 1f * u, 1f * u, strokePaint)
                }
                Kind.HIDE_KEYBOARD -> {
                    canvas.drawRoundRect(RectF(4f * u, 5f * u, 20f * u, 13.5f * u), 2f * u, 2f * u, strokePaint)
                    val p = Path().apply {
                        moveTo(8.5f * u, 16.5f * u)
                        lineTo(12f * u, 20f * u)
                        lineTo(15.5f * u, 16.5f * u)
                    }
                    canvas.drawPath(p, strokePaint)
                }
            }
            canvas.restore()
        }

        override fun setAlpha(alpha: Int) {
            strokePaint.alpha = alpha
            fillPaint.alpha = alpha
        }

        override fun setColorFilter(cf: ColorFilter?) {
            strokePaint.colorFilter = cf
            fillPaint.colorFilter = cf
        }

        @Deprecated("Deprecated in Java")
        override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
    }
}

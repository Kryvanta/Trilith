// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith.ui

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.Outline
import android.graphics.Typeface
import android.graphics.drawable.RippleDrawable
import android.view.View
import android.view.ViewOutlineProvider
import android.widget.LinearLayout
import android.widget.TextView
import java.util.Locale
import kotlin.math.roundToInt

/** Kryvanta VM Suite solid matte palette (Kryvanta Blue accent). */
object SuiteTheme {
    const val PAGE = 0xFF09090B.toInt()
    const val NAV_BG = 0xFF0E0E11.toInt()
    const val CARD = 0xFF151518.toInt()
    const val RAISED = 0xFF222226.toInt()
    const val TEXT = 0xFFFFFFFF.toInt()
    const val DIM = 0xFFA1A1AA.toInt()
    const val FAINT = 0xFF71717A.toInt()
    const val ACCENT = 0xFF0A84FF.toInt()
    const val ACCENT_LIGHT = 0xFF409CFF.toInt()
    const val ON_ACCENT = 0xFFFFFFFF.toInt()
    const val ACCENT_BG = 0x220A84FF
    const val GOOD = 0xFF22C55E.toInt()
    const val GOOD_BG = 0x2222C55E
    const val WARN = 0xFFF59E0B.toInt()
    const val WARN_BG = 0x22F59E0B
    const val BAD = 0xFFEF4444.toInt()
    const val BAD_BG = 0x22EF4444
    const val HAIRLINE = 0xFF28282E.toInt()
    const val DIVIDER = 0xFF202026.toInt()
    const val GLASS_BG = 0xFF151518.toInt()
    const val CONTROL_FILL = 0xFF2B2B31.toInt()
    const val CONTROL_ICON = 0xBFFFFFFF.toInt()
    // Shared Kryvanta VM Suite radius scale (dp).
    const val R_SMALL = 8f
    const val R_CONTROL = 10f
    const val R_SECTION = 14f
    const val R_CARD = 16f
    const val PAD_RADIUS = R_CARD
    const val CONTROL_SIZE = 42f

    fun dp(ctx: Context, value: Float): Int =
        (value * ctx.resources.displayMetrics.density + 0.5f).roundToInt()

    private fun dpf(ctx: Context, value: Float): Float =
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

    fun roundedOutline(radiusPx: Float): ViewOutlineProvider = object : ViewOutlineProvider() {
        override fun getOutline(view: View, outline: Outline) {
            outline.setRoundRect(0, 0, view.width, view.height, radiusPx)
        }
    }

    fun addSectionHeading(ctx: Context, parent: LinearLayout, label: String) {
        parent.addView(TextView(ctx).apply {
            text = label.uppercase(Locale.getDefault())
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            letterSpacing = 0.08f
            setTextColor(FAINT)
        }, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = dp(ctx, 8f)
            bottomMargin = dp(ctx, 6f)
            leftMargin = dp(ctx, 4f)
        })
    }
}

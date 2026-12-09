// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith.ui

import android.app.Activity
import android.graphics.Typeface
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import dev.kryvanta.trilith.AppUpdates
import dev.kryvanta.trilith.MacConfig
import dev.kryvanta.trilith.R
import dev.kryvanta.trilith.TrilithCore

/**
 * Builds the Trilith "Machines" tab UI (header, notice/update banners, primary Hero Card,
 * 3-row Runtime Info card, and other Macs host container).
 */
class MachinesTab(
    private val activity: Activity,
    private val host: Host,
) {
    interface Host {
        fun config(): MacConfig
        fun onStartOrOpenSession()
        fun onOpenGetOs()
        fun onOpenConfig()
        fun onDismissUpdate(version: String)
        fun onDownloadUpdate()
    }

    class Views(
        val scroll: ScrollView,
        val hubNotice: TextView,
        val updateBanner: LinearLayout,
        val updateBannerTitle: TextView,
        val updateBannerDetail: TextView,
        val updateBannerBtn: TextView,
        val previewImage: ImageView,
        val previewPlaceholder: LinearLayout,
        val previewPlaceholderSub: TextView,
        val heroStatusBadge: TextView,
        val heroResBadge: TextView,
        val macTitleView: TextView,
        val heroSummary: TextView,
        val startButtonBox: LinearLayout,
        val startButtonIcon: ImageView,
        val startButtonLabel: TextView,
        val ramTileValue: TextView,
        val cpuTileValue: TextView,
        val diskTileValue: TextView,
        val osInfoValue: TextView,
        val netInfoValue: TextView,
        val lastUsedTileValue: TextView,
        val otherMacsRow: LinearLayout,
    )

    private fun dp(value: Float): Int = SuiteTheme.dp(activity, value)

    fun build(): Views {
        val macsContent = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(14f), dp(16f), dp(80f))
        }

        val header = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        header.addView(ImageView(activity).apply {
            setImageDrawable(SuiteIcons.icon(activity, SuiteIcons.Kind.TRILITH, 24f, SuiteTheme.ACCENT))
        }, LinearLayout.LayoutParams(dp(24f), dp(24f)).apply { marginEnd = dp(10f) })
        header.addView(TextView(activity).apply {
            text = "Trilith"
            textSize = 24f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(SuiteTheme.TEXT)
        }, LinearLayout.LayoutParams(0, -2, 1f))
        macsContent.addView(header, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(14f) })

        val hubNotice = TextView(activity).apply {
            textSize = 13f
            setTextColor(SuiteTheme.BAD)
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_CONTROL, SuiteTheme.BAD_BG, SuiteTheme.HAIRLINE)
            setPadding(dp(14f), dp(10f), dp(14f), dp(10f))
            visibility = View.GONE
        }
        macsContent.addView(hubNotice, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        val updateBanner = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_CARD, SuiteTheme.CARD, SuiteTheme.HAIRLINE)
            setPadding(dp(14f), dp(12f), dp(10f), dp(12f))
            visibility = View.GONE
        }
        val updateBannerTexts = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
        val updateBannerTitle = TextView(activity).apply {
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(SuiteTheme.TEXT)
        }
        val updateBannerDetail = TextView(activity).apply {
            textSize = 12f
            setTextColor(SuiteTheme.DIM)
        }
        updateBannerTexts.addView(updateBannerTitle)
        updateBannerTexts.addView(updateBannerDetail, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(2f) })
        val updateBannerBtn = TextView(activity).apply {
            text = activity.getString(R.string.update_action)
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(SuiteTheme.ON_ACCENT)
            background = SuiteTheme.capsuleBg(activity, SuiteTheme.ACCENT)
            setPadding(dp(12f), dp(6f), dp(12f), dp(6f))
            setOnClickListener { host.onDownloadUpdate() }
        }
        val updateDismissBtn = TextView(activity).apply {
            text = "x"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(SuiteTheme.DIM)
            setPadding(dp(10f), dp(6f), dp(8f), dp(6f))
            setOnClickListener {
                AppUpdates.available?.let { r -> host.onDismissUpdate(r.version) }
            }
        }
        updateBanner.addView(updateBannerTexts, LinearLayout.LayoutParams(0, -2, 1f))
        updateBanner.addView(updateBannerBtn, LinearLayout.LayoutParams(-2, -2).apply { marginStart = dp(8f) })
        updateBanner.addView(updateDismissBtn)
        macsContent.addView(updateBanner, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        val heroCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_CARD, SuiteTheme.CARD, SuiteTheme.HAIRLINE)
            setPadding(dp(14f), dp(14f), dp(14f), dp(14f))
        }

        val previewFrame = FrameLayout(activity).apply {
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_CONTROL, SuiteTheme.PAGE, SuiteTheme.DIVIDER)
            clipToOutline = true
            outlineProvider = SuiteTheme.roundedOutline(dp(SuiteTheme.R_CONTROL).toFloat())
            setOnClickListener {
                val st = TrilithCore.state()
                if (st == 1 || st == 3 || st == 4) host.onStartOrOpenSession()
                else if (!host.config().hasDisk) host.onOpenGetOs()
                else host.onStartOrOpenSession()
            }
        }
        val previewImage = ImageView(activity).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            visibility = View.GONE
        }
        val previewPlaceholder = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
        }
        previewPlaceholder.addView(ImageView(activity).apply {
            scaleType = ImageView.ScaleType.CENTER_INSIDE
            setImageDrawable(SuiteIcons.icon(activity, SuiteIcons.Kind.MAC, 40f, SuiteTheme.FAINT))
        }, LinearLayout.LayoutParams(dp(40f), dp(40f)))
        val previewPlaceholderSub = TextView(activity).apply {
            text = "arm64-v8a - macOS"
            textSize = 11f
            typeface = Typeface.MONOSPACE
            setTextColor(SuiteTheme.FAINT)
        }
        previewPlaceholder.addView(previewPlaceholderSub, LinearLayout.LayoutParams(-2, -2).apply { topMargin = dp(6f) })
        val heroStatusBadge = TextView(activity).apply {
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(10f), dp(4f), dp(10f), dp(4f))
        }
        val heroResBadge = TextView(activity).apply {
            textSize = 11f
            typeface = Typeface.MONOSPACE
            setTextColor(SuiteTheme.TEXT)
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_SMALL, SuiteTheme.GLASS_BG, SuiteTheme.HAIRLINE)
            setPadding(dp(8f), dp(4f), dp(8f), dp(4f))
        }
        previewFrame.addView(previewImage, FrameLayout.LayoutParams(-1, -1))
        previewFrame.addView(previewPlaceholder, FrameLayout.LayoutParams(-2, -2, Gravity.CENTER))
        previewFrame.addView(heroStatusBadge, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.START).apply {
            marginStart = dp(10f)
            topMargin = dp(10f)
        })
        previewFrame.addView(heroResBadge, FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.END).apply {
            marginEnd = dp(10f)
            bottomMargin = dp(10f)
        })
        heroCard.addView(previewFrame, LinearLayout.LayoutParams(-1, dp(142f)))

        val macTitleView = TextView(activity).apply {
            text = host.config().displayName
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(SuiteTheme.TEXT)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        heroCard.addView(macTitleView, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = dp(12f)
            leftMargin = dp(2f)
            rightMargin = dp(2f)
        })
        val heroSummary = TextView(activity).apply {
            textSize = 13f
            setTextColor(SuiteTheme.DIM)
        }
        heroCard.addView(heroSummary, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = dp(2f)
            leftMargin = dp(2f)
            rightMargin = dp(2f)
        })

        val actionRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val startButtonIcon = ImageView(activity).apply {
            scaleType = ImageView.ScaleType.CENTER_INSIDE
        }
        val startButtonLabel = TextView(activity).apply {
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
        }
        val startButtonBox = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            addView(startButtonLabel, LinearLayout.LayoutParams(-2, -2))
            addView(startButtonIcon, LinearLayout.LayoutParams(dp(13f), dp(13f)).apply { marginStart = dp(8f) })
            setOnClickListener {
                val st = TrilithCore.state()
                val active = st == 1 || st == 3 || st == 4
                if (!host.config().hasDisk && !active) host.onOpenGetOs()
                else host.onStartOrOpenSession()
            }
        }
        val configSquareBtn = ImageView(activity).apply {
            scaleType = ImageView.ScaleType.CENTER
            setImageDrawable(SuiteIcons.icon(activity, SuiteIcons.Kind.SLIDERS, 19f, SuiteTheme.TEXT))
            background = SuiteTheme.roundedRipple(activity, SuiteTheme.R_CONTROL, SuiteTheme.RAISED, SuiteTheme.HAIRLINE)
            contentDescription = "Configure VM"
            setOnClickListener { host.onOpenConfig() }
        }
        actionRow.addView(startButtonBox, LinearLayout.LayoutParams(0, dp(48f), 1f).apply { marginEnd = dp(10f) })
        actionRow.addView(configSquareBtn, LinearLayout.LayoutParams(dp(48f), dp(48f)))
        heroCard.addView(actionRow, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(14f) })

        heroCard.addView(View(activity).apply { setBackgroundColor(SuiteTheme.DIVIDER) },
            LinearLayout.LayoutParams(-1, 1).apply { topMargin = dp(14f) })
        val telemetryStrip = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        fun addTelemetryCol(label: String): TextView {
            val col = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(dp(6f), dp(12f), dp(6f), dp(12f))
            }
            col.addView(TextView(activity).apply {
                text = label
                textSize = 11f
                gravity = Gravity.CENTER
                setTextColor(SuiteTheme.DIM)
            })
            val valTv = TextView(activity).apply {
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(SuiteTheme.TEXT)
                maxLines = 1
            }
            col.addView(valTv, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(3f) })
            telemetryStrip.addView(col, LinearLayout.LayoutParams(0, -2, 1f))
            return valTv
        }
        val ramTileValue = addTelemetryCol("RAM")
        val cpuTileValue = addTelemetryCol("CPUs")
        val diskTileValue = addTelemetryCol("Disk")
        heroCard.addView(telemetryStrip, LinearLayout.LayoutParams(-1, -2))
        macsContent.addView(heroCard, LinearLayout.LayoutParams(-1, -2))

        val runtimeCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_CARD, SuiteTheme.CARD, SuiteTheme.HAIRLINE)
        }
        fun addRuntimeRow(label: String, addDivider: Boolean): TextView {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(14f), dp(11f), dp(14f), dp(11f))
            }
            row.addView(TextView(activity).apply {
                text = label
                textSize = 13f
                setTextColor(SuiteTheme.DIM)
            }, LinearLayout.LayoutParams(0, -2, 1f))
            val valTv = TextView(activity).apply {
                textSize = 13f
                typeface = Typeface.DEFAULT
                setTextColor(SuiteTheme.TEXT)
                maxLines = 1
            }
            row.addView(valTv)
            runtimeCard.addView(row)
            if (addDivider) {
                runtimeCard.addView(View(activity).apply { setBackgroundColor(SuiteTheme.DIVIDER) }, LinearLayout.LayoutParams(-1, 1))
            }
            return valTv
        }
        val osInfoValue = addRuntimeRow("Guest OS", true)
        val netInfoValue = addRuntimeRow("Network", true)
        val lastUsedTileValue = addRuntimeRow("Last run", false)
        macsContent.addView(runtimeCard, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(12f) })

        val otherMacsRow = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
        }
        macsContent.addView(otherMacsRow, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(14f) })

        val macsScroll = ScrollView(activity).apply {
            defaultFocusHighlightEnabled = false
            addView(macsContent)
        }
        return Views(
            scroll = macsScroll,
            hubNotice = hubNotice,
            updateBanner = updateBanner,
            updateBannerTitle = updateBannerTitle,
            updateBannerDetail = updateBannerDetail,
            updateBannerBtn = updateBannerBtn,
            previewImage = previewImage,
            previewPlaceholder = previewPlaceholder,
            previewPlaceholderSub = previewPlaceholderSub,
            heroStatusBadge = heroStatusBadge,
            heroResBadge = heroResBadge,
            macTitleView = macTitleView,
            heroSummary = heroSummary,
            startButtonBox = startButtonBox,
            startButtonIcon = startButtonIcon,
            startButtonLabel = startButtonLabel,
            ramTileValue = ramTileValue,
            cpuTileValue = cpuTileValue,
            diskTileValue = diskTileValue,
            osInfoValue = osInfoValue,
            netInfoValue = netInfoValue,
            lastUsedTileValue = lastUsedTileValue,
            otherMacsRow = otherMacsRow,
        )
    }
}

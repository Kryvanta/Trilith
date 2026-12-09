// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith.ui

import dev.kryvanta.trilith.*

import android.app.Activity
import android.graphics.Typeface
import android.os.Handler
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView

/**
 * Builds the Trilith "Get OS" / macOS restore & installer tab UI.
 */
class GetOsTab(
    private val activity: Activity,
    private val installer: MacInstaller,
    private val ui: Handler,
    private val onInstallSuccess: () -> Unit,
    private val onDoneToMacs: () -> Unit,
    private val onRefreshHub: () -> Unit,
) {
    private var selectedRelease = MacInstaller.RELEASES.first()
    private var installRamMb = minOf(3072, MacConfig.defaultRamMb(activity))
    private var installCpus = 2
    private var installDeleteAfter = true
    private var installNameText = "Mac 2"

    private fun dp(value: Float): Int = SuiteTheme.dp(activity, value)

    fun render(installContainer: LinearLayout) {
        installContainer.removeAllViews()
        installContainer.addView(TextView(activity).apply {
            text = if (installer.isBusy) activity.getString(R.string.title_installing) else activity.getString(R.string.tab_get_os)
            textSize = 24f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(SuiteTheme.TEXT)
        }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        if (installer.phase != MacInstaller.Phase.IDLE) {
            val progCard = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                background = SuiteTheme.cardBg(activity, SuiteTheme.R_CARD, SuiteTheme.CARD, SuiteTheme.HAIRLINE)
                setPadding(dp(16f), dp(16f), dp(16f), dp(16f))
            }
            progCard.addView(TextView(activity).apply {
                text = installer.targetName
                textSize = 20f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(SuiteTheme.TEXT)
            })
            progCard.addView(TextView(activity).apply {
                text = installer.statusMessage
                textSize = 14f
                setTextColor(when (installer.phase) {
                    MacInstaller.Phase.FAILED -> SuiteTheme.BAD
                    MacInstaller.Phase.DONE -> SuiteTheme.GOOD
                    else -> SuiteTheme.DIM
                })
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })

            val detail = when (installer.phase) {
                MacInstaller.Phase.DOWNLOADING -> {
                    val spd = if (installer.speedBytesPerSec > 0L) {
                        String.format(java.util.Locale.US, " · %.1f MB/s", installer.speedBytesPerSec / (1024.0 * 1024.0))
                    } else ""
                    "${installer.formatGb(installer.receivedBytes)} of ${installer.formatGb(installer.expectedBytes)}$spd"
                }
                MacInstaller.Phase.INSTALLING -> {
                    val pct = (installer.installProgress * 100.0).coerceIn(0.0, 100.0).toInt()
                    "Step ${installer.installStep}: $pct%"
                }
                else -> ""
            }
            if (detail.isNotEmpty()) {
                progCard.addView(TextView(activity).apply {
                    text = detail
                    textSize = 13f
                    setTextColor(SuiteTheme.ACCENT_LIGHT)
                }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
            }

            val actionLabel = if (installer.isBusy) "Cancel" else "Done"
            val actionBg = if (installer.isBusy) SuiteTheme.BAD_BG else SuiteTheme.ACCENT
            val actionFg = if (installer.isBusy) SuiteTheme.BAD else SuiteTheme.ON_ACCENT
            progCard.addView(TextView(activity).apply {
                text = actionLabel
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(actionFg)
                background = SuiteTheme.capsuleBg(activity, actionBg)
                setOnClickListener {
                    if (installer.isBusy) installer.cancel()
                    else {
                        installer.resetIfFinished()
                        onDoneToMacs()
                    }
                    render(installContainer)
                }
            }, LinearLayout.LayoutParams(-1, dp(46f)).apply { topMargin = dp(14f) })

            installContainer.addView(progCard)
            return
        }

        fun addHeading(label: String) {
            installContainer.addView(TextView(activity).apply {
                text = label.uppercase(java.util.Locale.getDefault())
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                letterSpacing = 0.08f
                setTextColor(SuiteTheme.FAINT)
            }, LinearLayout.LayoutParams(-1, -2).apply {
                topMargin = dp(8f)
                bottomMargin = dp(6f)
                leftMargin = dp(4f)
            })
        }

        addHeading("macOS Releases")
        val verCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_CARD, SuiteTheme.CARD, SuiteTheme.HAIRLINE)
            setPadding(dp(12f), dp(12f), dp(12f), dp(12f))
        }
        MacInstaller.RELEASES.forEachIndexed { idx, rel ->
            val selected = rel.id == selectedRelease.id
            val have = installer.haveImage(rel)
            val part = installer.partSize(rel)
            val invalid = (installer.imageFile(rel).exists() && !have) || (part > 0L && installer.resumablePartSize(rel) == 0L)
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = SuiteTheme.cardBg(
                    activity,
                    SuiteTheme.R_CONTROL,
                    if (selected) SuiteTheme.ACCENT_BG else SuiteTheme.RAISED,
                    if (selected) SuiteTheme.ACCENT else 0,
                )
                setPadding(dp(14f), dp(12f), dp(14f), dp(12f))
                setOnClickListener {
                    selectedRelease = rel
                    render(installContainer)
                }
            }
            val textCol = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
            textCol.addView(TextView(activity).apply {
                text = rel.name
                textSize = 14f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(SuiteTheme.TEXT)
            })
            val dlNote = when {
                have -> "Downloaded · ${installer.formatGb(installer.imageFile(rel).length())}"
                invalid -> "Unverified or damaged download · Delete and retry"
                part > 0L -> "Partial download · ${installer.formatGb(part)} of ${installer.formatGb(rel.bytes)}"
                else -> "${installer.formatGb(rel.bytes)} download"
            }
            textCol.addView(TextView(activity).apply {
                text = dlNote
                textSize = 12f
                setTextColor(if (have) SuiteTheme.GOOD else SuiteTheme.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(2f) })
            textCol.addView(TextView(activity).apply {
                text = rel.note
                textSize = 11f
                setTextColor(SuiteTheme.FAINT)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(2f) })
            row.addView(textCol, LinearLayout.LayoutParams(0, -2, 1f))

            if (have || invalid || part > 0L) {
                row.addView(TextView(activity).apply {
                    text = "Delete"
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(SuiteTheme.BAD)
                    setPadding(dp(8f), dp(6f), dp(8f), dp(6f))
                    setOnClickListener {
                        installer.deleteDownload(rel)
                        render(installContainer)
                    }
                })
            }
            if (selected) {
                row.addView(TextView(activity).apply {
                    text = "✓"
                    textSize = 16f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(SuiteTheme.ACCENT_LIGHT)
                    setPadding(dp(8f), 0, 0, 0)
                })
            }
            verCard.addView(row, LinearLayout.LayoutParams(-1, -2).apply {
                if (idx < MacInstaller.RELEASES.lastIndex) bottomMargin = dp(8f)
            })
        }
        installContainer.addView(verCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        addHeading("New Mac")
        val macCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_CARD, SuiteTheme.CARD, SuiteTheme.HAIRLINE)
            setPadding(dp(16f), dp(12f), dp(16f), dp(14f))
        }
        val nameInput = EditText(activity).apply {
            setText(installNameText)
            hint = "Mac name"
            setHintTextColor(SuiteTheme.FAINT)
            setTextColor(SuiteTheme.TEXT)
            textSize = 16f
            background = null
            setSingleLine(true)
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable) { installNameText = s.toString() }
            })
        }
        macCard.addView(nameInput)
        macCard.addView(android.view.View(activity).apply { setBackgroundColor(SuiteTheme.HAIRLINE) }, LinearLayout.LayoutParams(-1, 1).apply {
            topMargin = dp(8f)
            bottomMargin = dp(10f)
        })

        macCard.addView(TextView(activity).apply {
            text = "Memory"
            textSize = 13f
            setTextColor(SuiteTheme.DIM)
        })
        val ramRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            background = SuiteTheme.cardBg(activity, SuiteTheme.R_CONTROL, SuiteTheme.PAGE, 0)
            setPadding(dp(3f), dp(3f), dp(3f), dp(3f))
        }
        listOf(2048 to "2 GB", 3072 to "3 GB", 4096 to "4 GB", 6144 to "6 GB").forEach { (mb, label) ->
            val on = installRamMb == mb
            ramRow.addView(TextView(activity).apply {
                text = label
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(if (on) SuiteTheme.ON_ACCENT else SuiteTheme.DIM)
                background = if (on) SuiteTheme.cardBg(activity, SuiteTheme.R_SMALL, SuiteTheme.ACCENT, 0) else null
                setPadding(dp(4f), dp(8f), dp(4f), dp(8f))
                setOnClickListener {
                    installRamMb = mb
                    render(installContainer)
                }
            }, LinearLayout.LayoutParams(0, -2, 1f))
        }
        macCard.addView(ramRow, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = dp(6f)
            bottomMargin = dp(8f)
        })
        val installRamCheck = MacConfig.assessRam(activity, installRamMb)
        if (installRamCheck.severity != MacConfig.RamSeverity.OK) {
            macCard.addView(TextView(activity).apply {
                text = "${installRamCheck.summary}. ${installRamCheck.detail}"
                textSize = 12f
                setTextColor(if (installRamCheck.severity == MacConfig.RamSeverity.CRITICAL) SuiteTheme.BAD else SuiteTheme.WARN)
            }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })
        }

        val delRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setOnClickListener {
                installDeleteAfter = !installDeleteAfter
                render(installContainer)
            }
        }
        delRow.addView(TextView(activity).apply {
            text = activity.getString(R.string.install_delete_after)
            textSize = 14f
            setTextColor(SuiteTheme.TEXT)
        }, LinearLayout.LayoutParams(0, -2, 1f))
        delRow.addView(TextView(activity).apply {
            text = activity.getString(if (installDeleteAfter) R.string.state_on else R.string.state_off)
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(if (installDeleteAfter) SuiteTheme.GOOD else SuiteTheme.DIM)
            background = SuiteTheme.capsuleBg(activity, if (installDeleteAfter) SuiteTheme.GOOD_BG else SuiteTheme.RAISED, 0, 0)
            setPadding(dp(12f), dp(5f), dp(12f), dp(5f))
        })
        macCard.addView(delRow)
        installContainer.addView(macCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(14f) })

        val needed = installer.spaceNeeded(selectedRelease)
        val avail = installer.freeBytes()
        val hasSpace = avail <= 0L || avail >= needed
        val busyVm = TrilithCore.state() != 0 && TrilithCore.state() != 2

        val installBtn = TextView(activity).apply {
            text = activity.getString(R.string.action_install_macos)
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(SuiteTheme.ON_ACCENT)
            background = SuiteTheme.roundedRipple(activity, SuiteTheme.R_CONTROL, SuiteTheme.ACCENT)
            alpha = if (!busyVm && hasSpace) 1f else 0.55f
            isEnabled = !busyVm && hasSpace
            setOnClickListener {
                installer.startInstall(selectedRelease, installNameText, installRamMb, installCpus, installDeleteAfter) { ok, _ ->
                    ui.post {
                        if (ok) {
                            onInstallSuccess()
                        }
                        render(installContainer)
                        onRefreshHub()
                    }
                }
                render(installContainer)
            }
        }
        installContainer.addView(installBtn, LinearLayout.LayoutParams(-1, dp(48f)))

        installContainer.addView(TextView(activity).apply {
            text = if (busyVm) {
                "Stop the running Mac first to install a new Mac."
            } else {
                "Needs about ${installer.formatGb(needed)} free (${installer.formatGb(avail)} available). Keep Trilith open on charger."
            }
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(if (hasSpace) SuiteTheme.DIM else SuiteTheme.WARN)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
    }
}

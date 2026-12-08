// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Typeface
import android.os.Handler
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import dev.kryvanta.trilith.privilege.PrivilegeSnapshot
import dev.kryvanta.trilith.privilege.PrivilegeTier
import dev.kryvanta.trilith.privilege.TrilithPrivilegeManager
import kotlin.concurrent.thread

/**
 * Builds the Trilith "Config" / Settings tab UI (VM profile, RAM, CPU, display, privileges, diagnostics, updates).
 */
class SettingsTabBuilder(
    private val activity: Activity,
    private val ui: Handler,
    private val host: Host,
) {
    interface Host {
        fun config(): MacConfig
        fun gpuProbe(): Pair<Boolean, String>
        fun hasShaderCompiler(): Boolean
        fun isSettingsTabActive(): Boolean
        fun onConfigChanged()
        fun onRebuildSettings()
        fun onOpenSharedFolder()
        fun onUpdateSessionTelemetry()
        fun onRunSelfTest()
        fun onCopyDiagnostics()
        fun onBindSelfTestView(view: TextView)
        fun onBindSettingsOpened(callback: () -> Unit)
    }

    private fun dp(value: Float): Int = Desk.dp(activity, value)

    fun render(settingsContainer: LinearLayout) {
        val macConfig = host.config()
        settingsContainer.removeAllViews()
        settingsContainer.addView(TextView(activity).apply {
            text = activity.getString(R.string.tab_config)
            textSize = 26f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        fun addHeading(label: String) {
            settingsContainer.addView(TextView(activity).apply {
                text = label
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply {
                topMargin = dp(12f)
                bottomMargin = dp(6f)
                leftMargin = dp(4f)
            })
        }

        fun <T> addSegmentedCard(
            title: String,
            subtitle: String,
            options: List<Pair<T, String>>,
            selected: () -> T,
            onSelect: (T) -> Unit
        ) {
            val card = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                background = Desk.cardBg(activity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
                setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
            }
            card.addView(TextView(activity).apply {
                text = title
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.TEXT)
            })
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                background = Desk.cardBg(activity, Desk.R_CONTROL, Desk.PAGE, 0)
                setPadding(dp(3f), dp(3f), dp(3f), dp(3f))
            }
            val pills = mutableListOf<Pair<T, TextView>>()
            fun sync() {
                val cur = selected()
                for ((value, tv) in pills) {
                    val on = value == cur
                    tv.background = if (on) Desk.cardBg(activity, Desk.R_CONTROL, Desk.ACCENT, 0) else null
                    tv.setTextColor(if (on) Desk.ON_ACCENT else Desk.DIM)
                }
            }
            options.forEach { (value, label) ->
                val pill = TextView(activity).apply {
                    text = label
                    textSize = 13f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setPadding(dp(4f), dp(8f), dp(4f), dp(8f))
                    setOnClickListener {
                        onSelect(value)
                        sync()
                        host.onConfigChanged()
                    }
                }
                pills.add(value to pill)
                row.addView(pill, LinearLayout.LayoutParams(0, -2, 1f))
            }
            sync()
            card.addView(row, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
            card.addView(TextView(activity).apply {
                text = subtitle
                textSize = 12f
                setTextColor(Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
            settingsContainer.addView(card, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })
        }

        addHeading(activity.getString(R.string.config_virtual_mac))
        addSegmentedCard(
            activity.getString(R.string.config_profile),
            macConfig.currentProfile()?.let { activity.getString(R.string.config_profile_note) }
                ?: activity.getString(R.string.config_profile_custom),
            listOf(
                MacConfig.PerformanceProfile.ECO to activity.getString(R.string.profile_eco),
                MacConfig.PerformanceProfile.BALANCED to activity.getString(R.string.profile_balanced),
                MacConfig.PerformanceProfile.PERFORMANCE to activity.getString(R.string.profile_performance)
            ),
            { macConfig.currentProfile() },
            { profile ->
                if (profile != null) {
                    macConfig.applyProfile(profile)
                    host.onRebuildSettings()
                    host.onConfigChanged()
                }
            }
        )

        run {
            val ramCard = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                background = Desk.cardBg(activity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
                setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
            }
            ramCard.addView(TextView(activity).apply {
                text = activity.getString(R.string.config_memory)
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.TEXT)
            })
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                background = Desk.cardBg(activity, Desk.R_CONTROL, Desk.PAGE, 0)
                setPadding(dp(3f), dp(3f), dp(3f), dp(3f))
            }
            val ramDeviceText = TextView(activity).apply {
                textSize = 12f
                setTextColor(Desk.DIM)
            }
            val ramWarnText = TextView(activity).apply {
                textSize = 12f
                visibility = View.GONE
            }
            val pills = mutableListOf<Pair<Int, TextView>>()
            fun syncRamCard() {
                val cur = macConfig.ramMb()
                for ((value, tv) in pills) {
                    val on = value == cur
                    tv.background = if (on) Desk.cardBg(activity, Desk.R_CONTROL, Desk.ACCENT, 0) else null
                    tv.setTextColor(if (on) Desk.ON_ACCENT else Desk.DIM)
                }
                val check = macConfig.assessRam(cur)
                ramDeviceText.text = activity.getString(R.string.config_memory_note, check.summary)
                if (check.severity == MacConfig.RamSeverity.OK) {
                    ramWarnText.visibility = View.GONE
                } else {
                    ramWarnText.text = check.detail
                    ramWarnText.setTextColor(if (check.severity == MacConfig.RamSeverity.CRITICAL) Desk.BAD else Desk.WARN)
                    ramWarnText.visibility = View.VISIBLE
                }
            }
            MacConfig.RAM_OPTIONS.forEach { mb ->
                val pill = TextView(activity).apply {
                    text = "${mb / 1024} GB"
                    textSize = 13f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setPadding(dp(4f), dp(8f), dp(4f), dp(8f))
                    setOnClickListener {
                        macConfig.setRamMb(mb)
                        syncRamCard()
                        host.onConfigChanged()
                    }
                }
                pills.add(mb to pill)
                row.addView(pill, LinearLayout.LayoutParams(0, -2, 1f))
            }
            syncRamCard()
            ramCard.addView(row, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
            ramCard.addView(ramDeviceText, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
            ramCard.addView(ramWarnText, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
            settingsContainer.addView(ramCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })
        }

        addSegmentedCard(
            activity.getString(R.string.config_cpus),
            activity.getString(R.string.config_cpus_note),
            MacConfig.CPU_OPTIONS.map { it to "$it" },
            { macConfig.cpus() },
            { macConfig.setCpus(it) }
        )

        addHeading(activity.getString(R.string.config_display))
        val dispCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(activity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        dispCard.addView(TextView(activity).apply {
            text = activity.getString(R.string.config_resolution)
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        val dispGrid = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
        val dispViews = mutableListOf<Pair<MacConfig.Resolution, TextView>>()
        fun syncDisplayPills() {
            val (cw, ch) = macConfig.displaySize()
            for ((res, tv) in dispViews) {
                val on = res.w == cw && res.h == ch
                tv.background = Desk.roundedRipple(activity, Desk.R_CONTROL, if (on) Desk.ACCENT else Desk.RAISED)
                tv.setTextColor(if (on) Desk.ON_ACCENT else Desk.TEXT)
            }
        }
        for (chunk in MacConfig.DISPLAY_OPTIONS.chunked(3)) {
            val row = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
            for (idx in 0 until 3) {
                val res = chunk.getOrNull(idx)
                val lp = LinearLayout.LayoutParams(0, -2, 1f).apply {
                    if (idx < 2) marginEnd = dp(6f)
                }
                if (res != null) {
                    val chip = TextView(activity).apply {
                        text = res.label
                        textSize = 12f
                        typeface = Typeface.DEFAULT_BOLD
                        gravity = Gravity.CENTER
                        setPadding(dp(6f), dp(9f), dp(6f), dp(9f))
                        setOnClickListener {
                            macConfig.setDisplaySize(res.w, res.h)
                            syncDisplayPills()
                            host.onConfigChanged()
                        }
                    }
                    dispViews.add(res to chip)
                    row.addView(chip, lp)
                } else {
                    row.addView(View(activity), lp)
                }
            }
            dispGrid.addView(row, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        }
        syncDisplayPills()
        dispCard.addView(dispGrid)
        dispCard.addView(TextView(activity).apply {
            text = activity.getString(R.string.config_resolution_note)
            textSize = 12f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        settingsContainer.addView(dispCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })

        addSegmentedCard(
            activity.getString(R.string.config_refresh_rate),
            activity.getString(R.string.config_refresh_note),
            MacConfig.HZ_OPTIONS.map { it to "$it Hz" },
            { macConfig.refreshHz() },
            { macConfig.setRefreshHz(it) }
        )

        fun addToggleCard(
            title: String,
            subtitle: String?,
            isChecked: () -> Boolean,
            onToggle: () -> Unit,
            bottomMarginDp: Float = 10f,
        ) {
            val card = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = Desk.roundedRipple(activity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
                setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
            }
            val labelView: View = if (subtitle != null) {
                LinearLayout(activity).apply {
                    orientation = LinearLayout.VERTICAL
                    addView(TextView(activity).apply {
                        text = title
                        textSize = 15f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(Desk.TEXT)
                    })
                    addView(TextView(activity).apply {
                        text = subtitle
                        textSize = 12f
                        setTextColor(Desk.DIM)
                    }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(3f) })
                }
            } else {
                TextView(activity).apply {
                    text = title
                    textSize = 15f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Desk.TEXT)
                }
            }
            val pill = TextView(activity).apply {
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(dp(12f), dp(5f), dp(12f), dp(5f))
            }
            fun syncPill() {
                val on = isChecked()
                pill.text = activity.getString(if (on) R.string.state_on else R.string.state_off)
                pill.setTextColor(if (on) Desk.GOOD else Desk.DIM)
                pill.background = Desk.capsuleBg(activity, if (on) Desk.GOOD_BG else Desk.RAISED, 0, 0)
            }
            syncPill()
            card.setOnClickListener {
                onToggle()
                syncPill()
            }
            card.addView(labelView, LinearLayout.LayoutParams(0, -2, 1f).apply {
                if (subtitle != null) marginEnd = dp(10f)
            })
            card.addView(pill)
            settingsContainer.addView(card, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(bottomMarginDp) })
        }

        addToggleCard(
            title = activity.getString(R.string.config_sound_card),
            subtitle = null,
            isChecked = { macConfig.soundEnabled() },
            onToggle = { macConfig.setSoundEnabled(!macConfig.soundEnabled()) },
        )
        addToggleCard(
            title = activity.getString(R.string.config_bg_pause),
            subtitle = activity.getString(R.string.config_bg_pause_note),
            isChecked = { MacConfig.backgroundPauseEnabled(activity) },
            onToggle = { MacConfig.setBackgroundPauseEnabled(activity, !MacConfig.backgroundPauseEnabled(activity)) },
        )
        addToggleCard(
            title = activity.getString(R.string.config_thermal_guard),
            subtitle = activity.getString(R.string.config_thermal_guard_note),
            isChecked = { MacConfig.thermalGuardEnabled(activity) },
            onToggle = { MacConfig.setThermalGuardEnabled(activity, !MacConfig.thermalGuardEnabled(activity)) },
        )

        val sharedRoot = SharedFolder.dir(activity)
        val sharedEntries = SharedFolder.list(sharedRoot)
        val sharedCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(activity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        sharedCard.addView(TextView(activity).apply {
            text = activity.getString(R.string.shared_folder_title)
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        sharedCard.addView(TextView(activity).apply {
            val totalSize = SharedFolder.formatSize(SharedFolder.totalBytes(sharedRoot))
            text = activity.getString(R.string.config_shared_summary, sharedEntries.size, totalSize, SharedFolder.WEBDAV_URL)
            textSize = 12f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
        val sharedBtns = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        sharedBtns.addView(TextView(activity).apply {
            text = activity.getString(R.string.config_shared_manage)
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ON_ACCENT)
            background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.ACCENT)
            setPadding(dp(12f), dp(9f), dp(12f), dp(9f))
            setOnClickListener { host.onOpenSharedFolder() }
        }, LinearLayout.LayoutParams(0, -2, 1f).apply { marginEnd = dp(8f) })
        sharedBtns.addView(TextView(activity).apply {
            text = activity.getString(R.string.config_shared_copy_url)
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(9f), dp(12f), dp(9f))
            setOnClickListener {
                val cm = activity.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                cm?.setPrimaryClip(ClipData.newPlainText("Trilith WebDAV", SharedFolder.WEBDAV_URL))
                Toast.makeText(activity, activity.getString(R.string.shared_url_copied), Toast.LENGTH_SHORT).show()
            }
        }, LinearLayout.LayoutParams(0, -2, 1f))
        sharedCard.addView(sharedBtns, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        settingsContainer.addView(sharedCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })

        addToggleCard(
            title = activity.getString(R.string.config_telemetry_hud),
            subtitle = activity.getString(R.string.config_telemetry_hud_note),
            isChecked = { MacConfig.telemetryHudEnabled(activity) },
            onToggle = {
                MacConfig.setTelemetryHudEnabled(activity, !MacConfig.telemetryHudEnabled(activity))
                host.onUpdateSessionTelemetry()
            },
        )

        addHeading(activity.getString(R.string.config_engine_shaders))
        val diagCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(activity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        val (vkOk, vkDesc) = host.gpuProbe()
        val shaders = macConfig.shaderCount()
        diagCard.addView(TextView(activity).apply {
            text = if (vkOk) "GPU: $vkDesc" else "GPU: CPU fallback ($vkDesc)"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(if (vkOk) Desk.GOOD else Desk.WARN)
        })
        diagCard.addView(TextView(activity).apply {
            text = if (host.hasShaderCompiler()) {
                "Shader compiler: On-device Metal -> SPIR-V ($shaders cached)"
            } else {
                "Vulkan shader cache: $shaders translated libraries"
            }
            textSize = 13f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
        val runSelfTest = TextView(activity).apply {
            text = "Run Engine Self-Test"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            setOnClickListener { host.onRunSelfTest() }
        }
        diagCard.addView(runSelfTest, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        diagCard.addView(TextView(activity).apply {
            text = activity.getString(R.string.config_copy_diagnostics)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.TEXT)
            background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            setOnClickListener { host.onCopyDiagnostics() }
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        diagCard.addView(TextView(activity).apply {
            text = activity.getString(R.string.config_report_bug)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            setOnClickListener { AppUpdates.openBugReport(activity) }
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        val selfTestView = TextView(activity).apply {
            textSize = 12f
            setTextColor(Desk.DIM)
            visibility = View.GONE
        }
        host.onBindSelfTestView(selfTestView)
        diagCard.addView(selfTestView, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        settingsContainer.addView(diagCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })

        addHeading(activity.getString(R.string.config_privilege_boost))
        val privCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(activity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        val privStatusView = TextView(activity).apply {
            text = activity.getString(R.string.privilege_checking)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        }
        val privDetailView = TextView(activity).apply {
            text = activity.getString(R.string.privilege_desc)
            textSize = 12.5f
            setTextColor(Desk.DIM)
        }
        val grantShizukuBtn = TextView(activity).apply {
            text = activity.getString(R.string.action_grant_shizuku)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            visibility = View.GONE
            setOnClickListener { TrilithPrivilegeManager.requestShizukuPermission() }
        }
        val disablePhantomBtn = TextView(activity).apply {
            text = activity.getString(R.string.action_disable_phantom)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ON_ACCENT)
            background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.ACCENT)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            visibility = View.GONE
        }
        fun renderPriv(snap: PrivilegeSnapshot) {
            privStatusView.text = "${activity.getString(R.string.config_privilege_tier)}: ${snap.tier.label}"
            privStatusView.setTextColor(when (snap.tier) {
                PrivilegeTier.ROOT -> Desk.GOOD
                PrivilegeTier.SHIZUKU -> Desk.ACCENT_LIGHT
                PrivilegeTier.NONE -> Desk.TEXT
            })
            privDetailView.text = snap.detail
            grantShizukuBtn.visibility = if (snap.shizukuRunning && !snap.shizukuGranted) View.VISIBLE else View.GONE
            disablePhantomBtn.visibility = if (snap.tier != PrivilegeTier.NONE) View.VISIBLE else View.GONE
        }
        disablePhantomBtn.setOnClickListener {
            disablePhantomBtn.isEnabled = false
            thread(name = "Trilith phantom", isDaemon = true) {
                val updated = TrilithPrivilegeManager.disablePhantomAndWhitelist(activity.packageName)
                ui.post {
                    disablePhantomBtn.isEnabled = true
                    renderPriv(updated)
                    Toast.makeText(activity, updated.detail, Toast.LENGTH_SHORT).show()
                }
            }
        }
        privCard.addView(privStatusView)
        privCard.addView(privDetailView, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
        privCard.addView(grantShizukuBtn, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        privCard.addView(disablePhantomBtn, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        settingsContainer.addView(privCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })

        var privProbed = false
        val openedCb = {
            if (!privProbed) {
                privProbed = true
                thread(name = "Trilith priv probe", isDaemon = true) {
                    val snap = TrilithPrivilegeManager.probe()
                    ui.post { renderPriv(snap) }
                }
            }
        }
        host.onBindSettingsOpened(openedCb)
        if (host.isSettingsTabActive()) openedCb()

        addHeading(activity.getString(R.string.config_updates))
        val updateCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(activity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        updateCard.addView(TextView(activity).apply {
            text = "Trilith ${AppUpdates.version(activity)}"
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        AppUpdates.lastResult?.let { result ->
            updateCard.addView(TextView(activity).apply {
                text = result
                textSize = 13f
                setTextColor(if (AppUpdates.available != null) Desk.ACCENT_LIGHT else Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
        }
        AppUpdates.available?.let { r ->
            val busy = AppUpdates.step != null
            updateCard.addView(TextView(activity).apply {
                text = AppUpdates.stepText(activity) ?: activity.getString(R.string.update_install, r.version)
                textSize = 14f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(Desk.ON_ACCENT)
                background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.ACCENT)
                setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
                isEnabled = !busy
                alpha = if (busy) 0.55f else 1f
                setOnClickListener { AppUpdates.download(activity) }
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        }
        val checkingNow = AppUpdates.isChecking
        updateCard.addView(TextView(activity).apply {
            text = activity.getString(if (checkingNow) R.string.update_checking else R.string.setting_check_updates)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(activity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            isEnabled = !checkingNow
            alpha = if (checkingNow) 0.55f else 1f
            setOnClickListener {
                AppUpdates.check(activity, userAsked = true)
                host.onRebuildSettings()
            }
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        val autoRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(12f), 0, 0)
        }
        val autoPill = TextView(activity).apply {
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(12f), dp(5f), dp(12f), dp(5f))
        }
        fun syncAutoPill() {
            val on = AppUpdates.automatic(activity)
            autoPill.text = activity.getString(if (on) R.string.state_on else R.string.state_off)
            autoPill.setTextColor(if (on) Desk.GOOD else Desk.DIM)
            autoPill.background = Desk.capsuleBg(activity, if (on) Desk.GOOD_BG else Desk.RAISED, 0, 0)
        }
        syncAutoPill()
        autoRow.setOnClickListener {
            AppUpdates.setAutomatic(activity, !AppUpdates.automatic(activity))
            syncAutoPill()
        }
        autoRow.addView(TextView(activity).apply {
            text = activity.getString(R.string.setting_auto_updates)
            textSize = 14f
            setTextColor(Desk.TEXT)
        }, LinearLayout.LayoutParams(0, -2, 1f))
        autoRow.addView(autoPill)
        updateCard.addView(autoRow)
        settingsContainer.addView(updateCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })
        settingsContainer.addView(TextView(activity).apply {
            text = "Trilith ${AppUpdates.version(activity)} - Kryvanta"
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(Desk.FAINT)
            setPadding(0, dp(6f), 0, dp(10f))
        }, LinearLayout.LayoutParams(-1, -2))
    }
}

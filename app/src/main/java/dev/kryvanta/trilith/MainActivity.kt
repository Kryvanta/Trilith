// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.Activity
import android.app.ActivityManager
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.widget.Toast
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Outline
import android.graphics.Typeface
import android.hardware.display.DisplayManager
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.text.Editable
import android.text.InputType
import android.text.TextUtils
import android.text.TextWatcher
import android.view.Display
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.ViewOutlineProvider
import android.view.WindowInsets
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import dev.kryvanta.trilith.privilege.PrivilegeSnapshot
import dev.kryvanta.trilith.privilege.PrivilegeTier
import dev.kryvanta.trilith.privilege.TrilithPrivilegeManager
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread
import kotlin.math.min
import kotlin.math.roundToInt

/** Trilith Monolith UI: Machines + Get OS + Config hub and adaptive Session workspace. */
class MainActivity : Activity() {
    private enum class Screen { HUB, SESSION }
    private enum class HubTab { MACS, INSTALL, SETTINGS }

    private val ui = Handler(Looper.getMainLooper())
    private val frameThread = HandlerThread("Trilith frames")
    private lateinit var frameHandler: Handler
    private val frameInFlight = AtomicBoolean(false)
    @Volatile private var frameGeneration = 0L

    private lateinit var macConfig: MacConfig
    private lateinit var installer: MacInstaller
    private lateinit var rootFrame: FrameLayout
    private var insetTop = 0
    private var insetBottom = 0
    private var insetLeft = 0
    private var insetRight = 0

    // ---- Hub views ----
    private lateinit var hubRoot: FrameLayout
    private lateinit var macsScroll: ScrollView
    private lateinit var installScroll: ScrollView
    private lateinit var installContainer: LinearLayout
    private lateinit var settingsScroll: ScrollView
    private lateinit var settingsContainer: LinearLayout
    private lateinit var previewImage: ImageView
    private lateinit var previewPlaceholder: ImageView
    private lateinit var heroStatusBadge: TextView
    private lateinit var heroResBadge: TextView
    private lateinit var macTitleView: TextView
    private lateinit var heroSummary: TextView
    private lateinit var startButtonBox: LinearLayout
    private lateinit var startButtonIcon: ImageView
    private lateinit var startButtonLabel: TextView
    private lateinit var ramTileValue: TextView
    private lateinit var cpuTileValue: TextView
    private lateinit var diskTileValue: TextView
    private lateinit var osInfoValue: TextView
    private lateinit var netInfoValue: TextView
    private lateinit var lastUsedTileValue: TextView
    private lateinit var otherMacsRow: LinearLayout
    private lateinit var hubNotice: TextView
    private lateinit var tabMacsInd: View
    private lateinit var tabMacsIcon: ImageView
    private lateinit var tabMacsLabel: TextView
    private lateinit var tabInstallInd: View
    private lateinit var tabInstallIcon: ImageView
    private lateinit var tabInstallLabel: TextView
    private lateinit var tabSettingsInd: View
    private lateinit var tabSettingsIcon: ImageView
    private lateinit var tabSettingsLabel: TextView
    private lateinit var selfTestText: TextView

    // ---- Session views (persistent SurfaceView lives here) ----
    private lateinit var sessionRoot: FrameLayout
    private lateinit var displayContainer: FrameLayout
    private lateinit var screen: SurfaceView
    private lateinit var placeholder: TextView
    private lateinit var sessionHud: LinearLayout
    private lateinit var hudStatus: LinearLayout
    private lateinit var hudTitle: TextView
    private lateinit var hudTelemetry: TextView
    private lateinit var hudZoomIcon: ImageView
    private lateinit var revealHandle: View
    private lateinit var trackpadPanel: LinearLayout
    private lateinit var trackpadHints: LinearLayout
    private lateinit var trackpadCompactLabel: TextView
    private lateinit var trackpadSurface: View
    private lateinit var mouseButtonsRow: LinearLayout
    private lateinit var modifierBar: LinearLayout
    private var cleanupModifierBar: (() -> Unit)? = null
    private lateinit var stoppedContainer: FrameLayout
    private lateinit var typing: EditText
    private lateinit var trackpad: Trackpad

    private val surfaceLock = Any()
    private var activeSurface: Surface? = null
    private var surfaceEpoch = 0L
    private var guestW = 0
    private var guestH = 0
    @Volatile private var hasFrame = false
    private var lastVmState = -1
    private var currentScreen = Screen.HUB
    private var currentTab = HubTab.MACS
    private var fullscreenZoom = false
    private var controlsHidden = false
    private var keyboardOpen = false
    private var sessionStartedMs = 0L
    private var previewCapturedForBoot = false
    private var bootRequested = false
    private var testing = false
    private var diagnostic: String? = null
    private var pendingExportFile: File? = null
    private var sharedDialogRefresh: (() -> Unit)? = null
    private var lastSyncedClipboard: String? = null
    private var highTempStreak = 0

    private var cachedPreviewKey: String? = null
    private var cachedPreviewBitmap: Bitmap? = null
    private var cachedMacsKey: String? = null
    private var onSettingsOpened: (() -> Unit)? = null
    private val frameDims = IntArray(2)
    private val previewCaptureInFlight = AtomicBoolean(false)

    private val displays by lazy { getSystemService(DisplayManager::class.java) }
    private var presentation: MacPresentation? = null
    @Volatile private var visible = false
    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) { syncExternalDisplay() }
        override fun onDisplayRemoved(displayId: Int) { syncExternalDisplay() }
        override fun onDisplayChanged(displayId: Int) { syncExternalDisplay() }
    }

    private fun dp(value: Float) = Desk.dp(this, value)

    private val gpuProbe: Pair<Boolean, String> by lazy {
        val raw = runCatching { TrilithCore.gpuStatus() }.getOrDefault("NO:Unavailable")
        val ok = raw.startsWith("OK:")
        val desc = raw.substringAfter(":", "").ifBlank { if (ok) "Vulkan 1.3" else "Unavailable" }
        ok to desc
    }
    private val hasShaderCompiler: Boolean by lazy {
        runCatching { TrilithCore.hasShaderCompiler() }.getOrDefault(false)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        TrilithPrivilegeManager.init(applicationContext)
        TrilithPrivilegeManager.setOnChangedListener {
            ui.post { if (::settingsContainer.isInitialized) buildSettingsContent() }
        }
        installRamMb = minOf(3072, MacConfig.defaultRamMb(this))
        AppUpdates.installCrashHandler(this)
        AppUpdates.onChange = { if (::settingsContainer.isInitialized) buildSettingsContent() }
        ui.post { AppUpdates.offerCrashReport(this) }
        macConfig = MacConfig.selected(this)
        installer = MacInstaller(this)
        Thread {
            val before = macConfig.shaderCount()
            val after = MacConfig.syncBundledShaders(applicationContext)
            if (after != before) {
                ui.post {
                    buildSettingsContent()
                    refreshHubUi()
                }
            }
        }.start()
        setBarColors(Desk.PAGE, Desk.PAGE)

        rootFrame = FrameLayout(this).apply {
            setBackgroundColor(Desk.PAGE)
            setOnApplyWindowInsetsListener { _, insets ->
                val bars = systemInsets(insets)
                insetTop = bars.top
                insetBottom = bars.bottom
                insetLeft = bars.left
                insetRight = bars.right
                applyInsetsAndLayout()
                insets
            }
        }

        buildHubViews()
        buildSessionViews()

        rootFrame.addView(hubRoot, FrameLayout.LayoutParams(-1, -1))
        rootFrame.addView(sessionRoot, FrameLayout.LayoutParams(-1, -1))

        setContentView(rootFrame)

        if (TrilithCore.state() == 1 || TrilithCore.state() == 3 || TrilithCore.state() == 4) {
            switchToScreen(Screen.SESSION)
        } else {
            switchToScreen(Screen.HUB)
        }

        frameThread.start()
        frameHandler = Handler(frameThread.looper)
    }

    // ============================================================================================
    // HUB VIEW (Trilith Monolith: Machines | Get OS | Config)
    // ============================================================================================

    private fun buildHubViews() {
        hubRoot = FrameLayout(this).apply {
            setBackgroundColor(Desk.PAGE)
        }

        // ---- Machines Tab ----
        val macsContent = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(14f), dp(16f), dp(80f))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        header.addView(ImageView(this).apply {
            setImageDrawable(DeskIcons.icon(this@MainActivity, DeskIcons.Kind.TRILITH, 24f, Desk.ACCENT_LIGHT))
        }, LinearLayout.LayoutParams(dp(26f), dp(26f)).apply { marginEnd = dp(10f) })
        header.addView(TextView(this).apply {
            text = "Trilith"
            textSize = 26f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        }, LinearLayout.LayoutParams(0, -2, 1f))
        macsContent.addView(header, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(14f) })

        // Notice banner (hidden when not needed)
        hubNotice = TextView(this).apply {
            textSize = 13f
            setTextColor(Desk.BAD)
            background = Desk.cardBg(this@MainActivity, Desk.R_CONTROL, Desk.BAD_BG, Desk.HAIRLINE)
            setPadding(dp(14f), dp(10f), dp(14f), dp(10f))
            visibility = View.GONE
        }
        macsContent.addView(hubNotice, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        // Primary Machine Card
        val heroCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(14f), dp(14f), dp(14f), dp(14f))
        }

        val previewFrame = FrameLayout(this).apply {
            background = Desk.cardBg(this@MainActivity, Desk.R_CONTROL, Desk.PAGE, 0)
            clipToOutline = true
            outlineProvider = roundedOutline(dp(12f).toFloat())
            setOnClickListener {
                val st = TrilithCore.state()
                if (st == 1 || st == 3 || st == 4) onStartOrOpenSession()
                else selectHubTab(HubTab.SETTINGS)
            }
        }
        previewImage = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            visibility = View.GONE
        }
        previewPlaceholder = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER
            setImageDrawable(DeskIcons.icon(this@MainActivity, DeskIcons.Kind.MAC, 42f, Desk.FAINT))
        }
        heroStatusBadge = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(9f), dp(4f), dp(9f), dp(4f))
        }
        heroResBadge = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.MONOSPACE
            setTextColor(Desk.TEXT)
            background = Desk.cardBg(this@MainActivity, Desk.R_SMALL, Desk.GLASS_BG, Desk.HAIRLINE)
            setPadding(dp(8f), dp(4f), dp(8f), dp(4f))
        }
        previewFrame.addView(previewImage, FrameLayout.LayoutParams(-1, -1))
        previewFrame.addView(previewPlaceholder, FrameLayout.LayoutParams(-1, -1))
        previewFrame.addView(heroStatusBadge, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.START).apply {
            marginStart = dp(10f)
            topMargin = dp(10f)
        })
        previewFrame.addView(heroResBadge, FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.END).apply {
            marginEnd = dp(10f)
            bottomMargin = dp(10f)
        })
        heroCard.addView(previewFrame, LinearLayout.LayoutParams(-1, dp(152f)))

        // Machine Name + OS Subtitle
        macTitleView = TextView(this).apply {
            text = macConfig.displayName
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        heroCard.addView(macTitleView, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = dp(12f)
            leftMargin = dp(2f)
            rightMargin = dp(2f)
        })
        heroSummary = TextView(this).apply {
            textSize = 13f
            setTextColor(Desk.DIM)
        }
        heroCard.addView(heroSummary, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = dp(2f)
            leftMargin = dp(2f)
            rightMargin = dp(2f)
        })

        // Split Action Row: Primary Blue Rounded-Rect Launch Button + Secondary Square Config Button
        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        startButtonIcon = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_INSIDE
        }
        startButtonLabel = TextView(this).apply {
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
        }
        startButtonBox = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            addView(startButtonIcon, LinearLayout.LayoutParams(dp(16f), dp(16f)).apply { marginEnd = dp(8f) })
            addView(startButtonLabel, LinearLayout.LayoutParams(-2, -2))
            setOnClickListener { onStartOrOpenSession() }
        }
        val configSquareBtn = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER
            setImageDrawable(DeskIcons.icon(this@MainActivity, DeskIcons.Kind.SLIDERS, 19f, Desk.TEXT))
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.RAISED, Desk.HAIRLINE)
            contentDescription = "Configure VM"
            setOnClickListener { selectHubTab(HubTab.SETTINGS) }
        }
        actionRow.addView(startButtonBox, LinearLayout.LayoutParams(0, dp(48f), 1f).apply { marginEnd = dp(10f) })
        actionRow.addView(configSquareBtn, LinearLayout.LayoutParams(dp(48f), dp(48f)))
        heroCard.addView(actionRow, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(14f) })

        heroCard.addView(View(this).apply { setBackgroundColor(Desk.HAIRLINE) },
            LinearLayout.LayoutParams(-1, 1).apply { topMargin = dp(14f) })
        val telemetryStrip = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        fun addTelemetryCol(label: String): TextView {
            val col = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(dp(8f), dp(12f), dp(8f), dp(12f))
            }
            col.addView(TextView(this).apply {
                text = label
                textSize = 11f
                setTextColor(Desk.DIM)
            })
            val valTv = TextView(this).apply {
                textSize = 16f
                typeface = Typeface.DEFAULT
                setTextColor(Desk.TEXT)
                maxLines = 1
            }
            col.addView(valTv, LinearLayout.LayoutParams(-2, -2).apply { topMargin = dp(3f) })
            telemetryStrip.addView(col, LinearLayout.LayoutParams(0, -2, 1f))
            return valTv
        }
        ramTileValue = addTelemetryCol("RAM")
        cpuTileValue = addTelemetryCol("CPUs")
        diskTileValue = addTelemetryCol("Disk")
        heroCard.addView(telemetryStrip, LinearLayout.LayoutParams(-1, -2))
        macsContent.addView(heroCard, LinearLayout.LayoutParams(-1, -2))

        val runtimeCard = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        fun addRuntimeRow(label: String, addDivider: Boolean): TextView {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(14f), dp(11f), dp(14f), dp(11f))
            }
            row.addView(TextView(this).apply {
                text = label
                textSize = 13f
                setTextColor(Desk.DIM)
            }, LinearLayout.LayoutParams(0, -2, 1f))
            val valTv = TextView(this).apply {
                textSize = 13f
                typeface = Typeface.DEFAULT
                setTextColor(Desk.TEXT)
                maxLines = 1
            }
            row.addView(valTv)
            runtimeCard.addView(row)
            if (addDivider) {
                runtimeCard.addView(View(this).apply { setBackgroundColor(Desk.HAIRLINE) }, LinearLayout.LayoutParams(-1, 1))
            }
            return valTv
        }
        osInfoValue = addRuntimeRow("Guest OS", true)
        netInfoValue = addRuntimeRow("Network", true)
        lastUsedTileValue = addRuntimeRow("Last run", false)
        macsContent.addView(runtimeCard, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(12f) })

        otherMacsRow = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
        }
        macsContent.addView(otherMacsRow, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(14f) })

        macsScroll = ScrollView(this).apply {
            defaultFocusHighlightEnabled = false
            addView(macsContent)
        }
        hubRoot.addView(macsScroll, FrameLayout.LayoutParams(-1, -1))

        // ---- Get OS Tab ----
        installContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(14f), dp(16f), dp(80f))
        }
        buildInstallContent()
        installScroll = ScrollView(this).apply {
            defaultFocusHighlightEnabled = false
            visibility = View.GONE
            addView(installContainer)
        }
        hubRoot.addView(installScroll, FrameLayout.LayoutParams(-1, -1))

        // ---- Config Tab ----
        settingsContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(14f), dp(16f), dp(80f))
        }
        buildSettingsContent()
        settingsScroll = ScrollView(this).apply {
            defaultFocusHighlightEnabled = false
            visibility = View.GONE
            addView(settingsContainer)
        }
        hubRoot.addView(settingsScroll, FrameLayout.LayoutParams(-1, -1))

        // ---- Full-Width Docked Bottom Navigation Bar (Machines | Get OS | Config) ----
        val bottomDock = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Desk.PAGE)
        }
        bottomDock.addView(View(this).apply { setBackgroundColor(Desk.HAIRLINE) }, LinearLayout.LayoutParams(-1, 1))
        val tabRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        data class TabHolder(val ind: View, val ic: ImageView, val tv: TextView)
        fun makeDockTab(kind: DeskIcons.Kind, title: String, onClick: () -> Unit): TabHolder {
            val col = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(0, 0, 0, dp(8f))
                setOnClickListener { onClick() }
            }
            val ind = View(this).apply {
                background = Desk.cardBg(this@MainActivity, 99f, Desk.ACCENT_LIGHT, 0)
            }
            col.addView(ind, LinearLayout.LayoutParams(dp(28f), dp(3f)).apply { bottomMargin = dp(6f) })
            val ic = ImageView(this).apply {
                setImageDrawable(DeskIcons.icon(this@MainActivity, kind, 18f, Desk.DIM))
            }
            col.addView(ic, LinearLayout.LayoutParams(dp(20f), dp(20f)).apply { bottomMargin = dp(2f) })
            val tv = TextView(this).apply {
                text = title
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(Desk.DIM)
            }
            col.addView(tv, LinearLayout.LayoutParams(-2, -2))
            tabRow.addView(col, LinearLayout.LayoutParams(0, -2, 1f))
            return TabHolder(ind, ic, tv)
        }

        val mTab = makeDockTab(DeskIcons.Kind.MAC, getString(R.string.tab_machines)) { selectHubTab(HubTab.MACS) }
        val iTab = makeDockTab(DeskIcons.Kind.DOWNLOAD, getString(R.string.tab_get_os)) { selectHubTab(HubTab.INSTALL) }
        val sTab = makeDockTab(DeskIcons.Kind.SETTINGS, getString(R.string.tab_config)) { selectHubTab(HubTab.SETTINGS) }
        tabMacsInd = mTab.ind; tabMacsIcon = mTab.ic; tabMacsLabel = mTab.tv
        tabInstallInd = iTab.ind; tabInstallIcon = iTab.ic; tabInstallLabel = iTab.tv
        tabSettingsInd = sTab.ind; tabSettingsIcon = sTab.ic; tabSettingsLabel = sTab.tv
        bottomDock.addView(tabRow, LinearLayout.LayoutParams(-1, -2))

        hubRoot.addView(bottomDock, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))

        refreshHubUi()
        val hasAnyDisk = macConfig.hasDisk || MacConfig.listMacs(this).any { it.hasDisk }
        selectHubTab(if (hasAnyDisk) HubTab.MACS else HubTab.INSTALL)
    }

    private fun buildSettingsContent() {
        settingsContainer.removeAllViews()
        settingsContainer.addView(TextView(this).apply {
            text = getString(R.string.tab_config)
            textSize = 26f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        fun addHeading(label: String) {
            settingsContainer.addView(TextView(this).apply {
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
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = Desk.cardBg(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
                setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
            }
            card.addView(TextView(this).apply {
                text = title
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.TEXT)
            })
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                background = Desk.cardBg(this@MainActivity, Desk.R_CONTROL, Desk.PAGE, 0)
                setPadding(dp(3f), dp(3f), dp(3f), dp(3f))
            }
            val pills = mutableListOf<Pair<T, TextView>>()
            fun sync() {
                val cur = selected()
                for ((value, tv) in pills) {
                    val on = value == cur
                    tv.background = if (on) Desk.cardBg(this, Desk.R_CONTROL, Desk.ACCENT, 0) else null
                    tv.setTextColor(if (on) Desk.ON_ACCENT else Desk.DIM)
                }
            }
            options.forEach { (value, label) ->
                val pill = TextView(this).apply {
                    text = label
                    textSize = 13f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setPadding(dp(4f), dp(8f), dp(4f), dp(8f))
                    setOnClickListener {
                        onSelect(value)
                        sync()
                        refreshHubUi()
                    }
                }
                pills.add(value to pill)
                row.addView(pill, LinearLayout.LayoutParams(0, -2, 1f))
            }
            sync()
            card.addView(row, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
            card.addView(TextView(this).apply {
                text = subtitle
                textSize = 12f
                setTextColor(Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
            settingsContainer.addView(card, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })
        }

        addHeading(getString(R.string.config_virtual_mac))
        addSegmentedCard(
            getString(R.string.config_profile),
            macConfig.currentProfile()?.let { getString(R.string.config_profile_note) }
                ?: getString(R.string.config_profile_custom),
            listOf(
                MacConfig.PerformanceProfile.ECO to getString(R.string.profile_eco),
                MacConfig.PerformanceProfile.BALANCED to getString(R.string.profile_balanced),
                MacConfig.PerformanceProfile.PERFORMANCE to getString(R.string.profile_performance)
            ),
            { macConfig.currentProfile() },
            { profile ->
                if (profile != null) {
                    macConfig.applyProfile(profile)
                    buildSettingsContent()
                    refreshHubUi()
                }
            }
        )
        run {
            val ramCard = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = Desk.cardBg(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
                setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
            }
            ramCard.addView(TextView(this).apply {
                text = getString(R.string.config_memory)
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.TEXT)
            })
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                background = Desk.cardBg(this@MainActivity, Desk.R_CONTROL, Desk.PAGE, 0)
                setPadding(dp(3f), dp(3f), dp(3f), dp(3f))
            }
            val ramDeviceText = TextView(this).apply {
                textSize = 12f
                setTextColor(Desk.DIM)
            }
            val ramWarnText = TextView(this).apply {
                textSize = 12f
                visibility = View.GONE
            }
            val pills = mutableListOf<Pair<Int, TextView>>()
            fun syncRamCard() {
                val cur = macConfig.ramMb()
                for ((value, tv) in pills) {
                    val on = value == cur
                    tv.background = if (on) Desk.cardBg(this, Desk.R_CONTROL, Desk.ACCENT, 0) else null
                    tv.setTextColor(if (on) Desk.ON_ACCENT else Desk.DIM)
                }
                val check = macConfig.assessRam(cur)
                ramDeviceText.text = getString(R.string.config_memory_note, check.summary)
                if (check.severity == MacConfig.RamSeverity.OK) {
                    ramWarnText.visibility = View.GONE
                } else {
                    ramWarnText.text = check.detail
                    ramWarnText.setTextColor(if (check.severity == MacConfig.RamSeverity.CRITICAL) Desk.BAD else Desk.WARN)
                    ramWarnText.visibility = View.VISIBLE
                }
            }
            MacConfig.RAM_OPTIONS.forEach { mb ->
                val pill = TextView(this).apply {
                    text = "${mb / 1024} GB"
                    textSize = 13f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setPadding(dp(4f), dp(8f), dp(4f), dp(8f))
                    setOnClickListener {
                        macConfig.setRamMb(mb)
                        syncRamCard()
                        refreshHubUi()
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
            getString(R.string.config_cpus),
            getString(R.string.config_cpus_note),
            MacConfig.CPU_OPTIONS.map { it to "$it" },
            { macConfig.cpus() },
            { macConfig.setCpus(it) }
        )

        // Display presets
        addHeading(getString(R.string.config_display))
        val dispCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        dispCard.addView(TextView(this).apply {
            text = getString(R.string.config_resolution)
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        val dispGrid = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val dispViews = mutableListOf<Pair<MacConfig.Resolution, TextView>>()
        fun syncDisplayPills() {
            val (cw, ch) = macConfig.displaySize()
            for ((res, tv) in dispViews) {
                val on = res.w == cw && res.h == ch
                tv.background = Desk.roundedRipple(this, Desk.R_CONTROL, if (on) Desk.ACCENT else Desk.RAISED)
                tv.setTextColor(if (on) Desk.ON_ACCENT else Desk.TEXT)
            }
        }
        for (chunk in MacConfig.DISPLAY_OPTIONS.chunked(3)) {
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            for (idx in 0 until 3) {
                val res = chunk.getOrNull(idx)
                val lp = LinearLayout.LayoutParams(0, -2, 1f).apply {
                    if (idx < 2) marginEnd = dp(6f)
                }
                if (res != null) {
                    val chip = TextView(this).apply {
                        text = res.label
                        textSize = 12f
                        typeface = Typeface.DEFAULT_BOLD
                        gravity = Gravity.CENTER
                        setPadding(dp(6f), dp(9f), dp(6f), dp(9f))
                        setOnClickListener {
                            macConfig.setDisplaySize(res.w, res.h)
                            syncDisplayPills()
                            refreshHubUi()
                        }
                    }
                    dispViews.add(res to chip)
                    row.addView(chip, lp)
                } else {
                    row.addView(View(this), lp)
                }
            }
            dispGrid.addView(row, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        }
        syncDisplayPills()
        dispCard.addView(dispGrid)
        dispCard.addView(TextView(this).apply {
            text = getString(R.string.config_resolution_note)
            textSize = 12f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        settingsContainer.addView(dispCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })

        addSegmentedCard(
            getString(R.string.config_refresh_rate),
            getString(R.string.config_refresh_note),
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
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = Desk.roundedRipple(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
                setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
            }
            val labelView: View = if (subtitle != null) {
                LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    addView(TextView(this@MainActivity).apply {
                        text = title
                        textSize = 15f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(Desk.TEXT)
                    })
                    addView(TextView(this@MainActivity).apply {
                        text = subtitle
                        textSize = 12f
                        setTextColor(Desk.DIM)
                    }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(3f) })
                }
            } else {
                TextView(this).apply {
                    text = title
                    textSize = 15f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Desk.TEXT)
                }
            }
            val pill = TextView(this).apply {
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(dp(12f), dp(5f), dp(12f), dp(5f))
            }
            fun syncPill() {
                val on = isChecked()
                pill.text = getString(if (on) R.string.state_on else R.string.state_off)
                pill.setTextColor(if (on) Desk.GOOD else Desk.DIM)
                pill.background = Desk.capsuleBg(this, if (on) Desk.GOOD_BG else Desk.RAISED, 0, 0)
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

        // Audio, background pause, and thermal protection toggle cards
        addToggleCard(
            title = getString(R.string.config_sound_card),
            subtitle = null,
            isChecked = { macConfig.soundEnabled() },
            onToggle = { macConfig.setSoundEnabled(!macConfig.soundEnabled()) },
        )
        addToggleCard(
            title = getString(R.string.config_bg_pause),
            subtitle = getString(R.string.config_bg_pause_note),
            isChecked = { MacConfig.backgroundPauseEnabled(this) },
            onToggle = { MacConfig.setBackgroundPauseEnabled(this, !MacConfig.backgroundPauseEnabled(this)) },
        )
        addToggleCard(
            title = getString(R.string.config_thermal_guard),
            subtitle = getString(R.string.config_thermal_guard_note),
            isChecked = { MacConfig.thermalGuardEnabled(this) },
            onToggle = { MacConfig.setThermalGuardEnabled(this, !MacConfig.thermalGuardEnabled(this)) },
        )

        // Shared folder & clipboard card
        val sharedRoot = SharedFolder.dir(this)
        val sharedEntries = SharedFolder.list(sharedRoot)
        val sharedCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        sharedCard.addView(TextView(this).apply {
            text = getString(R.string.shared_folder_title)
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        sharedCard.addView(TextView(this).apply {
            val totalSize = SharedFolder.formatSize(SharedFolder.totalBytes(sharedRoot))
            text = getString(R.string.config_shared_summary, sharedEntries.size, totalSize, SharedFolder.WEBDAV_URL)
            textSize = 12f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
        val sharedBtns = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        sharedBtns.addView(TextView(this).apply {
            text = getString(R.string.config_shared_manage)
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ON_ACCENT)
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.ACCENT)
            setPadding(dp(12f), dp(9f), dp(12f), dp(9f))
            setOnClickListener { openSharedFolderManager() }
        }, LinearLayout.LayoutParams(0, -2, 1f).apply { marginEnd = dp(8f) })
        sharedBtns.addView(TextView(this).apply {
            text = getString(R.string.config_shared_copy_url)
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(9f), dp(12f), dp(9f))
            setOnClickListener {
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                cm?.setPrimaryClip(ClipData.newPlainText("Trilith WebDAV", SharedFolder.WEBDAV_URL))
                Toast.makeText(this@MainActivity, getString(R.string.shared_url_copied), Toast.LENGTH_SHORT).show()
            }
        }, LinearLayout.LayoutParams(0, -2, 1f))
        sharedCard.addView(sharedBtns, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        settingsContainer.addView(sharedCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })

        // Session telemetry HUD toggle card
        addToggleCard(
            title = getString(R.string.config_telemetry_hud),
            subtitle = getString(R.string.config_telemetry_hud_note),
            isChecked = { MacConfig.telemetryHudEnabled(this) },
            onToggle = {
                MacConfig.setTelemetryHudEnabled(this, !MacConfig.telemetryHudEnabled(this))
                updateSessionTelemetry()
            },
        )

        // Diagnostics & shaders card
        addHeading(getString(R.string.config_engine_shaders))
        val diagCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        val (vkOk, vkDesc) = gpuProbe
        val shaders = macConfig.shaderCount()
        diagCard.addView(TextView(this).apply {
            text = if (vkOk) "GPU: $vkDesc" else "GPU: CPU fallback ($vkDesc)"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(if (vkOk) Desk.GOOD else Desk.WARN)
        })
        diagCard.addView(TextView(this).apply {
            text = if (hasShaderCompiler) {
                "Shader compiler: On-device Metal -> SPIR-V ($shaders cached)"
            } else {
                "Vulkan shader cache: $shaders translated libraries"
            }
            textSize = 13f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
        val runSelfTest = TextView(this).apply {
            text = "Run Engine Self-Test"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            setOnClickListener { runEngineSelfTest() }
        }
        diagCard.addView(runSelfTest, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        diagCard.addView(TextView(this).apply {
            text = getString(R.string.config_copy_diagnostics)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.TEXT)
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            setOnClickListener { copyDiagnosticsToClipboard() }
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        selfTestText = TextView(this).apply {
            textSize = 12f
            setTextColor(Desk.DIM)
            visibility = View.GONE
        }
        diagCard.addView(selfTestText, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        settingsContainer.addView(diagCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })

        // Privilege tier & VM stability boost (Root / Shizuku / Non-Root)
        addHeading(getString(R.string.config_privilege_boost))
        val privCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        val privStatusView = TextView(this).apply {
            text = getString(R.string.privilege_checking)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        }
        val privDetailView = TextView(this).apply {
            text = getString(R.string.privilege_desc)
            textSize = 12.5f
            setTextColor(Desk.DIM)
        }
        val grantShizukuBtn = TextView(this).apply {
            text = getString(R.string.action_grant_shizuku)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            visibility = View.GONE
            setOnClickListener { TrilithPrivilegeManager.requestShizukuPermission() }
        }
        val disablePhantomBtn = TextView(this).apply {
            text = getString(R.string.action_disable_phantom)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ON_ACCENT)
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.ACCENT)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            visibility = View.GONE
        }
        fun renderPriv(snap: PrivilegeSnapshot) {
            privStatusView.text = "${getString(R.string.config_privilege_tier)}: ${snap.tier.label}"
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
                val updated = TrilithPrivilegeManager.disablePhantomAndWhitelist(packageName)
                ui.post {
                    disablePhantomBtn.isEnabled = true
                    renderPriv(updated)
                    Toast.makeText(this@MainActivity, updated.detail, Toast.LENGTH_SHORT).show()
                }
            }
        }
        privCard.addView(privStatusView)
        privCard.addView(privDetailView, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
        privCard.addView(grantShizukuBtn, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        privCard.addView(disablePhantomBtn, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
        settingsContainer.addView(privCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })
        var privProbed = false
        onSettingsOpened = {
            if (!privProbed) {
                privProbed = true
                thread(name = "Trilith priv probe", isDaemon = true) {
                    val snap = TrilithPrivilegeManager.probe()
                    ui.post { renderPriv(snap) }
                }
            }
        }
        if (currentTab == HubTab.SETTINGS) onSettingsOpened?.invoke()

        // Updates (as in iDesk and Olyvexis): GitHub Releases, checked at launch unless turned off here.
        addHeading("Updates")
        val updateCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(15f), dp(14f), dp(15f), dp(14f))
        }
        updateCard.addView(TextView(this).apply {
            text = "Trilith ${AppUpdates.version(this@MainActivity)}"
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        AppUpdates.lastResult?.let { result ->
            updateCard.addView(TextView(this).apply {
                text = result
                textSize = 13f
                setTextColor(if (AppUpdates.available != null) Desk.ACCENT_LIGHT else Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4f) })
        }
        AppUpdates.available?.let { r ->
            updateCard.addView(TextView(this).apply {
                text = "Update to ${r.version}"
                textSize = 14f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(Desk.ON_ACCENT)
                background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.ACCENT)
                setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
                setOnClickListener { AppUpdates.download(this@MainActivity) }
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        }
        updateCard.addView(TextView(this).apply {
            text = "Check for updates"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, Desk.RAISED)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            setOnClickListener { AppUpdates.check(this@MainActivity, userAsked = true) }
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10f) })
        val autoRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(12f), 0, 0)
        }
        val autoPill = TextView(this).apply {
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(12f), dp(5f), dp(12f), dp(5f))
        }
        fun syncAutoPill() {
            val on = AppUpdates.automatic(this)
            autoPill.text = if (on) "On" else "Off"
            autoPill.setTextColor(if (on) Desk.GOOD else Desk.DIM)
            autoPill.background = Desk.capsuleBg(this, if (on) Desk.GOOD_BG else Desk.RAISED, 0, 0)
        }
        syncAutoPill()
        autoRow.setOnClickListener {
            AppUpdates.setAutomatic(this, !AppUpdates.automatic(this))
            syncAutoPill()
        }
        autoRow.addView(TextView(this).apply {
            text = "Check automatically"
            textSize = 14f
            setTextColor(Desk.TEXT)
        }, LinearLayout.LayoutParams(0, -2, 1f))
        autoRow.addView(autoPill)
        updateCard.addView(autoRow)
        settingsContainer.addView(updateCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })
    }

    private var selectedRelease = MacInstaller.RELEASES.first()
    private var installRamMb = 3072
    private var installCpus = 2
    private var installDeleteAfter = true
    private var installNameText = "Mac 2"

    private fun buildInstallContent() {
        installContainer.removeAllViews()
        installContainer.addView(TextView(this).apply {
            text = if (installer.isBusy) getString(R.string.title_installing) else getString(R.string.tab_get_os)
            textSize = 26f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        if (installer.phase != MacInstaller.Phase.IDLE) {
            val progCard = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = Desk.cardBg(this@MainActivity, Desk.R_CARD, Desk.CARD, Desk.HAIRLINE)
                setPadding(dp(16f), dp(16f), dp(16f), dp(16f))
            }
            progCard.addView(TextView(this).apply {
                text = installer.targetName
                textSize = 20f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.TEXT)
            })
            progCard.addView(TextView(this).apply {
                text = installer.statusMessage
                textSize = 14f
                setTextColor(when (installer.phase) {
                    MacInstaller.Phase.FAILED -> Desk.BAD
                    MacInstaller.Phase.DONE -> Desk.GOOD
                    else -> Desk.DIM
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
                progCard.addView(TextView(this).apply {
                    text = detail
                    textSize = 13f
                    setTextColor(Desk.ACCENT_LIGHT)
                }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
            }

            val actionLabel = if (installer.isBusy) "Cancel" else "Done"
            val actionBg = if (installer.isBusy) Desk.BAD_BG else Desk.ACCENT
            val actionFg = if (installer.isBusy) Desk.BAD else Desk.ON_ACCENT
            progCard.addView(TextView(this).apply {
                text = actionLabel
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(actionFg)
                background = Desk.capsuleBg(this@MainActivity, actionBg)
                setOnClickListener {
                    if (installer.isBusy) installer.cancel()
                    else {
                        installer.resetIfFinished()
                        macConfig = MacConfig.selected(this@MainActivity)
                        buildSettingsContent()
                        selectHubTab(HubTab.MACS)
                    }
                    buildInstallContent()
                }
            }, LinearLayout.LayoutParams(-1, dp(46f)).apply { topMargin = dp(14f) })

            installContainer.addView(progCard)
            return
        }

        fun addHeading(label: String) {
            installContainer.addView(TextView(this).apply {
                text = label
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply {
                topMargin = dp(8f)
                bottomMargin = dp(6f)
                leftMargin = dp(4f)
            })
        }

        addHeading("macOS")
        val verCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
        }
        MacInstaller.RELEASES.forEachIndexed { idx, rel ->
            val selected = rel.id == selectedRelease.id
            val have = installer.haveImage(rel)
            val part = installer.partSize(rel)
            val invalid = (installer.imageFile(rel).exists() && !have) || (part > 0L && installer.resumablePartSize(rel) == 0L)
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(16f), dp(13f), dp(16f), dp(13f))
                setOnClickListener {
                    selectedRelease = rel
                    buildInstallContent()
                }
            }
            val textCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            textCol.addView(TextView(this).apply {
                text = rel.name
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.TEXT)
            })
            val dlNote = when {
                have -> "Downloaded · ${installer.formatGb(installer.imageFile(rel).length())}"
                invalid -> "Unverified or damaged download · Delete and retry"
                part > 0L -> "Partial download · ${installer.formatGb(part)} of ${installer.formatGb(rel.bytes)}"
                else -> "${installer.formatGb(rel.bytes)} download"
            }
            textCol.addView(TextView(this).apply {
                text = dlNote
                textSize = 12f
                setTextColor(if (have) Desk.GOOD else Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(2f) })
            textCol.addView(TextView(this).apply {
                text = rel.note
                textSize = 12f
                setTextColor(Desk.FAINT)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(2f) })
            row.addView(textCol, LinearLayout.LayoutParams(0, -2, 1f))

            if (have || invalid || part > 0L) {
                row.addView(TextView(this).apply {
                    text = "Delete"
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Desk.BAD)
                    setPadding(dp(8f), dp(6f), dp(8f), dp(6f))
                    setOnClickListener {
                        installer.deleteDownload(rel)
                        buildInstallContent()
                    }
                })
            }
            if (selected) {
                row.addView(TextView(this).apply {
                    text = "✓"
                    textSize = 20f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Desk.ACCENT_LIGHT)
                    setPadding(dp(6f), 0, 0, 0)
                })
            }
            verCard.addView(row)
            if (idx < MacInstaller.RELEASES.lastIndex) {
                verCard.addView(View(this).apply { setBackgroundColor(Desk.HAIRLINE) }, LinearLayout.LayoutParams(-1, 1))
            }
        }
        installContainer.addView(verCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(12f) })

        addHeading("New Mac")
        val macCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
            setPadding(dp(16f), dp(12f), dp(16f), dp(14f))
        }
        val nameInput = EditText(this).apply {
            setText(installNameText)
            hint = "Mac name"
            setHintTextColor(Desk.FAINT)
            setTextColor(Desk.TEXT)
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
        macCard.addView(View(this).apply { setBackgroundColor(Desk.HAIRLINE) }, LinearLayout.LayoutParams(-1, 1).apply {
            topMargin = dp(8f)
            bottomMargin = dp(10f)
        })

        macCard.addView(TextView(this).apply {
            text = "Memory"
            textSize = 13f
            setTextColor(Desk.DIM)
        })
        val ramRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = Desk.cardBg(this@MainActivity, Desk.R_CONTROL, Desk.PAGE, 0)
            setPadding(dp(3f), dp(3f), dp(3f), dp(3f))
        }
        listOf(2048 to "2 GB", 3072 to "3 GB", 4096 to "4 GB", 6144 to "6 GB").forEach { (mb, label) ->
            val on = installRamMb == mb
            ramRow.addView(TextView(this).apply {
                text = label
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(if (on) Desk.TEXT else Desk.DIM)
                background = if (on) Desk.cardBg(this@MainActivity, Desk.R_CONTROL, Desk.RAISED, Desk.HAIRLINE) else null
                setPadding(dp(4f), dp(8f), dp(4f), dp(8f))
                setOnClickListener {
                    installRamMb = mb
                    buildInstallContent()
                }
            }, LinearLayout.LayoutParams(0, -2, 1f))
        }
        macCard.addView(ramRow, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = dp(6f)
            bottomMargin = dp(8f)
        })
        val installRamCheck = MacConfig.assessRam(this, installRamMb)
        if (installRamCheck.severity != MacConfig.RamSeverity.OK) {
            macCard.addView(TextView(this).apply {
                text = "${installRamCheck.summary}. ${installRamCheck.detail}"
                textSize = 12f
                setTextColor(if (installRamCheck.severity == MacConfig.RamSeverity.CRITICAL) Desk.BAD else Desk.WARN)
            }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(10f) })
        }

        val delRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setOnClickListener {
                installDeleteAfter = !installDeleteAfter
                buildInstallContent()
            }
        }
        delRow.addView(TextView(this).apply {
            text = getString(R.string.install_delete_after)
            textSize = 14f
            setTextColor(Desk.TEXT)
        }, LinearLayout.LayoutParams(0, -2, 1f))
        delRow.addView(TextView(this).apply {
            text = getString(if (installDeleteAfter) R.string.state_on else R.string.state_off)
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(if (installDeleteAfter) Desk.GOOD else Desk.DIM)
            background = Desk.capsuleBg(this@MainActivity, if (installDeleteAfter) Desk.GOOD_BG else Desk.RAISED, 0, 0)
            setPadding(dp(12f), dp(5f), dp(12f), dp(5f))
        })
        macCard.addView(delRow)
        installContainer.addView(macCard, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(14f) })

        val needed = installer.spaceNeeded(selectedRelease)
        val avail = installer.freeBytes()
        val hasSpace = avail <= 0L || avail >= needed
        val busyVm = TrilithCore.state() != 0 && TrilithCore.state() != 2

        val installBtn = TextView(this).apply {
            text = getString(R.string.action_install_macos)
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(if (!busyVm && hasSpace) Desk.ON_ACCENT else Desk.DIM)
            background = Desk.roundedRipple(this@MainActivity, Desk.R_CONTROL, if (!busyVm && hasSpace) Desk.ACCENT else Desk.RAISED)
            isEnabled = !busyVm && hasSpace
            setOnClickListener {
                installer.startInstall(selectedRelease, installNameText, installRamMb, installCpus, installDeleteAfter) { ok, _ ->
                    ui.post {
                        if (ok) {
                            macConfig = MacConfig.selected(this@MainActivity)
                            buildSettingsContent()
                        }
                        buildInstallContent()
                        refreshHubUi()
                    }
                }
                buildInstallContent()
            }
        }
        installContainer.addView(installBtn, LinearLayout.LayoutParams(-1, dp(48f)))

        installContainer.addView(TextView(this).apply {
            text = if (busyVm) {
                "Stop the running Mac first to install a new Mac."
            } else {
                "Needs about ${installer.formatGb(needed)} free (${installer.formatGb(avail)} available). Keep Trilith open on charger."
            }
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(if (hasSpace) Desk.DIM else Desk.WARN)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8f) })
    }

    private fun selectHubTab(tab: HubTab) {
        currentTab = tab
        macsScroll.visibility = if (tab == HubTab.MACS) View.VISIBLE else View.GONE
        installScroll.visibility = if (tab == HubTab.INSTALL) View.VISIBLE else View.GONE
        settingsScroll.visibility = if (tab == HubTab.SETTINGS) View.VISIBLE else View.GONE

        fun styleTab(ind: View, ic: ImageView, tv: TextView, kind: DeskIcons.Kind, active: Boolean) {
            ind.visibility = if (active) View.VISIBLE else View.INVISIBLE
            ic.setImageDrawable(DeskIcons.icon(this, kind, 18f, if (active) Desk.ACCENT_LIGHT else Desk.DIM))
            tv.setTextColor(if (active) Desk.ACCENT_LIGHT else Desk.DIM)
        }
        styleTab(tabMacsInd, tabMacsIcon, tabMacsLabel, DeskIcons.Kind.MAC, tab == HubTab.MACS)
        styleTab(tabInstallInd, tabInstallIcon, tabInstallLabel, DeskIcons.Kind.DOWNLOAD, tab == HubTab.INSTALL)
        styleTab(tabSettingsInd, tabSettingsIcon, tabSettingsLabel, DeskIcons.Kind.SETTINGS, tab == HubTab.SETTINGS)
        if (tab == HubTab.SETTINGS) onSettingsOpened?.invoke()
    }

    private fun refreshHubUi() {
        val state = TrilithCore.state()
        val hasDisk = macConfig.hasDisk
        val shaders = macConfig.shaderCount()

        macTitleView.text = macConfig.displayName
        val (dw, dh) = macConfig.displaySize()
        heroResBadge.text = "${dw}x${dh} - ${macConfig.refreshHz()}Hz"

        val pf = macConfig.previewFile
        val previewKey = if (pf.exists()) "${pf.path}:${pf.lastModified()}:${pf.length()}" else ""
        if (previewKey != cachedPreviewKey) {
            cachedPreviewKey = previewKey
            cachedPreviewBitmap = if (previewKey.isNotEmpty()) macConfig.loadPreview() else null
        }
        val preview = cachedPreviewBitmap
        if (preview != null) {
            previewImage.setImageBitmap(preview)
            previewImage.visibility = View.VISIBLE
            previewPlaceholder.visibility = View.GONE
        } else {
            previewImage.setImageDrawable(null)
            previewImage.visibility = View.GONE
            previewPlaceholder.visibility = View.VISIBLE
        }

        val (vkOk, _) = gpuProbe
        when {
            !hasDisk -> {
                heroStatusBadge.text = getString(R.string.status_no_installer)
                heroStatusBadge.setTextColor(Desk.WARN)
                heroStatusBadge.background = Desk.cardBg(this, Desk.R_SMALL, Desk.WARN_BG, Desk.HAIRLINE)
            }
            state == 1 -> {
                heroStatusBadge.text = "RUNNING"
                heroStatusBadge.setTextColor(Desk.GOOD)
                heroStatusBadge.background = Desk.cardBg(this, Desk.R_SMALL, Desk.GOOD_BG, Desk.HAIRLINE)
            }
            state == 4 -> {
                heroStatusBadge.text = "PAUSED"
                heroStatusBadge.setTextColor(Desk.WARN)
                heroStatusBadge.background = Desk.cardBg(this, Desk.R_SMALL, Desk.WARN_BG, Desk.HAIRLINE)
            }
            vkOk && (shaders > 0 || hasShaderCompiler) -> {
                heroStatusBadge.text = "VULKAN READY"
                heroStatusBadge.setTextColor(Desk.ACCENT_LIGHT)
                heroStatusBadge.background = Desk.cardBg(this, Desk.R_SMALL, Desk.ACCENT_BG, Desk.HAIRLINE)
            }
            vkOk -> {
                heroStatusBadge.text = "VULKAN · NO SHADERS"
                heroStatusBadge.setTextColor(Desk.WARN)
                heroStatusBadge.background = Desk.cardBg(this, Desk.R_SMALL, Desk.WARN_BG, Desk.HAIRLINE)
            }
            else -> {
                heroStatusBadge.text = "CPU ONLY"
                heroStatusBadge.setTextColor(Desk.WARN)
                heroStatusBadge.background = Desk.cardBg(this, Desk.R_SMALL, Desk.WARN_BG, Desk.HAIRLINE)
            }
        }

        val ramCheck = macConfig.assessRam()
        heroSummary.text = macConfig.summaryLine()
        ramTileValue.text = "${macConfig.ramMb() / 1024} GB"
        ramTileValue.setTextColor(
            when (ramCheck.severity) {
                MacConfig.RamSeverity.CRITICAL -> Desk.BAD
                MacConfig.RamSeverity.WARN -> Desk.WARN
                MacConfig.RamSeverity.OK -> Desk.TEXT
            }
        )
        cpuTileValue.text = "${macConfig.cpus()}"
        diskTileValue.text = macConfig.diskUsageText()
        osInfoValue.text = macConfig.osTitle
        netInfoValue.text = "Ethernet (en0)"
        lastUsedTileValue.text = macConfig.lastUsedText()

        val canBoot = hasDisk && (state == 0 || state == 2) && !bootRequested
        val isActive = state == 1 || state == 3 || state == 4
        val btnEnabled = isActive || canBoot
        startButtonBox.isEnabled = btnEnabled
        startButtonLabel.text = when {
            state == 1 -> getString(R.string.action_open_display)
            state == 4 -> getString(R.string.action_resume_mac)
            state == 3 -> getString(R.string.action_starting)
            else -> getString(R.string.action_launch_mac)
        }
        startButtonBox.background = Desk.roundedRipple(this, Desk.R_CONTROL, if (btnEnabled) Desk.ACCENT else Desk.RAISED)
        val fg = if (btnEnabled) Desk.ON_ACCENT else Desk.DIM
        startButtonLabel.setTextColor(fg)
        startButtonIcon.setImageDrawable(DeskIcons.icon(this, DeskIcons.Kind.PLAY, 16f, fg))

        val errorNotice = MacService.lastError
        when {
            errorNotice != null -> {
                hubNotice.text = errorNotice
                hubNotice.setTextColor(Desk.BAD)
                hubNotice.background = Desk.cardBg(this, Desk.R_CONTROL, Desk.BAD_BG, Desk.HAIRLINE)
                hubNotice.setOnClickListener(null)
                hubNotice.visibility = View.VISIBLE
            }
            !hasDisk -> {
                hubNotice.text = getString(R.string.notice_no_installer)
                hubNotice.setTextColor(Desk.WARN)
                hubNotice.background = Desk.cardBg(this, Desk.R_CONTROL, Desk.WARN_BG, Desk.HAIRLINE)
                hubNotice.setOnClickListener { selectHubTab(HubTab.INSTALL) }
                hubNotice.visibility = View.VISIBLE
            }
            !isActive && ramCheck.severity != MacConfig.RamSeverity.OK -> {
                val crit = ramCheck.severity == MacConfig.RamSeverity.CRITICAL
                hubNotice.text = "${ramCheck.summary}. ${ramCheck.detail} Tap to adjust memory."
                hubNotice.setTextColor(if (crit) Desk.BAD else Desk.WARN)
                hubNotice.background = Desk.cardBg(this, Desk.R_CONTROL, if (crit) Desk.BAD_BG else Desk.WARN_BG, Desk.HAIRLINE)
                hubNotice.setOnClickListener { selectHubTab(HubTab.SETTINGS) }
                hubNotice.visibility = View.VISIBLE
            }
            else -> {
                hubNotice.setOnClickListener(null)
                hubNotice.visibility = View.GONE
            }
        }

        if (::selfTestText.isInitialized) {
            val diag = diagnostic
            if (diag != null) {
                selfTestText.text = diag
                selfTestText.visibility = View.VISIBLE
            }
        }

        val allMacs = MacConfig.listMacs(this)
        val macsKey = "${macConfig.id}|" + allMacs.joinToString(",") { "${it.id}:${it.summaryLine()}" }
        if (macsKey != cachedMacsKey) {
            cachedMacsKey = macsKey
            if (allMacs.size > 1) {
                otherMacsRow.removeAllViews()
                otherMacsRow.visibility = View.VISIBLE
                otherMacsRow.addView(TextView(this).apply {
                    text = "Workstations"
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Desk.DIM)
                }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(6f); leftMargin = dp(4f) })
                for (m in allMacs) {
                    if (m.id == macConfig.id) continue
                    val card = LinearLayout(this).apply {
                        orientation = LinearLayout.HORIZONTAL
                        gravity = Gravity.CENTER_VERTICAL
                        background = Desk.roundedRipple(this@MainActivity, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
                        setPadding(dp(15f), dp(12f), dp(15f), dp(12f))
                        setOnClickListener {
                            if (TrilithCore.state() == 0 || TrilithCore.state() == 2) {
                                MacConfig.select(this@MainActivity, m.id)
                                macConfig = m
                                buildSettingsContent()
                                refreshHubUi()
                            }
                        }
                    }
                    val col = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
                    col.addView(TextView(this).apply {
                        text = m.displayName
                        textSize = 15f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(Desk.TEXT)
                    })
                    col.addView(TextView(this).apply {
                        text = m.summaryLine()
                        textSize = 12f
                        setTextColor(Desk.DIM)
                    })
                    card.addView(col, LinearLayout.LayoutParams(0, -2, 1f))
                    card.addView(ImageView(this).apply {
                        setImageDrawable(DeskIcons.icon(this@MainActivity, DeskIcons.Kind.CHEVRON_RIGHT, 16f, Desk.FAINT))
                    })
                    otherMacsRow.addView(card, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(8f) })
                }
            } else {
                otherMacsRow.removeAllViews()
                otherMacsRow.visibility = View.GONE
            }
        }
    }

    private fun runEngineSelfTest() {
        if (testing || (TrilithCore.state() != 0 && TrilithCore.state() != 2)) return
        testing = true
        diagnostic = "Running engine self-test..."
        refreshHubUi()
        Thread {
            val result = try {
                TrilithCore.selfTest()
            } catch (e: Throwable) {
                "Self-test failed: ${e.message}"
            }
            ui.post {
                diagnostic = result
                testing = false
                refreshHubUi()
            }
        }.start()
    }

    // ============================================================================================
    // SESSION VIEW (Trilith Docked Top HUD + Adaptive Trackpad / Fullscreen + ModifierRow)
    // ============================================================================================

    private fun buildSessionViews() {
        sessionRoot = FrameLayout(this).apply {
            setBackgroundColor(Desk.PAGE)
            visibility = View.GONE
        }

        screen = SurfaceView(this).apply {
            holder.addCallback(object : SurfaceHolder.Callback {
                override fun surfaceCreated(holder: SurfaceHolder) {
                    synchronized(surfaceLock) {
                        activeSurface = holder.surface
                        surfaceEpoch++
                        frameGeneration = 0L
                    }
                }
                override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                    synchronized(surfaceLock) {
                        activeSurface = holder.surface
                        surfaceEpoch++
                        frameGeneration = 0L
                    }
                }
                override fun surfaceDestroyed(holder: SurfaceHolder) {
                    synchronized(surfaceLock) {
                        activeSurface = null
                        surfaceEpoch++
                        frameGeneration = 0L
                    }
                    TrilithCore.wakeFrame()
                }
            })
        }

        placeholder = TextView(this).apply {
            text = "Booting macOS..."
            textSize = 14f
            gravity = Gravity.CENTER
            setTextColor(Desk.DIM)
            isClickable = false
            isFocusable = false
        }

        trackpad = Trackpad().apply {
            onFourFingerTap = {
                if (controlsHidden) {
                    controlsHidden = false
                    updateSessionLayout()
                }
            }
            onFirstInteraction = {
                if (::trackpadHints.isInitialized && trackpadHints.alpha > 0.35f) {
                    trackpadHints.animate().alpha(0.35f).setDuration(300).start()
                }
            }
        }

        displayContainer = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            clipToOutline = true
            setOnTouchListener { view, event ->
                trackpad.onTouch(view, event)
            }
            setOnHoverListener { _, event -> trackpad.onMouse(event) }
            setOnGenericMotionListener { _, event -> trackpad.onMouse(event) }
            addView(screen, FrameLayout.LayoutParams(-1, -1, Gravity.CENTER))
            addView(placeholder, FrameLayout.LayoutParams(-1, -1))
        }
        sessionRoot.addView(displayContainer)

        // Hidden IME EditText sentinel for soft keyboard input
        typing = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS or
                InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
            imeOptions = EditorInfo.IME_ACTION_DONE
            setText(SENTINEL)
            setSelection(1)
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable) {
                    if (s.isEmpty()) Keys.tap(Keys.BACKSPACE)
                    else for (ch in s.drop(1)) Keys.type(ch)
                    if (s.toString() != SENTINEL) {
                        removeTextChangedListener(this)
                        setText(SENTINEL)
                        setSelection(1)
                        addTextChangedListener(this)
                    }
                }
            })
            setOnEditorActionListener { _, _, _ -> Keys.tap(Keys.ENTER); true }
            alpha = 0f
        }
        sessionRoot.addView(typing, FrameLayout.LayoutParams(1, 1))

        // Upright Trackpad Deck + Click / Right-click buttons
        trackpadPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(this@MainActivity, Desk.PAD_RADIUS, Desk.RAISED, 0)
            clipToOutline = true
            outlineProvider = roundedOutline(dp(Desk.PAD_RADIUS).toFloat())
        }
        val padBox = FrameLayout(this)
        trackpadSurface = View(this).apply {
            setOnTouchListener { v, e ->
                if (e.actionMasked == MotionEvent.ACTION_DOWN) clearKeyboardFocus()
                trackpad.onTouch(v, e)
            }
            setOnHoverListener { _, e -> trackpad.onMouse(e) }
            setOnGenericMotionListener { _, e -> trackpad.onMouse(e) }
        }
        padBox.addView(trackpadSurface, FrameLayout.LayoutParams(-1, -1))

        trackpadHints = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            isClickable = false
            isFocusable = false
        }
        listOf(
            listOf("One finger" to "Move", "Tap" to "Click"),
            listOf("Two fingers" to "Scroll", "Two-finger tap" to "Right-click")
        ).forEach { gestures ->
            val row = LinearLayout(this).apply { gravity = Gravity.CENTER }
            gestures.forEach { (gesture, action) ->
                val hint = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    gravity = Gravity.CENTER
                    setPadding(dp(4f), 0, dp(4f), 0)
                }
                hint.addView(TextView(this).apply {
                    text = gesture
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Desk.DIM)
                    gravity = Gravity.CENTER
                })
                hint.addView(TextView(this).apply {
                    text = action
                    textSize = 11f
                    setTextColor(Desk.FAINT)
                })
                row.addView(hint, LinearLayout.LayoutParams(dp(106f), -2))
            }
            trackpadHints.addView(row, LinearLayout.LayoutParams(-2, -2).apply { bottomMargin = dp(12f) })
        }
        padBox.addView(trackpadHints, FrameLayout.LayoutParams(-2, -2, Gravity.CENTER))

        trackpadCompactLabel = TextView(this).apply {
            text = "Trackpad"
            textSize = 13f
            setTextColor(Desk.FAINT)
            visibility = View.GONE
        }
        padBox.addView(trackpadCompactLabel, FrameLayout.LayoutParams(-2, -2, Gravity.CENTER))

        trackpadPanel.addView(padBox, LinearLayout.LayoutParams(-1, 0, 1f))
        trackpadPanel.addView(View(this).apply { setBackgroundColor(Desk.HAIRLINE) }, LinearLayout.LayoutParams(-1, 1))

        mouseButtonsRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        mouseButtonsRow.addView(buildMouseButton("Click", 0), LinearLayout.LayoutParams(0, -1, 1f))
        mouseButtonsRow.addView(View(this).apply { setBackgroundColor(Desk.HAIRLINE) }, LinearLayout.LayoutParams(1, -1))
        mouseButtonsRow.addView(buildMouseButton("Right-click", 1), LinearLayout.LayoutParams(0, -1, 1f))
        trackpadPanel.addView(mouseButtonsRow, LinearLayout.LayoutParams(-1, dp(52f)))
        sessionRoot.addView(trackpadPanel)

        // Edge-docked top HUD strip (replaces floating glass capsule)
        sessionHud = buildSessionHud()
        sessionRoot.addView(sessionHud)

        // Subtle top-right reveal handle when HUD is hidden
        revealHandle = View(this).apply {
            background = Desk.cardBg(this@MainActivity, 99f, Desk.ACCENT, 0)
            visibility = View.GONE
            setOnClickListener {
                controlsHidden = false
                updateSessionLayout()
            }
        }
        sessionRoot.addView(revealHandle)

        // ModifierRow accessory bar (visible while soft keyboard is open)
        val (modBar, cleanup) = SessionOverlay.buildModifierRow(this) { toggleKeyboard(false) }
        modifierBar = modBar
        cleanupModifierBar = cleanup
        modifierBar.visibility = View.GONE
        sessionRoot.addView(modifierBar)

        // Stopped overlay
        stoppedContainer = FrameLayout(this).apply {
            setBackgroundColor(Desk.GLASS_BG)
            visibility = View.GONE
        }
        sessionRoot.addView(stoppedContainer, FrameLayout.LayoutParams(-1, -1))

        sessionRoot.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            updateSessionLayout()
        }
    }

    private fun buildMouseButton(title: String, button: Int): TextView = TextView(this).apply {
        text = title
        textSize = 15f
        typeface = Typeface.DEFAULT_BOLD
        gravity = Gravity.CENTER
        setTextColor(Desk.DIM)
        setOnTouchListener { v, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    v.setBackgroundColor(Desk.RAISED)
                    (v as TextView).setTextColor(Color.WHITE)
                    TrilithCore.mouseButton(button, true)
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    v.setBackgroundColor(Color.TRANSPARENT)
                    (v as TextView).setTextColor(Desk.DIM)
                    TrilithCore.mouseButton(button, false)
                    Keys.StickyKeys.releaseAll()
                    true
                }
                else -> true
            }
        }
    }

    private fun buildSessionHud(): LinearLayout {
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Desk.PAGE)
        }
        hudStatus = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14f), 0, dp(14f), 0)
            addView(ImageView(this@MainActivity).apply {
                setImageDrawable(DeskIcons.icon(this@MainActivity, DeskIcons.Kind.MAC, 18f, Desk.GOOD))
            }, LinearLayout.LayoutParams(dp(18f), dp(18f)).apply { marginEnd = dp(8f) })
        }
        hudTitle = TextView(this).apply {
            text = macConfig.displayName
            textSize = 15f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setTextColor(Desk.TEXT)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        hudStatus.addView(hudTitle, LinearLayout.LayoutParams(0, -2, 1f))
        hudTelemetry = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.MONOSPACE
            setTextColor(Desk.DIM)
            background = Desk.capsuleBg(this@MainActivity, Desk.RAISED, 0, 0)
            setPadding(dp(8f), dp(2f), dp(8f), dp(2f))
        }
        hudStatus.addView(hudTelemetry, LinearLayout.LayoutParams(-2, -2))
        bar.addView(hudStatus, LinearLayout.LayoutParams(-1, dp(26f)))
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }

        fun addTool(kind: DeskIcons.Kind, desc: String, tint: Int = Desk.CONTROL_ICON, onClick: () -> Unit): ImageView {
            val btn = ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER
                setImageDrawable(DeskIcons.icon(this@MainActivity, kind, 18f, tint))
                background = Desk.capsuleBg(this@MainActivity, Desk.CONTROL_FILL)
                contentDescription = desc
                setOnClickListener { onClick() }
            }
            row.addView(btn, LinearLayout.LayoutParams(dp(Desk.CONTROL_SIZE), dp(Desk.CONTROL_SIZE)).apply { marginStart = dp(2f) })
            return btn
        }

        addTool(DeskIcons.Kind.EYE_SLASH, "Hide HUD") {
            controlsHidden = true
            toggleKeyboard(false)
            updateSessionLayout()
        }
        addTool(DeskIcons.Kind.KEYBOARD, "Keyboard") {
            toggleKeyboard(!keyboardOpen)
        }
        hudZoomIcon = addTool(DeskIcons.Kind.ZOOM_IN, "Fullscreen") {
            fullscreenZoom = !fullscreenZoom
            updateSessionLayout()
        }
        addTool(DeskIcons.Kind.INFO, "Details") {
            val up = if (sessionStartedMs > 0L) (System.currentTimeMillis() - sessionStartedMs) / 1000L else 0L
            SessionOverlay.showDetailsDialog(
                this,
                macConfig,
                up,
                presentation?.display?.let { display ->
                    val mode = display.mode
                    "${display.name} · ${mode.physicalWidth}×${mode.physicalHeight}"
                },
                if (guestW > 0 && guestH > 0) guestW to guestH else null,
                onOpenSharedFolder = { openSharedFolderManager() }
            ) { updateSessionLayout() }
        }
        addTool(DeskIcons.Kind.POWER, "Shut down", Desk.BAD) {
            onPowerTapped()
        }

        bar.addView(row, LinearLayout.LayoutParams(-1, dp(50f)))
        return bar
    }

    private fun applyInsetsAndLayout() {
        hubRoot.setPadding(insetLeft, insetTop, insetRight, insetBottom)
        if (currentScreen == Screen.SESSION) {
            updateSessionLayout()
        }
    }

    private fun switchToScreen(next: Screen) {
        currentScreen = next
        if (next == Screen.HUB) {
            ui.removeCallbacks(telemetryPoll)
            toggleKeyboard(false)
            hubRoot.visibility = View.VISIBLE
            sessionRoot.visibility = View.GONE
            setBarColors(Desk.PAGE, Desk.PAGE)
            refreshHubUi()
        } else {
            hudTitle.text = macConfig.displayName
            hubRoot.visibility = View.GONE
            sessionRoot.visibility = View.VISIBLE
            updateSessionTelemetry()
            ui.removeCallbacks(telemetryPoll)
            ui.postDelayed(telemetryPoll, if (hasFrame) 5_000L else 1_000L)
            updateSessionLayout()
        }
    }

    /** Android 15 draws every app edge to edge and ignores bar colours; the page background shows behind the bars there. */
    @Suppress("DEPRECATION")
    private fun setBarColors(status: Int, navigation: Int) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.VANILLA_ICE_CREAM) return
        window.statusBarColor = status
        window.navigationBarColor = navigation
    }

    /** System bars plus the keyboard, as the old systemWindowInsets gave them under adjustResize. */
    private fun systemInsets(insets: WindowInsets): android.graphics.Insets =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime())
        } else {
            @Suppress("DEPRECATION")
            insets.systemWindowInsets
        }

    private fun updateSessionLayout() {
        val rw = sessionRoot.width
        val rh = sessionRoot.height
        if (rw <= 0 || rh <= 0) return

        val availW = (rw - insetLeft - insetRight).coerceAtLeast(1)
        val availH = (rh - insetTop - insetBottom).coerceAtLeast(1)
        val landscape = availW > availH
        val compactHeight = availH < dp(540f)
        val isFullscreenMode = landscape || compactHeight || fullscreenZoom

        val aspect = if (guestW > 0 && guestH > 0) {
            guestW.toFloat() / guestH.toFloat()
        } else {
            val (cw, ch) = macConfig.displaySize()
            cw.toFloat() / ch.toFloat()
        }

        val state = TrilithCore.state()
        val stopped = state == 2 && !bootRequested

        sessionRoot.setBackgroundColor(if (isFullscreenMode) Color.BLACK else Desk.PAGE)
        setBarColors(
            status = if (isFullscreenMode) Color.BLACK else Desk.CARD,
            navigation = if (keyboardOpen) Desk.PAGE else if (isFullscreenMode) Color.BLACK else Desk.PAGE,
        )

        val modBarH = if (keyboardOpen && !stopped) dp(46f) else 0
        if (keyboardOpen && !stopped) {
            modifierBar.visibility = View.VISIBLE
            modifierBar.layoutParams = FrameLayout.LayoutParams(availW, modBarH).apply {
                leftMargin = insetLeft
                topMargin = (rh - insetBottom - modBarH).coerceAtLeast(insetTop)
            }
        } else {
            modifierBar.visibility = View.GONE
        }

        val zoomIconKind = if (isFullscreenMode) DeskIcons.Kind.ZOOM_OUT else DeskIcons.Kind.ZOOM_IN
        hudZoomIcon.setImageDrawable(DeskIcons.icon(this, zoomIconKind, 18f, if (fullscreenZoom) Desk.ON_ACCENT else Desk.CONTROL_ICON))
        hudZoomIcon.background = Desk.capsuleBg(this, if (fullscreenZoom) Desk.ACCENT else Desk.CONTROL_FILL)
        hudStatus.visibility = if (isFullscreenMode) View.GONE else View.VISIBLE

        val showHud = !stopped && !controlsHidden && !keyboardOpen
        val hudH = dp(if (isFullscreenMode) 50f else 76f)
        if (showHud) {
            sessionHud.visibility = View.VISIBLE
            sessionHud.layoutParams = FrameLayout.LayoutParams(availW, hudH).apply {
                leftMargin = insetLeft
                topMargin = insetTop
            }
        } else {
            sessionHud.visibility = View.GONE
        }

        revealHandle.visibility = if (!stopped && controlsHidden && !keyboardOpen) View.VISIBLE else View.GONE
        revealHandle.layoutParams = FrameLayout.LayoutParams(dp(44f), dp(4f), Gravity.TOP or Gravity.END).apply {
            topMargin = insetTop + dp(6f)
            rightMargin = insetRight + dp(12f)
        }

        if (isFullscreenMode) {
            trackpadPanel.visibility = View.GONE

            // Offset display below slim HUD when visible in fullscreen so macOS menu bar isn't covered
            val dispTop = insetTop + (if (showHud) hudH else 0)
            val dispH = (availH - (if (showHud) hudH else 0) - modBarH).coerceAtLeast(dp(120f))
            displayContainer.background = null
            displayContainer.outlineProvider = ViewOutlineProvider.BACKGROUND
            displayContainer.layoutParams = FrameLayout.LayoutParams(availW, dispH).apply {
                leftMargin = insetLeft
                topMargin = dispTop
            }
            updateSurfaceChildSize(availW, dispH, aspect)
        } else {
            val sidePad = dp(14f)
            val gap = dp(10f)
            val colW = (availW - sidePad * 2).coerceAtLeast(dp(160f))
            val dispTop = insetTop + (if (showHud) hudH + gap else dp(6f))
            val maxScreenH = if (keyboardOpen) (availH - modBarH - dp(24f)).coerceAtLeast(dp(140f)) else (availH * 0.44f).roundToInt()
            val desiredScreenH = (colW / aspect).roundToInt().coerceIn(dp(140f), maxScreenH)

            displayContainer.background = Desk.cardBg(this, Desk.R_CONTROL, Color.BLACK, Desk.HAIRLINE)
            displayContainer.outlineProvider = roundedOutline(dp(12f).toFloat())
            displayContainer.layoutParams = FrameLayout.LayoutParams(colW, desiredScreenH).apply {
                leftMargin = insetLeft + sidePad
                topMargin = dispTop
            }
            updateSurfaceChildSize(colW, desiredScreenH, aspect)

            if (!keyboardOpen && !stopped) {
                val padTop = dispTop + desiredScreenH + gap
                val padBottom = rh - insetBottom - dp(8f)
                val padH = (padBottom - padTop).coerceAtLeast(0)
                if (padH >= dp(110f)) {
                    trackpadPanel.visibility = View.VISIBLE
                    trackpadPanel.layoutParams = FrameLayout.LayoutParams(colW, padH).apply {
                        leftMargin = insetLeft + sidePad
                        topMargin = padTop
                    }
                    val compactPad = padH < dp(230f)
                    trackpadHints.visibility = if (compactPad) View.GONE else View.VISIBLE
                    trackpadCompactLabel.visibility = if (compactPad) View.VISIBLE else View.GONE
                    mouseButtonsRow.layoutParams = LinearLayout.LayoutParams(-1, dp(if (compactPad) 44f else 52f))
                } else {
                    trackpadPanel.visibility = View.GONE
                }
            } else {
                trackpadPanel.visibility = View.GONE
            }
        }
    }

    private fun updateSurfaceChildSize(containerW: Int, containerH: Int, aspect: Float) {
        if (containerW <= 0 || containerH <= 0) return
        val gw = if (guestW > 0) guestW.toFloat() else aspect * 1000f
        val gh = if (guestH > 0) guestH.toFloat() else 1000f
        val scale = min(containerW / gw, containerH / gh)
        val tw = (gw * scale).roundToInt().coerceAtLeast(1)
        val th = (gh * scale).roundToInt().coerceAtLeast(1)
        val lp = screen.layoutParams
        if (lp == null || lp.width != tw || lp.height != th) {
            screen.layoutParams = FrameLayout.LayoutParams(tw, th, Gravity.CENTER)
        }
    }

    private fun toggleKeyboard(open: Boolean) {
        keyboardOpen = open
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        if (open) {
            typing.requestFocus()
            imm.showSoftInput(typing, InputMethodManager.SHOW_IMPLICIT)
        } else {
            clearKeyboardFocus()
            imm.hideSoftInputFromWindow(typing.windowToken, 0)
            Keys.StickyKeys.releaseAll()
        }
        updateSessionLayout()
    }

    private fun clearKeyboardFocus() {
        if (keyboardOpen) {
            keyboardOpen = false
            updateSessionLayout()
        }
        typing.clearFocus()
        (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(typing.windowToken, 0)
    }

    private fun onStartOrOpenSession() {
        val state = TrilithCore.state()
        if (state == 4) {
            if (!hasFrame) {
                placeholder.text = "Resuming Mac..."
                placeholder.visibility = View.VISIBLE
            }
            MacService.resumeNow(applicationContext) {
                if (visible) {
                    syncExternalDisplay()
                    refreshHubUi()
                    if (currentScreen == Screen.SESSION) updateSessionLayout()
                }
            }
            switchToScreen(Screen.SESSION)
            return
        }
        if (state == 1 || state == 3) {
            switchToScreen(Screen.SESSION)
            return
        }
        val ramCheck = macConfig.assessRam()
        if (ramCheck.severity != MacConfig.RamSeverity.OK) {
            SessionOverlay.showRamWarningDialog(
                this,
                ramCheck,
                onUseRecommended = {
                    macConfig.setRamMb(ramCheck.recommendedMb)
                    buildSettingsContent()
                    refreshHubUi()
                    startMacBoot()
                },
                onLaunchAnyway = { startMacBoot() }
            )
            return
        }
        startMacBoot()
    }

    private fun startMacBoot() {
        if (!macConfig.hasDisk) return
        bootRequested = true
        hasFrame = false
        guestW = 0
        guestH = 0
        frameGeneration = 0L
        previewCapturedForBoot = false
        sessionStartedMs = System.currentTimeMillis()
        controlsHidden = false
        keyboardOpen = false
        stoppedContainer.visibility = View.GONE
        screen.visibility = if (presentation == null) View.VISIBLE else View.GONE
        placeholder.text = "Starting Mac..."
        placeholder.visibility = View.VISIBLE
        MacService.lastError = null
        macConfig.markUsedNow()

        val displaySize = externalDisplay()?.let { externalMacSize(it) }
        switchToScreen(Screen.SESSION)
        startForegroundService(
            Intent(this, MacService::class.java)
                .putExtra(MacService.EXTRA_DIR, macConfig.dir.path)
                .putExtra(MacService.EXTRA_RAM, macConfig.ramMb())
                .putExtra(MacService.EXTRA_CPUS, macConfig.cpus())
                .putExtra(MacService.EXTRA_DISPLAY_WIDTH, displaySize?.first ?: 0)
                .putExtra(MacService.EXTRA_DISPLAY_HEIGHT, displaySize?.second ?: 0)
        )
    }

    private fun onPowerTapped() {
        val state = TrilithCore.state()
        if (state == 1 || state == 3 || state == 4) {
            SessionOverlay.showShutdownConfirm(this) {
                MacService.cancelPendingPause()
                capturePreviewNow {
                    stopService(Intent(this, MacService::class.java))
                    switchToScreen(Screen.HUB)
                }
            }
        } else {
            switchToScreen(Screen.HUB)
        }
    }

    private fun showStoppedOverlay() {
        stoppedContainer.removeAllViews()
        val card = SessionOverlay.buildStoppedCard(
            this,
            MacService.lastError ?: TrilithCore.exitReason(),
            onRestart = { onStartOrOpenSession() },
            onBackToMacs = { switchToScreen(Screen.HUB) }
        )
        stoppedContainer.addView(card, FrameLayout.LayoutParams(dp(320f), -2, Gravity.CENTER))
        stoppedContainer.visibility = View.VISIBLE
        toggleKeyboard(false)
        updateSessionLayout()
    }

    // ============================================================================================
    // LIFECYCLE, EXTERNAL DISPLAY, POLLING & INPUT
    // ============================================================================================

    override fun onStart() {
        super.onStart()
        if (currentTab == HubTab.INSTALL) buildInstallContent()
        visible = true
        if (TrilithCore.state() == 4 && !hasFrame) {
            placeholder.text = "Resuming Mac..."
            placeholder.visibility = View.VISIBLE
        }
        MacService.onForeground(applicationContext) {
            if (visible) {
                syncExternalDisplay()
                refreshHubUi()
                if (currentScreen == Screen.SESSION) updateSessionLayout()
            }
        }
        displays.registerDisplayListener(displayListener, ui)
        syncExternalDisplay()
        frameHandler.removeCallbacks(framePoll)
        frameHandler.post(framePoll)
        ui.removeCallbacks(refresh)
        ui.post(refresh)
    }

    override fun onStop() {
        visible = false
        frameHandler.removeCallbacks(framePoll)
        TrilithCore.wakeFrame()
        ui.removeCallbacks(refresh)
        displays.unregisterDisplayListener(displayListener)
        presentation?.dismiss()
        presentation = null
        screen.visibility = View.VISIBLE
        placeholder.text = "Mac display"
        placeholder.visibility = if (hasFrame) View.GONE else View.VISIBLE
        Keys.releaseAllHeld()
        if (::trackpad.isInitialized) trackpad.releaseInputs()
        if (!isChangingConfigurations && !installer.isBusy) {
            MacService.onBackground(applicationContext, MacConfig.backgroundPauseEnabled(this))
        }
        super.onStop()
    }

    // Trilith does not opt in to predictive back (enableOnBackInvokedCallback), so Android still routes Back here.
    // Moving to OnBackInvokedCallback changes how Back leaves the app and needs testing on a device first.
    @Deprecated("Android routes Back here until the app opts in to predictive back")
    @Suppress("DEPRECATION")
    override fun onBackPressed() {
        if (currentScreen == Screen.SESSION) {
            if (keyboardOpen) {
                toggleKeyboard(false)
                return
            }
            switchToScreen(Screen.HUB)
            return
        }
        if (currentTab != HubTab.MACS) {
            selectHubTab(HubTab.MACS)
            return
        }
        super.onBackPressed()
    }

    private fun externalDisplay(): Display? {
        val ownDisplayId = window.decorView.display?.displayId
        return displays.getDisplays(DisplayManager.DISPLAY_CATEGORY_PRESENTATION)
            .firstOrNull {
                it.displayId != Display.DEFAULT_DISPLAY &&
                    it.displayId != ownDisplayId && it.state == Display.STATE_ON
            }
    }

    private fun externalMacSize(display: Display): Pair<Int, Int>? {
        val mode = display.mode
        val rotated = display.rotation == Surface.ROTATION_90 || display.rotation == Surface.ROTATION_270
        val width = if (rotated) mode.physicalHeight else mode.physicalWidth
        val height = if (rotated) mode.physicalWidth else mode.physicalHeight
        if (width <= 0 || height <= 0) return null
        // Stay within the renderer's supported mode sizes while preserving aspect ratio.
        val scale = minOf(1.0, 3840.0 / width, 2160.0 / height)
        val w = (width * scale).roundToInt()
        val h = (height * scale).roundToInt()
        return if (w >= 640 && h >= 480) w to h else null
    }

    private fun syncExternalDisplay() {
        if (!visible) return
        val external = if (TrilithCore.state() == 1) externalDisplay() else null
        if (presentation?.display?.displayId == external?.displayId) return
        presentation?.dismiss()
        presentation = null
        synchronized(surfaceLock) {
            surfaceEpoch++
            frameGeneration = 0L
        }
        if (external != null) {
            val next = MacPresentation(this, external) {
                synchronized(surfaceLock) {
                    surfaceEpoch++
                    frameGeneration = 0L
                }
            }
            if (runCatching { next.show() }.isSuccess) {
                next.updateGuestSize(guestW, guestH)
                presentation = next
            }
        }
        if (presentation != null) {
            screen.visibility = View.GONE
            placeholder.text = "Mac on ${external?.name}\nTouch here to control it"
            placeholder.visibility = View.VISIBLE
        } else {
            screen.visibility = View.VISIBLE
            placeholder.text = "Mac display"
            placeholder.visibility = if (hasFrame) View.GONE else View.VISIBLE
        }
    }

    private val refresh = object : Runnable {
        override fun run() {
            val state = TrilithCore.state()
            if (state != lastVmState) {
                lastVmState = state
                syncExternalDisplay()
                if (state == 2 && currentScreen == Screen.SESSION && !bootRequested) {
                    showStoppedOverlay()
                }
            }
            if (state != 0 && state != 2 || MacService.lastError != null) bootRequested = false
            // Only when it changes: setting a window flag relayouts the whole window, even to the same value
            // (every 1.5 s, the UI thread and RenderThread redid the layout for nothing while the Mac ran).
            val keepOn = state == 1
            val hasKeepOn = window.attributes.flags and WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON != 0
            if (keepOn && !hasKeepOn) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            else if (!keepOn && hasKeepOn) window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

            if (currentScreen == Screen.HUB) {
                refreshHubUi()
                if (currentTab == HubTab.INSTALL && installer.isBusy) {
                    buildInstallContent()
                }
            } else if (state == 1 && !previewCapturedForBoot && hasFrame &&
                sessionStartedMs > 0L && System.currentTimeMillis() - sessionStartedMs > 45_000L
            ) {
                previewCapturedForBoot = true
                capturePreviewNow(null)
            }
            ui.postDelayed(this, if (state == 1) 1500 else 1000)
        }
    }

    private fun capturePreviewNow(onDone: (() -> Unit)?) {
        if (!hasFrame || !previewCaptureInFlight.compareAndSet(false, true)) {
            onDone?.invoke()
            return
        }
        frameHandler.post {
            try {
                val w = guestW
                val h = guestH
                if (w > 0 && h > 0) {
                    val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                    val gen = runCatching { TrilithCore.fillFrame(bmp, 0L, frameDims) }.getOrDefault(0L)
                    if (gen > 0L) macConfig.savePreview(bmp)
                    bmp.recycle()
                }
            } finally {
                previewCaptureInFlight.set(false)
                if (onDone != null) ui.post(onDone)
            }
        }
    }

    /** Zero-copy sRGB ANativeWindow present for both local SurfaceView and external MacPresentation. */
    private var lastFramePresentedMs = 0L
    private val framePoll = object : Runnable {
        override fun run() {
            val startedAt = android.os.SystemClock.uptimeMillis()
            val running = TrilithCore.state() == 1
            var presentedThisTick = false
            var canPresent = false
            if (visible && running && currentScreen == Screen.SESSION && frameInFlight.compareAndSet(false, true)) {
                val pres = presentation
                val surf: Surface?
                val epoch: Long
                val previous: Long
                synchronized(surfaceLock) {
                    surf = if (pres != null) pres.activeSurface else activeSurface
                    epoch = surfaceEpoch
                    previous = frameGeneration
                }
                if (surf != null && surf.isValid) {
                    canPresent = true
                    val gen = runCatching { TrilithCore.presentSurface(surf, previous, frameDims) }.getOrDefault(0L)
                    val presented = synchronized(surfaceLock) {
                        if (gen > 0L && epoch == surfaceEpoch) {
                            frameGeneration = gen
                            true
                        } else false
                    }
                    if (presented) {
                        lastFramePresentedMs = startedAt
                        val w = frameDims[0]
                        val h = frameDims[1]
                        val needUi = !hasFrame || (w > 0 && h > 0 && (w != guestW || h != guestH))
                        if (needUi) {
                            ui.post {
                                try {
                                    if (visible && synchronized(surfaceLock) { epoch == surfaceEpoch }) {
                                        hasFrame = true
                                        if (presentation == null) placeholder.visibility = View.GONE
                                        if (w > 0 && h > 0 && (w != guestW || h != guestH)) {
                                            guestW = w
                                            guestH = h
                                            presentation?.updateGuestSize(w, h)
                                            updateSessionLayout()
                                        }
                                    }
                                } finally {
                                    frameInFlight.set(false)
                                }
                            }
                        } else {
                            presentedThisTick = true
                            frameInFlight.set(false)
                        }
                    } else {
                        frameInFlight.set(false)
                    }
                } else {
                    frameInFlight.set(false)
                }
            }
            if (presentedThisTick && !frameInFlight.get()) {
                frameHandler.postDelayed(this, 1L)
                return
            }
            if (canPresent && !presentedThisTick && !frameInFlight.get() && frameGeneration != 0L) {
                val waitStart = android.os.SystemClock.uptimeMillis()
                val woke = runCatching { TrilithCore.waitFrame(frameGeneration, 33) }.getOrDefault(false)
                val waitElapsed = android.os.SystemClock.uptimeMillis() - waitStart
                if (woke || waitElapsed >= 5L) {
                    if (visible && TrilithCore.state() == 1 && currentScreen == Screen.SESSION) {
                        frameHandler.post(this)
                        return
                    }
                }
            }
            val delay = when {
                !visible || !running || currentScreen != Screen.SESSION -> 250L
                frameGeneration == 0L -> 50L
                startedAt - lastFramePresentedMs < 400L -> 16L
                else -> 33L
            }
            val next = maxOf(startedAt + delay, android.os.SystemClock.uptimeMillis() + 1L)
            frameHandler.postAtTime(this, next)
        }
    }

    override fun dispatchKeyEvent(e: KeyEvent): Boolean {
        if (currentScreen != Screen.SESSION || TrilithCore.state() != 1) return super.dispatchKeyEvent(e)
        val down = e.action == KeyEvent.ACTION_DOWN
        if (e.keyCode == KeyEvent.KEYCODE_VOLUME_UP || e.keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            if (e.repeatCount == 0) {
                TrilithCore.mouseButton(if (e.keyCode == KeyEvent.KEYCODE_VOLUME_UP) 0 else 1, down)
                if (!down) Keys.StickyKeys.releaseAll()
            }
            return true
        }
        if (!typing.hasFocus() || e.device?.isVirtual == false) {
            val code = Keys.fromEvent(e)
            if (code != 0 && (down || e.action == KeyEvent.ACTION_UP)) {
                if (e.repeatCount == 0) {
                    if (down) Keys.keyDown(code) else Keys.keyUp(code)
                    if (!down) Keys.StickyKeys.releaseAll()
                }
                return true
            }
        }
        return super.dispatchKeyEvent(e)
    }

    private val telemetryPoll = object : Runnable {
        override fun run() {
            if (visible && currentScreen == Screen.SESSION) {
                updateSessionTelemetry()
                ui.postDelayed(this, if (hasFrame) 5_000L else 1_000L)
            }
        }
    }

    private fun updateSessionTelemetry() {
        if (!::hudTelemetry.isInitialized) return
        if (::hudTitle.isInitialized) {
            hudTitle.text = if (!hasFrame && sessionStartedMs > 0L) {
                val secs = ((System.currentTimeMillis() - sessionStartedMs) / 1000L).coerceAtLeast(0L)
                val elapsed = String.format(java.util.Locale.US, "%d:%02d", secs / 60L, secs % 60L)
                getString(R.string.session_booting, elapsed)
            } else {
                macConfig.displayName
            }
        }
        val batIntent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tenthsC = batIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
        val tempC = tenthsC / 10
        if (TrilithCore.state() == 1) {
            pollGuestClipboard()
            checkThermalGuard(tempC)
        }
        if (!MacConfig.telemetryHudEnabled(this)) {
            hudTelemetry.visibility = View.GONE
            return
        }
        hudTelemetry.visibility = View.VISIBLE
        val memInfo = ActivityManager.MemoryInfo()
        val am = getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        am?.getMemoryInfo(memInfo)
        val availMb = memInfo.availMem / (1024L * 1024L)
        val freeText = if (availMb >= 1024L) {
            String.format(java.util.Locale.US, "%.1f GB", availMb / 1024.0)
        } else {
            "${availMb} MB"
        }
        hudTelemetry.text = getString(R.string.session_telemetry, freeText, tempC)
        hudTelemetry.setTextColor(
            when {
                tempC >= 46 || availMb < 800L -> Desk.BAD
                tempC >= 42 || availMb < 1200L -> Desk.WARN
                else -> Desk.DIM
            }
        )
    }

    private fun openSharedFolderManager() {
        SessionOverlay.showSharedFolderDialog(
            this,
            onImport = { launchImportDocument() },
            onExport = { file -> launchExportDocument(file) },
            onChanged = { if (::settingsContainer.isInitialized) buildSettingsContent() },
            onBindRefresh = { cb -> sharedDialogRefresh = cb }
        )
    }

    @Suppress("DEPRECATION")
    private fun launchImportDocument() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        runCatching { startActivityForResult(intent, REQ_IMPORT_SHARED) }
            .onFailure { Toast.makeText(this, "File picker unavailable", Toast.LENGTH_SHORT).show() }
    }

    @Suppress("DEPRECATION")
    private fun launchExportDocument(file: File) {
        pendingExportFile = file
        val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_TITLE, file.name)
        }
        runCatching { startActivityForResult(intent, REQ_EXPORT_SHARED) }
            .onFailure { Toast.makeText(this, "File picker unavailable", Toast.LENGTH_SHORT).show() }
    }

    @Deprecated("Uses Activity.onActivityResult")
    @Suppress("DEPRECATION")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        val uri: Uri = data?.data ?: return
        when (requestCode) {
            REQ_IMPORT_SHARED -> Thread {
                val res = SharedFolder.importUri(applicationContext, uri)
                ui.post {
                    res.onSuccess { f ->
                        Toast.makeText(this, getString(R.string.shared_imported, f.name), Toast.LENGTH_SHORT).show()
                        sharedDialogRefresh?.invoke()
                        if (::settingsContainer.isInitialized) buildSettingsContent()
                    }.onFailure { err ->
                        Toast.makeText(this, "Import failed: ${err.message}", Toast.LENGTH_LONG).show()
                    }
                }
            }.start()
            REQ_EXPORT_SHARED -> {
                val src = pendingExportFile ?: return
                pendingExportFile = null
                Thread {
                    val res = SharedFolder.exportFile(applicationContext, src, uri)
                    ui.post {
                        res.onSuccess {
                            Toast.makeText(this, getString(R.string.shared_exported, src.name), Toast.LENGTH_SHORT).show()
                        }.onFailure { err ->
                            Toast.makeText(this, "Export failed: ${err.message}", Toast.LENGTH_LONG).show()
                        }
                    }
                }.start()
            }
        }
    }

    private fun pushHostClipboardToGuest() {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
        val clip = cm.primaryClip ?: return
        if (clip.itemCount == 0) return
        val text = clip.getItemAt(0).coerceToText(this)?.toString() ?: return
        if (text.isNotEmpty() && text != lastSyncedClipboard) {
            lastSyncedClipboard = text
            TrilithCore.shareSetClipboard(text)
        }
    }

    private fun pollGuestClipboard() {
        val text = runCatching { TrilithCore.shareTakeClipboard() }.getOrNull() ?: return
        if (text.isNotEmpty() && text != lastSyncedClipboard) {
            lastSyncedClipboard = text
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
            cm.setPrimaryClip(ClipData.newPlainText("macOS Clipboard", text))
            Toast.makeText(this, getString(R.string.clipboard_from_mac), Toast.LENGTH_SHORT).show()
        }
    }

    private fun checkThermalGuard(tempC: Int) {
        if (!MacConfig.thermalGuardEnabled(this)) {
            highTempStreak = 0
            return
        }
        if (tempC >= THERMAL_PAUSE_CELSIUS) {
            highTempStreak++
            if (highTempStreak >= 2) {
                highTempStreak = 0
                val appCtx = applicationContext
                MacService.pauseNow(appCtx) { err ->
                    if (err == null && TrilithCore.state() == 4) {
                        Keys.releaseAllHeld()
                        if (::trackpad.isInitialized) trackpad.releaseInputs()
                        Toast.makeText(appCtx, getString(R.string.thermal_guard_paused, tempC), Toast.LENGTH_LONG).show()
                        if (visible) {
                            refreshHubUi()
                            updateSessionLayout()
                        }
                    }
                }
            }
        } else {
            highTempStreak = 0
        }
    }

    private fun copyDiagnosticsToClipboard() {
        val (vkOk, vkDesc) = gpuProbe
        val ramCheck = macConfig.assessRam()
        val stats = runCatching { TrilithCore.stats() }.getOrElse { longArrayOf() }
        val net = runCatching { TrilithCore.netStats() }.getOrElse { longArrayOf() }
        val sharedCount = SharedFolder.list(SharedFolder.dir(this)).size
        val report = buildString {
            appendLine("Trilith: ${AppUpdates.version(this@MainActivity)}")
            appendLine("Device: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE}), Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
            appendLine("Memory: ${ramCheck.summary}")
            appendLine("GPU: ${if (vkOk) vkDesc else "CPU fallback ($vkDesc)"}")
            appendLine("Shader compiler: ${if (hasShaderCompiler) "on-device" else "cache only"} (${macConfig.shaderCount()} .spv)")
            appendLine("Selected Mac: ${macConfig.summaryLine()}, ${macConfig.refreshHz()} Hz")
            appendLine("Shared folder: ${SharedFolder.WEBDAV_URL} ($sharedCount items)")
            if (stats.size >= 3) appendLine("VM stats: state=${TrilithCore.state()} blocks=${stats[0]} cpus=${stats[1]} el0=${stats[2]}")
            if (net.size >= 3) appendLine("Net stats: tx=${net[0]} rx=${net[1]} dns=${net[2]}")
            diagnostic?.let {
                appendLine()
                appendLine("Self-test:")
                appendLine(it.trim())
            }
        }
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        cm?.setPrimaryClip(ClipData.newPlainText("Trilith Diagnostics", report))
        Toast.makeText(this, getString(R.string.diagnostics_copied), Toast.LENGTH_SHORT).show()
    }

    override fun onResume() {
        super.onResume()
        AppUpdates.checkIfDue(this)
        if (TrilithCore.state() == 1) pushHostClipboardToGuest()
        if (currentScreen == Screen.SESSION) {
            updateSessionTelemetry()
            ui.removeCallbacks(telemetryPoll)
            ui.postDelayed(telemetryPoll, if (hasFrame) 5_000L else 1_000L)
        }
    }

    override fun onPause() {
        ui.removeCallbacks(telemetryPoll)
        super.onPause()
    }

    override fun onDestroy() {
        TrilithPrivilegeManager.release()
        AppUpdates.onChange = null
        cleanupModifierBar?.invoke()
        if (::trackpad.isInitialized) trackpad.release()
        ui.removeCallbacks(refresh)
        ui.removeCallbacks(telemetryPoll)
        frameHandler.removeCallbacks(framePoll)
        TrilithCore.wakeFrame()
        frameThread.quitSafely()
        super.onDestroy()
    }

    private fun roundedOutline(radiusPx: Float) = object : ViewOutlineProvider() {
        override fun getOutline(view: View, outline: Outline) {
            outline.setRoundRect(0, 0, view.width, view.height, radiusPx)
        }
    }

    companion object {
        const val SENTINEL = " "
        private const val REQ_IMPORT_SHARED = 4101
        private const val REQ_EXPORT_SHARED = 4102
        private const val THERMAL_PAUSE_CELSIUS = 48
    }
}

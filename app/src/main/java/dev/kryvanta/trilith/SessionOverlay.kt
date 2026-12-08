// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.AlertDialog
import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.provider.Settings
import android.text.TextUtils
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File

/** Trilith session accessories: ModifierRow bar above keyboard, Details sheet, Shared Folder dialog, and Stopped card. */
object SessionOverlay {
    private const val LIGHTEN_CMD = SharedFolder.LIGHTEN_CMD
    private const val SHRINK_CMD = SharedFolder.SHRINK_CMD

    fun buildModifierRow(ctx: Context, onHideKeyboard: () -> Unit): Pair<LinearLayout, () -> Unit> {
        val bar = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(Desk.PAGE)
            setPadding(Desk.dp(ctx, 6f), Desk.dp(ctx, 5f), Desk.dp(ctx, 6f), Desk.dp(ctx, 5f))
        }
        val modifierViews = LinkedHashMap<Int, TextView>()

        fun updateModifierUi() {
            for ((code, view) in modifierViews) {
                val active = Keys.StickyKeys.isDown(code)
                view.background = Desk.roundedRipple(ctx, Desk.R_CONTROL, if (active) Desk.ACCENT else Desk.RAISED)
                view.setTextColor(if (active) Color.WHITE else Desk.TEXT)
            }
        }

        val syncListener: () -> Unit = {
            bar.post { updateModifierUi() }
        }
        Keys.StickyKeys.addListener(syncListener)

        fun addHeldKey(label: String, code: Int) {
            val btn = TextView(ctx).apply {
                text = label
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(Desk.TEXT)
                background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED)
                setOnTouchListener { v, ev ->
                    when (ev.actionMasked) {
                        MotionEvent.ACTION_DOWN -> {
                            v.background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.ACCENT)
                            (v as TextView).setTextColor(Color.WHITE)
                            TrilithCore.key(code, true)
                            true
                        }
                        MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                            v.background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED)
                            (v as TextView).setTextColor(Desk.TEXT)
                            TrilithCore.key(code, false)
                            Keys.StickyKeys.releaseAll()
                            true
                        }
                        else -> true
                    }
                }
            }
            bar.addView(btn, LinearLayout.LayoutParams(0, Desk.dp(ctx, 36f), 1f).apply {
                marginEnd = Desk.dp(ctx, 4f)
            })
        }

        fun addStickyKey(label: String, code: Int) {
            val btn = TextView(ctx).apply {
                text = label
                textSize = 14f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(Desk.TEXT)
                background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED)
                setOnClickListener {
                    Keys.StickyKeys.toggle(code)
                    updateModifierUi()
                }
            }
            modifierViews[code] = btn
            bar.addView(btn, LinearLayout.LayoutParams(0, Desk.dp(ctx, 36f), 1f).apply {
                marginEnd = Desk.dp(ctx, 4f)
            })
        }

        addHeldKey("esc", Keys.ESC)
        addHeldKey("tab", Keys.TAB)
        addStickyKey("⌃", Keys.CTRL)
        addStickyKey("⌥", Keys.OPT)
        addStickyKey("⌘", Keys.CMD)
        addHeldKey("←", Keys.LEFT)
        addHeldKey("↑", Keys.UP)
        addHeldKey("↓", Keys.DOWN)
        addHeldKey("→", Keys.RIGHT)

        val hideBtn = ImageView(ctx).apply {
            scaleType = ImageView.ScaleType.CENTER
            setImageDrawable(DeskIcons.icon(ctx, DeskIcons.Kind.HIDE_KEYBOARD, 18f, Desk.TEXT))
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED)
            contentDescription = "Hide keyboard"
            setOnClickListener { onHideKeyboard() }
        }
        bar.addView(hideBtn, LinearLayout.LayoutParams(0, Desk.dp(ctx, 36f), 1f))
        updateModifierUi()
        return bar to { Keys.StickyKeys.removeListener(syncListener) }
    }

    fun buildStoppedCard(
        ctx: Context,
        reason: String?,
        onRestart: () -> Unit,
        onBackToMacs: () -> Unit
    ): LinearLayout {
        val card = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            background = Desk.cardBg(ctx, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
            setPadding(Desk.dp(ctx, 24f), Desk.dp(ctx, 24f), Desk.dp(ctx, 24f), Desk.dp(ctx, 22f))
        }
        card.addView(ImageView(ctx).apply {
            setImageDrawable(DeskIcons.icon(ctx, DeskIcons.Kind.POWER, 28f, Desk.TEXT))
        }, LinearLayout.LayoutParams(Desk.dp(ctx, 34f), Desk.dp(ctx, 34f)).apply {
            bottomMargin = Desk.dp(ctx, 12f)
        })
        card.addView(TextView(ctx).apply {
            text = "Mac stopped"
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        card.addView(TextView(ctx).apply {
            text = if (reason.isNullOrBlank()) {
                "You can start this Mac again or return to Machines."
            } else {
                "Ended: $reason"
            }
            textSize = 14f
            gravity = Gravity.CENTER
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = Desk.dp(ctx, 6f)
            bottomMargin = Desk.dp(ctx, 18f)
        })
        card.addView(TextView(ctx).apply {
            text = "Launch macOS"
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ON_ACCENT)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.ACCENT)
            setOnClickListener { onRestart() }
        }, LinearLayout.LayoutParams(-1, Desk.dp(ctx, 48f)).apply {
            bottomMargin = Desk.dp(ctx, 10f)
        })
        card.addView(TextView(ctx).apply {
            text = "Close"
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.TEXT)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED, Desk.HAIRLINE)
            setOnClickListener { onBackToMacs() }
        }, LinearLayout.LayoutParams(-1, Desk.dp(ctx, 44f)))
        return card
    }

    fun showDetailsDialog(
        ctx: Context,
        config: MacConfig,
        uptimeSec: Long,
        externalDisplayName: String?,
        guestDisplaySize: Pair<Int, Int>?,
        onSuspend: (() -> Unit)? = null,
        onOpenSharedFolder: () -> Unit,
        onResetControlsHint: () -> Unit
    ) {
        val state = TrilithCore.state()
        val stats = TrilithCore.stats()
        val net = TrilithCore.netStats()
        val (w, h) = guestDisplaySize ?: config.displaySize()
        val hz = config.refreshHz()
        val phase = when (state) {
            1 -> if (stats.size > 2 && stats[2] != 0L) "macOS is running" else "Booting"
            3 -> "Starting or stopping…"
            4 -> "Paused"
            else -> "Stopped"
        }

        val root = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Desk.PAGE)
            setPadding(Desk.dp(ctx, 18f), Desk.dp(ctx, 18f), Desk.dp(ctx, 18f), Desk.dp(ctx, 18f))
        }
        root.addView(TextView(ctx).apply {
            text = "Details"
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = Desk.dp(ctx, 12f) })

        fun addInfoCard(title: String, rows: List<Pair<String, String>>) {
            root.addView(TextView(ctx).apply {
                text = title
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply {
                topMargin = Desk.dp(ctx, 8f)
                bottomMargin = Desk.dp(ctx, 6f)
            })
            val card = LinearLayout(ctx).apply {
                orientation = LinearLayout.VERTICAL
                background = Desk.cardBg(ctx, Desk.R_SECTION)
            }
            rows.forEachIndexed { idx, (k, v) ->
                val row = LinearLayout(ctx).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(Desk.dp(ctx, 15f), Desk.dp(ctx, 11f), Desk.dp(ctx, 15f), Desk.dp(ctx, 11f))
                }
                row.addView(TextView(ctx).apply {
                    text = k
                    textSize = 14f
                    setTextColor(Desk.TEXT)
                }, LinearLayout.LayoutParams(0, -2, 1f))
                row.addView(TextView(ctx).apply {
                    text = v
                    textSize = 14f
                    setTextColor(Desk.DIM)
                })
                card.addView(row)
                if (idx < rows.lastIndex) {
                    card.addView(View(ctx).apply { setBackgroundColor(Desk.HAIRLINE) }, LinearLayout.LayoutParams(-1, 1))
                }
            }
            root.addView(card)
        }

        val sharedCount = SharedFolder.list(SharedFolder.dir(ctx)).size
        val rows = mutableListOf(
            "Status" to phase,
            "CPUs" to "${if (stats.size > 1) stats[1] else config.cpus()} active",
            "Translated blocks" to "${if (stats.isNotEmpty()) stats[0] else 0}",
            "Ethernet (en0)" to "${net[0]} TX · ${net[1]} RX · ${net[2]} DNS",
            "Shared folder" to "${SharedFolder.WEBDAV_URL} ($sharedCount items)",
            "Display" to "${w}×${h} · ${hz} Hz",
            "Up" to "${uptimeSec} s"
        )
        if (externalDisplayName != null) {
            rows.add("External display" to externalDisplayName)
        }
        if (config.snapshotFile.exists()) {
            rows.add("Saved snapshot" to MacConfig.formatBytesShort(config.snapshotFile.length()))
        }
        addInfoCard("Session", rows)
        root.addView(TextView(ctx).apply {
            text = "macOS uses virtual Ethernet over the Android connection. Pair Bluetooth keyboards and mice in Android to use them in the Mac session."
            textSize = 11f
            setTextColor(Desk.FAINT)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = Desk.dp(ctx, 6f) })

        lateinit var dialog: AlertDialog

        fun addActionCard(label: String, subtitle: String, tint: Int, action: () -> Unit) {
            val card = LinearLayout(ctx).apply {
                orientation = LinearLayout.VERTICAL
                background = Desk.roundedRipple(ctx, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
                setPadding(Desk.dp(ctx, 15f), Desk.dp(ctx, 13f), Desk.dp(ctx, 15f), Desk.dp(ctx, 13f))
                setOnClickListener { action() }
            }
            card.addView(TextView(ctx).apply {
                text = label
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(tint)
            })
            card.addView(TextView(ctx).apply {
                text = subtitle
                textSize = 12f
                setTextColor(Desk.DIM)
            }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = Desk.dp(ctx, 3f) })
            root.addView(card, LinearLayout.LayoutParams(-1, -2).apply { topMargin = Desk.dp(ctx, 10f) })
        }

        addActionCard(
            "Bluetooth settings",
            "Pair a keyboard or mouse with Android.",
            Desk.ACCENT_LIGHT
        ) {
            try {
                ctx.startActivity(Intent(Settings.ACTION_BLUETOOTH_SETTINGS))
                dialog.dismiss()
            } catch (_: ActivityNotFoundException) {
                Toast.makeText(ctx, "Bluetooth settings are unavailable", Toast.LENGTH_SHORT).show()
            }
        }

        addActionCard(
            "Shared folder (10.0.2.4)",
            "Import Android files for macOS Finder or save files macOS put in the shared WebDAV drive.",
            Desk.ACCENT_LIGHT
        ) {
            dialog.dismiss()
            onOpenSharedFolder()
        }

        addActionCard(
            "Mount shared folder in macOS",
            "Focus Terminal on macOS first; mounts http://10.0.2.4/ as a network drive in Finder.",
            Desk.ACCENT_LIGHT
        ) {
            dialog.dismiss()
            root.postDelayed({ Keys.typeSlowly(SharedFolder.MOUNT_CMD) }, 350L)
        }

        addActionCard(
            "Paste clipboard into Mac",
            "Pushes Android clipboard to the guest bridge and types it into macOS (US layout).",
            Desk.ACCENT_LIGHT
        ) {
            val cm = ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            val clip = cm.primaryClip
            val text = if (clip != null && clip.itemCount > 0) clip.getItemAt(0).coerceToText(ctx)?.toString() else null
            dialog.dismiss()
            if (text.isNullOrEmpty()) {
                Toast.makeText(ctx, "Clipboard is empty", Toast.LENGTH_SHORT).show()
            } else {
                TrilithCore.shareSetClipboard(text)
                Keys.typeSlowly(text)
            }
        }

        addActionCard(
            "Enable live clipboard sync",
            "Focus Terminal on macOS first; installs a background LaunchAgent for automatic two-way Android <-> macOS clipboard sync.",
            Desk.ACCENT_LIGHT
        ) {
            dialog.dismiss()
            root.postDelayed({ Keys.typeSlowly(SharedFolder.CLIPBOARD_AGENT_CMD) }, 350L)
        }

        addActionCard(
            "Install apps from shared folder",
            "Focus Terminal on macOS first; mounts http://10.0.2.4/ and installs .dmg, .pkg, .zip, or .app bundles with Gatekeeper and signature fixups.",
            Desk.ACCENT_LIGHT
        ) {
            dialog.dismiss()
            root.postDelayed({ Keys.typeSlowly(SharedFolder.INSTALL_APP_CMD) }, 350L)
        }

        addActionCard(
            "Type Lighter macOS command",
            "Focus Terminal on macOS first; swaps the video wallpaper for a still one, trims idle background daemons, and reduces Spotlight/logging overhead to cut lag and heat.",
            Desk.ACCENT_LIGHT
        ) {
            dialog.dismiss()
            root.postDelayed({ Keys.typeSlowly(LIGHTEN_CMD) }, 350L)
        }

        addActionCard(
            "Reclaim macOS disk space",
            "Focus Terminal on macOS first; removes install leftovers, heavy AI/Siri assets, old logs, and local snapshots to free storage (use /.trilith/shrink-compact for full sparse compaction).",
            Desk.ACCENT_LIGHT
        ) {
            dialog.dismiss()
            root.postDelayed({ Keys.typeSlowly(SHRINK_CMD) }, 350L)
        }

        if ((state == 1 || state == 4) && onSuspend != null) {
            addActionCard(
                ctx.getString(R.string.action_suspend_save),
                "Pause macOS, save CPU and RAM state to disk for instant resume later, and return to Hub.",
                Desk.GOOD
            ) {
                dialog.dismiss()
                onSuspend()
            }
        }

        root.addView(TextView(ctx).apply {
            text = "Gestures: tap to click · 2-finger tap to right-click · hold to drag · 4-finger tap shows hidden controls · volume keys click."
            textSize = 12f
            setTextColor(Desk.FAINT)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = Desk.dp(ctx, 12f) })

        val scroll = ScrollView(ctx).apply {
            setBackgroundColor(Desk.PAGE)
            addView(root)
        }
        dialog = AlertDialog.Builder(ctx)
            .setView(scroll)
            .setPositiveButton("Done") { d, _ -> d.dismiss(); onResetControlsHint() }
            .create()
        dialog.window?.setBackgroundDrawable(Desk.cardBg(ctx, Desk.R_CARD, Desk.PAGE, Desk.HAIRLINE))
        dialog.show()
    }

    fun showSharedFolderDialog(
        ctx: Context,
        onImport: () -> Unit,
        onExport: (File) -> Unit,
        onChanged: () -> Unit = {},
        onBindRefresh: ((() -> Unit)?) -> Unit = {}
    ) {
        val sharedRoot = SharedFolder.dir(ctx)
        val root = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Desk.PAGE)
            setPadding(Desk.dp(ctx, 18f), Desk.dp(ctx, 18f), Desk.dp(ctx, 18f), Desk.dp(ctx, 18f))
        }
        root.addView(TextView(ctx).apply {
            text = ctx.getString(R.string.shared_folder_title)
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        val urlBadge = TextView(ctx).apply {
            text = SharedFolder.WEBDAV_URL
            textSize = 13f
            typeface = Typeface.MONOSPACE
            setTextColor(Desk.ACCENT_LIGHT)
            background = Desk.roundedRipple(ctx, Desk.R_SMALL, Desk.CARD, Desk.HAIRLINE)
            setPadding(Desk.dp(ctx, 10f), Desk.dp(ctx, 6f), Desk.dp(ctx, 10f), Desk.dp(ctx, 6f))
            setOnClickListener {
                val cm = ctx.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                cm?.setPrimaryClip(ClipData.newPlainText("Trilith WebDAV", SharedFolder.WEBDAV_URL))
                Toast.makeText(ctx, ctx.getString(R.string.shared_url_copied), Toast.LENGTH_SHORT).show()
            }
        }
        root.addView(urlBadge, LinearLayout.LayoutParams(-2, -2).apply { topMargin = Desk.dp(ctx, 8f) })
        root.addView(TextView(ctx).apply {
            text = ctx.getString(R.string.shared_finder_hint)
            textSize = 12f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = Desk.dp(ctx, 6f) })

        val listContainer = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL }
        fun rebuildList() {
            listContainer.removeAllViews()
            val entries = SharedFolder.list(sharedRoot)
            if (entries.isEmpty()) {
                listContainer.addView(TextView(ctx).apply {
                    text = ctx.getString(R.string.shared_folder_empty)
                    textSize = 13f
                    setTextColor(Desk.DIM)
                    background = Desk.cardBg(ctx, Desk.R_SECTION)
                    setPadding(Desk.dp(ctx, 14f), Desk.dp(ctx, 14f), Desk.dp(ctx, 14f), Desk.dp(ctx, 14f))
                })
                return
            }
            val card = LinearLayout(ctx).apply {
                orientation = LinearLayout.VERTICAL
                background = Desk.cardBg(ctx, Desk.R_SECTION)
            }
            entries.forEachIndexed { idx, entry ->
                val row = LinearLayout(ctx).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(Desk.dp(ctx, 12f), Desk.dp(ctx, 10f), Desk.dp(ctx, 12f), Desk.dp(ctx, 10f))
                }
                val info = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL }
                info.addView(TextView(ctx).apply {
                    text = entry.name
                    textSize = 14f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Desk.TEXT)
                    maxLines = 1
                    ellipsize = TextUtils.TruncateAt.MIDDLE
                })
                info.addView(TextView(ctx).apply {
                    text = if (entry.isDir) ctx.getString(R.string.shared_folder_dir) else SharedFolder.formatSize(entry.size)
                    textSize = 12f
                    setTextColor(Desk.DIM)
                })
                row.addView(info, LinearLayout.LayoutParams(0, -2, 1f).apply { marginEnd = Desk.dp(ctx, 8f) })

                if (!entry.isDir) {
                    row.addView(TextView(ctx).apply {
                        text = ctx.getString(R.string.shared_save)
                        textSize = 12f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(Desk.ACCENT_LIGHT)
                        background = Desk.roundedRipple(ctx, Desk.R_SMALL, Desk.RAISED)
                        setPadding(Desk.dp(ctx, 10f), Desk.dp(ctx, 6f), Desk.dp(ctx, 10f), Desk.dp(ctx, 6f))
                        setOnClickListener { onExport(entry.file) }
                    }, LinearLayout.LayoutParams(-2, -2).apply { marginEnd = Desk.dp(ctx, 6f) })
                }
                row.addView(TextView(ctx).apply {
                    text = ctx.getString(R.string.shared_delete)
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Desk.BAD)
                    background = Desk.roundedRipple(ctx, Desk.R_SMALL, Desk.BAD_BG)
                    setPadding(Desk.dp(ctx, 10f), Desk.dp(ctx, 6f), Desk.dp(ctx, 10f), Desk.dp(ctx, 6f))
                    setOnClickListener {
                        if (SharedFolder.deleteEntry(sharedRoot, entry.file)) {
                            rebuildList()
                            onChanged()
                        }
                    }
                })
                card.addView(row)
                if (idx < entries.lastIndex) {
                    card.addView(View(ctx).apply { setBackgroundColor(Desk.HAIRLINE) }, LinearLayout.LayoutParams(-1, 1))
                }
            }
            listContainer.addView(card)
        }

        val btnRow = LinearLayout(ctx).apply { orientation = LinearLayout.HORIZONTAL }
        btnRow.addView(TextView(ctx).apply {
            text = ctx.getString(R.string.shared_import_file)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.ON_ACCENT)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.ACCENT)
            setPadding(Desk.dp(ctx, 12f), Desk.dp(ctx, 10f), Desk.dp(ctx, 12f), Desk.dp(ctx, 10f))
            setOnClickListener { onImport() }
        }, LinearLayout.LayoutParams(0, -2, 1f).apply { marginEnd = Desk.dp(ctx, 8f) })
        btnRow.addView(TextView(ctx).apply {
            text = ctx.getString(R.string.shared_refresh)
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.TEXT)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED, Desk.HAIRLINE)
            setPadding(Desk.dp(ctx, 14f), Desk.dp(ctx, 10f), Desk.dp(ctx, 14f), Desk.dp(ctx, 10f))
            setOnClickListener {
                rebuildList()
                onChanged()
            }
        })
        root.addView(btnRow, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = Desk.dp(ctx, 12f)
            bottomMargin = Desk.dp(ctx, 12f)
        })
        rebuildList()
        root.addView(listContainer)

        val scroll = ScrollView(ctx).apply {
            setBackgroundColor(Desk.PAGE)
            addView(root)
        }
        val dialog = AlertDialog.Builder(ctx)
            .setView(scroll)
            .setPositiveButton("Done") { d, _ -> d.dismiss() }
            .create()
        onBindRefresh { rebuildList() }
        dialog.setOnDismissListener { onBindRefresh(null) }
        dialog.window?.setBackgroundDrawable(Desk.cardBg(ctx, Desk.R_CARD, Desk.PAGE, Desk.HAIRLINE))
        dialog.show()
    }

    fun showShutdownConfirm(
        ctx: Context,
        onSuspend: (() -> Unit)? = null,
        onConfirm: () -> Unit
    ) {
        val card = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(ctx, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
            setPadding(Desk.dp(ctx, 20f), Desk.dp(ctx, 20f), Desk.dp(ctx, 20f), Desk.dp(ctx, 16f))
        }
        card.addView(TextView(ctx).apply {
            text = "Shut down Mac?"
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        card.addView(TextView(ctx).apply {
            text = "Save an instant-resume snapshot to keep open apps, or shut down at once."
            textSize = 14f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = Desk.dp(ctx, 8f)
            bottomMargin = Desk.dp(ctx, 18f)
        })
        lateinit var dialog: AlertDialog
        if (onSuspend != null) {
            card.addView(TextView(ctx).apply {
                text = ctx.getString(R.string.action_suspend_save)
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(Desk.ON_ACCENT)
                background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.ACCENT)
                setOnClickListener {
                    dialog.dismiss()
                    onSuspend()
                }
            }, LinearLayout.LayoutParams(-1, Desk.dp(ctx, 44f)).apply { bottomMargin = Desk.dp(ctx, 8f) })
        }
        val row = LinearLayout(ctx).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(TextView(ctx).apply {
            text = "Cancel"
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.TEXT)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED, Desk.HAIRLINE)
            setOnClickListener { dialog.dismiss() }
        }, LinearLayout.LayoutParams(0, Desk.dp(ctx, 44f), 1f).apply { marginEnd = Desk.dp(ctx, 8f) })
        row.addView(TextView(ctx).apply {
            text = "Shut Down"
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.BAD)
            setOnClickListener {
                dialog.dismiss()
                onConfirm()
            }
        }, LinearLayout.LayoutParams(0, Desk.dp(ctx, 44f), 1f))
        card.addView(row)
        dialog = AlertDialog.Builder(ctx).setView(card).create()
        dialog.window?.setBackgroundDrawableResource(android.R.color.transparent)
        dialog.show()
    }

    fun showDiscardSnapshotConfirm(ctx: Context, onDiscard: () -> Unit) {
        val card = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(ctx, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
            setPadding(Desk.dp(ctx, 20f), Desk.dp(ctx, 20f), Desk.dp(ctx, 20f), Desk.dp(ctx, 16f))
        }
        card.addView(TextView(ctx).apply {
            text = ctx.getString(R.string.snapshot_discard_title)
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Desk.TEXT)
        })
        card.addView(TextView(ctx).apply {
            text = ctx.getString(R.string.snapshot_discard_body)
            textSize = 14f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = Desk.dp(ctx, 8f)
            bottomMargin = Desk.dp(ctx, 18f)
        })
        lateinit var dialog: AlertDialog
        val row = LinearLayout(ctx).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(TextView(ctx).apply {
            text = "Cancel"
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.TEXT)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED, Desk.HAIRLINE)
            setOnClickListener { dialog.dismiss() }
        }, LinearLayout.LayoutParams(0, Desk.dp(ctx, 44f), 1f).apply { marginEnd = Desk.dp(ctx, 8f) })
        row.addView(TextView(ctx).apply {
            text = ctx.getString(R.string.snapshot_discard_action)
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.BAD)
            setOnClickListener {
                dialog.dismiss()
                onDiscard()
            }
        }, LinearLayout.LayoutParams(0, Desk.dp(ctx, 44f), 1f))
        card.addView(row)
        dialog = AlertDialog.Builder(ctx).setView(card).create()
        dialog.window?.setBackgroundDrawableResource(android.R.color.transparent)
        dialog.show()
    }

    fun showRamWarningDialog(
        ctx: Context,
        assessment: MacConfig.RamAssessment,
        onUseRecommended: () -> Unit,
        onLaunchAnyway: () -> Unit
    ) {
        val isCritical = assessment.severity == MacConfig.RamSeverity.CRITICAL
        val card = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            background = Desk.cardBg(ctx, Desk.R_SECTION, Desk.CARD, Desk.HAIRLINE)
            setPadding(Desk.dp(ctx, 20f), Desk.dp(ctx, 20f), Desk.dp(ctx, 20f), Desk.dp(ctx, 16f))
        }
        card.addView(TextView(ctx).apply {
            text = if (isCritical) "Low device memory" else "Tight device memory"
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(if (isCritical) Desk.BAD else Desk.WARN)
        })
        card.addView(TextView(ctx).apply {
            text = "${assessment.summary}.\n\n${assessment.detail}"
            textSize = 14f
            setTextColor(Desk.DIM)
        }, LinearLayout.LayoutParams(-1, -2).apply {
            topMargin = Desk.dp(ctx, 8f)
            bottomMargin = Desk.dp(ctx, 18f)
        })
        lateinit var dialog: AlertDialog
        val canLower = assessment.recommendedMb < assessment.guestMb
        if (canLower) {
            card.addView(TextView(ctx).apply {
                text = "Use ${assessment.recommendedMb / 1024} GB & Launch"
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(Desk.ON_ACCENT)
                background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.ACCENT)
                setOnClickListener {
                    dialog.dismiss()
                    onUseRecommended()
                }
            }, LinearLayout.LayoutParams(-1, Desk.dp(ctx, 44f)).apply { bottomMargin = Desk.dp(ctx, 8f) })
        }
        val row = LinearLayout(ctx).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(TextView(ctx).apply {
            text = "Cancel"
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Desk.DIM)
            background = Desk.roundedRipple(ctx, Desk.R_CONTROL, Desk.RAISED, Desk.HAIRLINE)
            setOnClickListener { dialog.dismiss() }
        }, LinearLayout.LayoutParams(0, Desk.dp(ctx, 44f), 1f).apply { marginEnd = Desk.dp(ctx, 8f) })
        row.addView(TextView(ctx).apply {
            text = "Launch anyway"
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(if (canLower) Desk.TEXT else Desk.ON_ACCENT)
            background = Desk.roundedRipple(
                ctx,
                Desk.R_CONTROL,
                if (canLower) Desk.RAISED else Desk.ACCENT,
                if (canLower) Desk.HAIRLINE else 0
            )
            setOnClickListener {
                dialog.dismiss()
                onLaunchAnyway()
            }
        }, LinearLayout.LayoutParams(0, Desk.dp(ctx, 44f), 1f))
        card.addView(row)
        dialog = AlertDialog.Builder(ctx).setView(card).create()
        dialog.window?.setBackgroundDrawableResource(android.R.color.transparent)
        dialog.show()
    }
}

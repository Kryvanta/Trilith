// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

/** Per-Mac hardware settings backed by the files trilith_jni.c reads inside files/macs/<name>/. */
class MacConfig(private val context: Context, val dir: File) {
    enum class RamSeverity { OK, WARN, CRITICAL }

    enum class PerformanceProfile(val cpus: Int, val width: Int, val height: Int, val hz: Int) {
        ECO(cpus = 2, width = 1280, height = 720, hz = 24),
        BALANCED(cpus = 2, width = 1280, height = 800, hz = 30),
        PERFORMANCE(cpus = 4, width = 1440, height = 900, hz = 60)
    }

    data class RamAssessment(
        val severity: RamSeverity,
        val guestMb: Int,
        val totalMb: Int,
        val availMb: Int,
        val recommendedMb: Int,
        val lowMemory: Boolean,
        val summary: String,
        val detail: String
    )

    data class Resolution(val w: Int, val h: Int, val label: String)
    data class SavedSnapshot(val bytes: Long, val savedAtSec: Long)

    val id: String get() = dir.name
    val displayName: String
        get() = runCatching { File(dir, "name.txt").readText().trim() }.getOrNull()
            ?.takeIf { it.isNotEmpty() }
            ?: if (id == "sequoia") "Mac" else id.replaceFirstChar { it.uppercase() }
    val osTitle: String
        get() = runCatching { File(dir, "os-name").readText().trim() }.getOrNull()
            ?.takeIf { it.isNotEmpty() } ?: "macOS Sequoia"
    val diskFile: File get() = File(dir, "disk.img")
    val previewFile: File get() = File(dir, "preview.jpg")
    val snapshotFile: File get() = File(dir, "suspend.trilithsnap")
    val hasDisk: Boolean get() = diskFile.exists()

    fun snapshotIdent(displayW: Int = 0, displayH: Int = 0): String {
        val (w, h) = if (displayW in 640..3840 && displayH in 480..2160) displayW to displayH else displaySize()
        return "id=$id|ram=${ramMb()}|cpus=${cpus()}|disp=${w}x${h}|snd=${if (soundEnabled()) 1 else 0}|ver=${BuildConfig.VERSION_CODE}"
    }

    fun savedSnapshot(displayW: Int = 0, displayH: Int = 0): SavedSnapshot? {
        if (!snapshotFile.exists()) return null
        val info = runCatching {
            TrilithCore.checkSnapshot(snapshotFile.path, snapshotIdent(displayW, displayH))
        }.getOrNull() ?: return null
        if (info.size < 2 || info[0] <= 0L) return null
        return SavedSnapshot(bytes = info[0], savedAtSec = info[1])
    }

    fun deleteSnapshot() {
        runCatching { snapshotFile.delete() }
        runCatching { File(dir, "suspend.trilithsnap.tmp").delete() }
    }

    fun shaderCount(): Int {
        val spirvDir = File(context.filesDir, "spirv")
        return spirvDir.listFiles { f -> f.name.endsWith(".spv") }?.size ?: 0
    }

    fun ramMb(): Int {
        readInt("ram-mb")?.takeIf { it in 1024..16384 }?.let { return it }
        return defaultRamMb(context)
    }

    fun setRamMb(mb: Int) {
        writeText("ram-mb", mb.toString())
    }

    fun assessRam(guestMb: Int = ramMb()): RamAssessment = Companion.assessRam(context, guestMb)

    fun cpus(): Int = (readInt("cpus") ?: 2).coerceIn(1, 8)

    fun setCpus(count: Int) {
        writeText("cpus", count.coerceIn(1, 8).toString())
    }

    fun displaySize(): Pair<Int, Int> {
        val raw = runCatching { File(dir, "display-size").readText().trim() }.getOrNull()
        if (raw != null) {
            val parts = raw.split(Regex("\\s+"))
            if (parts.size >= 2) {
                val w = parts[0].toIntOrNull()
                val h = parts[1].toIntOrNull()
                if (w != null && h != null && w in 640..3840 && h in 480..2160) {
                    return w to h
                }
            }
        }
        return 1280 to 720
    }

    fun setDisplaySize(w: Int, h: Int) {
        writeText("display-size", "$w $h")
    }

    fun refreshHz(): Int = (readInt("refresh-hz") ?: 24).coerceIn(15, 120)

    fun setRefreshHz(hz: Int) {
        writeText("refresh-hz", hz.coerceIn(15, 120).toString())
    }

    fun currentProfile(): PerformanceProfile? {
        val (w, h) = displaySize()
        return detectProfile(cpus(), w, h, refreshHz())
    }

    fun applyProfile(profile: PerformanceProfile) {
        setCpus(profile.cpus)
        setDisplaySize(profile.width, profile.height)
        setRefreshHz(profile.hz)
        if (profile != PerformanceProfile.PERFORMANCE) {
            setBackgroundPauseEnabled(context, true)
        }
    }

    /** The experimental GPU: the next boot goes through Ambrosia with reims-vgpu (MacService.syncAmbrosia). */
    fun experimentalGpuEnabled(): Boolean = File(dir, EXPERIMENTAL_GPU_FLAG).exists()

    fun setExperimentalGpuEnabled(enabled: Boolean) {
        val flag = File(dir, EXPERIMENTAL_GPU_FLAG)
        runCatching {
            if (enabled) {
                dir.mkdirs()
                flag.writeText("1\n")
            } else flag.delete()
        }.onFailure { e ->
            android.util.Log.w("MacConfig", "Failed to update experimental GPU flag: ${e.message}")
        }
    }

    fun soundEnabled(): Boolean = !File(dir, "no-sound").exists()

    fun setSoundEnabled(enabled: Boolean) {
        val flag = File(dir, "no-sound")
        runCatching {
            if (enabled) flag.delete()
            else {
                dir.mkdirs()
                flag.writeText("1\n")
            }
        }.onFailure { e ->
            android.util.Log.w("MacConfig", "Failed to update sound flag: ${e.message}")
        }
    }

    fun diskUsageText(): String {
        if (!hasDisk) return "Not installed"
        val apparentBytes = diskFile.length()
        if (apparentBytes <= 0L) return "0 GB"
        val gbDiv = 1024.0 * 1024.0 * 1024.0
        val actualBytes = runCatching { android.system.Os.stat(diskFile.path).st_blocks * 512L }.getOrDefault(-1L)
        return if (actualBytes in 1L until apparentBytes) {
            String.format(Locale.US, "%.1f / %.0f GB", actualBytes / gbDiv, apparentBytes / gbDiv)
        } else {
            String.format(Locale.US, "%.1f GB", apparentBytes / gbDiv)
        }
    }

    fun markUsedNow() {
        prefs(context).edit().putLong("last_used_$id", System.currentTimeMillis()).apply()
    }

    fun lastUsedText(): String {
        val ts = prefs(context).getLong("last_used_$id", 0L)
        if (ts <= 0L) return "Never"
        val cal = Calendar.getInstance()
        val target = Calendar.getInstance().apply { timeInMillis = ts }
        if (cal.get(Calendar.YEAR) == target.get(Calendar.YEAR) &&
            cal.get(Calendar.DAY_OF_YEAR) == target.get(Calendar.DAY_OF_YEAR)
        ) return "Today"
        cal.add(Calendar.DAY_OF_YEAR, -1)
        if (cal.get(Calendar.YEAR) == target.get(Calendar.YEAR) &&
            cal.get(Calendar.DAY_OF_YEAR) == target.get(Calendar.DAY_OF_YEAR)
        ) return "Yesterday"
        return SimpleDateFormat("MMM d", Locale.US).format(Date(ts))
    }

    fun summaryLine(): String {
        val (w, h) = displaySize()
        val ramGb = ramMb() / 1024.0
        val ramLabel = if (ramGb % 1.0 == 0.0) "${ramGb.toInt()} GB" else String.format(Locale.US, "%.1f GB", ramGb)
        return "$osTitle · $ramLabel · ${cpus()} CPUs · ${w}×${h}"
    }

    fun loadPreview(): Bitmap? = runCatching {
        if (previewFile.exists()) BitmapFactory.decodeFile(previewFile.path) else null
    }.getOrNull()

    fun savePreview(src: Bitmap) {
        if (src.width <= 0 || src.height <= 0) return
        val targetW = 640
        val targetH = ((targetW.toFloat() / src.width) * src.height).toInt().coerceAtLeast(1)
        val scaled = if (src.width > targetW) Bitmap.createScaledBitmap(src, targetW, targetH, true) else src
        runCatching {
            dir.mkdirs()
            val tmp = File(dir, "preview.jpg.tmp")
            FileOutputStream(tmp).use { out ->
                scaled.compress(Bitmap.CompressFormat.JPEG, 86, out)
            }
            tmp.renameTo(previewFile)
        }.onFailure { e ->
            android.util.Log.w("MacConfig", "Failed to save preview: ${e.message}")
        }
        if (scaled !== src) scaled.recycle()
    }

    private fun readInt(name: String): Int? =
        runCatching { File(dir, name).readText().trim().toInt() }.getOrNull()

    private fun writeText(name: String, content: String) {
        runCatching {
            dir.mkdirs()
            File(dir, name).writeText("$content\n")
        }.onFailure { e ->
            android.util.Log.w("MacConfig", "Failed to write $name: ${e.message}")
        }
    }

    companion object {
        val RAM_OPTIONS = listOf(2048, 3072, 4096, 6144)
        val CPU_OPTIONS = listOf(2, 4, 6)
        val HZ_OPTIONS = listOf(24, 30, 60)
        val DISPLAY_OPTIONS = listOf(
            Resolution(1024, 640, "1024×640"),
            Resolution(1280, 720, "1280×720"),
            Resolution(1280, 800, "1280×800"),
            Resolution(1440, 900, "1440×900"),
            Resolution(1920, 1080, "1920×1080")
        )

        private val shaderSyncLock = Any()

        /**
         * Unpacks any bundled SPIR-V shaders from APK assets (`assets/spirv/`) and any user-dropped
         * shaders in `externalFilesDir/spirv/` into `files/spirv/` so Vulkan GPU acceleration works
         * immediately on any device without requiring an ADB push.
         */
        const val EXPERIMENTAL_GPU_FLAG = "experimental-gpu"

        /** Why the experimental GPU cannot run here, or null; probed once. */
        val experimentalGpuUnavailable: String? by lazy { TrilithCore.experimentalGpuUnavailable() }

        fun syncBundledShaders(context: Context): Int = synchronized(shaderSyncLock) {
            val spirvDir = File(context.filesDir, "spirv").apply { mkdirs() }
            runCatching {
                val assetNames = context.assets.list("spirv")
                    ?.filter { it.endsWith(".spv") || it.endsWith(".refl") }
                    .orEmpty()
                if (assetNames.isNotEmpty()) {
                    val pkgInfo = context.packageManager.getPackageInfo(context.packageName, 0)
                    @Suppress("DEPRECATION")
                    val stamp = "${pkgInfo.lastUpdateTime}:${assetNames.size}"
                    val stampFile = File(spirvDir, ".bundled-stamp")
                    val existingSpv = spirvDir.listFiles { f -> f.name.endsWith(".spv") }?.size ?: 0
                    val expectedSpv = assetNames.count { it.endsWith(".spv") }
                    if (!stampFile.exists() || stampFile.readText().trim() != stamp || existingSpv < expectedSpv) {
                        for (name in assetNames) {
                            val dst = File(spirvDir, name)
                            context.assets.open("spirv/$name").use { input ->
                                FileOutputStream(dst).use { out -> input.copyTo(out) }
                            }
                        }
                        spirvDir.listFiles { f -> f.isFile && f.name.startsWith("pipeline-cache") && f.name.endsWith(".bin") }
                            ?.forEach { it.delete() }
                        stampFile.writeText("$stamp\n")
                    }
                }
            }
            runCatching {
                val extSpirv = context.getExternalFilesDir(null)?.let { File(it, "spirv") }
                val dropped = extSpirv?.listFiles { f -> f.isFile && (f.name.endsWith(".spv") || f.name.endsWith(".refl")) }.orEmpty()
                if (dropped.isNotEmpty()) {
                    for (src in dropped) {
                        src.copyTo(File(spirvDir, src.name), overwrite = true)
                    }
                }
            }
            spirvDir.listFiles { f -> f.name.endsWith(".spv") }?.size ?: 0
        }

        private fun prefs(context: Context) =
            context.getSharedPreferences("trilith_mac_prefs", Context.MODE_PRIVATE)

        fun listMacs(context: Context): List<MacConfig> {
            val root = File(context.filesDir, "macs")
            val dirs = root.listFiles { f -> f.isDirectory && File(f, "disk.img").exists() }?.sortedBy { it.name }.orEmpty()
            return if (dirs.isEmpty()) listOf(MacConfig(context, File(root, "sequoia")))
            else dirs.map { MacConfig(context, it) }
        }

        fun selected(context: Context): MacConfig {
            val all = listMacs(context)
            val savedId = prefs(context).getString("selected_mac", null)
            return all.firstOrNull { it.id == savedId } ?: all.first()
        }

        fun select(context: Context, id: String) {
            prefs(context).edit().putString("selected_mac", id).apply()
        }

        fun backgroundPauseEnabled(context: Context): Boolean =
            prefs(context).getBoolean("pause_in_background", true)

        fun setBackgroundPauseEnabled(context: Context, enabled: Boolean) {
            prefs(context).edit().putBoolean("pause_in_background", enabled).apply()
        }

        fun detectProfile(cpus: Int, width: Int, height: Int, hz: Int): PerformanceProfile? =
            PerformanceProfile.entries.firstOrNull {
                it.cpus == cpus && it.width == width && it.height == height && it.hz == hz
            }

        fun thermalGuardEnabled(context: Context): Boolean =
            prefs(context).getBoolean("thermal_guard_enabled", true)

        fun setThermalGuardEnabled(context: Context, enabled: Boolean) {
            prefs(context).edit().putBoolean("thermal_guard_enabled", enabled).apply()
        }

        fun telemetryHudEnabled(context: Context): Boolean =
            prefs(context).getBoolean("show_telemetry_hud", true)

        fun setTelemetryHudEnabled(context: Context, enabled: Boolean) {
            prefs(context).edit().putBoolean("show_telemetry_hud", enabled).apply()
        }

        private fun hostRamBudgetMb(totalMb: Int): Int =
            minOf((totalMb * 0.40).toInt(), (totalMb - 4608).coerceAtLeast(2048))

        fun formatBytesShort(bytes: Long): String {
            if (bytes < 1024L * 1024L) return "${maxOf(1L, bytes / 1024L)} KB"
            val mb = bytes / (1024.0 * 1024.0)
            return if (mb >= 1024.0) String.format(Locale.US, "%.1f GB", mb / 1024.0)
            else String.format(Locale.US, "%.0f MB", mb)
        }

        fun defaultRamMb(context: Context): Int {
            val info = ActivityManager.MemoryInfo()
            context.getSystemService(ActivityManager::class.java).getMemoryInfo(info)
            val totalMb = (info.totalMem shr 20).toInt()
            if (totalMb <= 0) return 3072
            val cap = if (totalMb <= 8500) 3072 else 4096
            return RAM_OPTIONS.lastOrNull { it <= minOf(cap, hostRamBudgetMb(totalMb)) } ?: RAM_OPTIONS.first()
        }

        fun assessRam(context: Context, guestMb: Int): RamAssessment {
            val info = ActivityManager.MemoryInfo()
            (context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(info)
            val totalMb = (info.totalMem shr 20).toInt().coerceAtLeast(0)
            val availMb = (info.availMem shr 20).toInt().coerceAtLeast(0)
            val safeMaxMb = if (totalMb > 0) {
                hostRamBudgetMb(totalMb)
            } else {
                guestMb
            }
            val reserveMb = maxOf(1024, (info.threshold shr 20).toInt())
            val budgetMb = if (availMb > 0) minOf(safeMaxMb, availMb - reserveMb) else safeMaxMb
            val recommended = RAM_OPTIONS.lastOrNull { it <= budgetMb }
            val recommendedMb = recommended ?: guestMb
            val severity = when {
                totalMb > 0 && (info.lowMemory || guestMb > (totalMb * 0.50).toInt() ||
                    (availMb > 0 && guestMb + 512 > availMb && guestMb > safeMaxMb)) -> RamSeverity.CRITICAL
                totalMb > 0 && (guestMb > safeMaxMb || (availMb > 0 && guestMb + reserveMb > availMb)) -> RamSeverity.WARN
                else -> RamSeverity.OK
            }
            val totalGb = String.format(Locale.US, "%.1f GB", totalMb / 1024.0)
            val availGb = String.format(Locale.US, "%.1f GB", availMb / 1024.0)
            val guestGb = guestMb / 1024
            val recommendation = if (recommended == null) {
                "Close background apps to free memory before starting macOS."
            } else {
                "Recommended max: ${recommended / 1024} GB."
            }
            val (summary, detail) = when (severity) {
                RamSeverity.CRITICAL ->
                    "Low RAM: $guestGb GB Mac on $totalGb phone ($availGb free)" to
                        "High risk of heavy swapping, stalled boot, or Android killing Trilith. $recommendation"
                RamSeverity.WARN ->
                    "Tight RAM: $guestGb GB Mac on $totalGb phone ($availGb free)" to
                        "May swap heavily during boot or graphics work. $recommendation"
                RamSeverity.OK ->
                    "Device RAM: $totalGb total, $availGb available" to
                        "Memory headroom looks healthy for $guestGb GB."
            }
            return RamAssessment(
                severity = severity,
                guestMb = guestMb,
                totalMb = totalMb,
                availMb = availMb,
                recommendedMb = recommendedMb,
                lowMemory = info.lowMemory,
                summary = summary,
                detail = detail
            )
        }
    }
}

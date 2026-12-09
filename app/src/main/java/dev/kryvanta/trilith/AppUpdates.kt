// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.app.ActivityManager
import android.app.AlertDialog
import android.app.ApplicationExitInfo
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import org.json.JSONObject
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.concurrent.thread

/**
 * GitHub Releases updater (in-app APK install via [UpdateFileProvider] with browser fallback) and
 * crash reporter combining uncaught Kotlin exception files with Android exit reasons.
 */
object AppUpdates {
    const val REPO = "Kryvanta/Trilith"
    private const val PREFS = "updates"
    private const val CRASH_FILE = "last-crash.txt"
    private const val NATIVE_CRASH_FILE = "native_crash.txt"
    private val main by lazy { Handler(Looper.getMainLooper()) }

    data class Release(val version: String, val page: String, val apk: String?)

    sealed interface Step {
        data class Downloading(val fraction: Float) : Step
        data object Installing : Step
    }

    @Volatile var available: Release? = null
        private set
    @Volatile var lastResult: String? = null
        private set
    @Volatile var step: Step? = null
        private set
    @Volatile private var checking = false
    val isChecking: Boolean get() = checking
    /** Called on the main thread after each check or download progress update. */
    var onChange: (() -> Unit)? = null

    fun version(context: Context): String =
        runCatching { context.packageManager.getPackageInfo(context.packageName, 0).versionName }.getOrNull() ?: "0"

    fun automatic(context: Context) = prefs(context).getBoolean("auto", true)
    fun setAutomatic(context: Context, on: Boolean) = prefs(context).edit().putBoolean("auto", on).apply()
    fun dismissed(context: Context): String? = prefs(context).getString("dismissed", null)
    fun dismiss(context: Context, version: String) {
        prefs(context).edit().putString("dismissed", version).apply()
        onChange?.invoke()
    }

    fun stepText(context: Context): String? = when (val s = step) {
        is Step.Downloading -> context.getString(R.string.update_downloading, (s.fraction * 100).toInt())
        Step.Installing -> context.getString(R.string.update_installing)
        null -> null
    }

    fun checkIfDue(context: Context) {
        if (!automatic(context)) return
        if (System.currentTimeMillis() - prefs(context).getLong("last", 0L) > 3_600_000L) check(context, userAsked = false)
    }

    fun check(context: Context, userAsked: Boolean) {
        if (checking) return
        checking = true
        val app = context.applicationContext
        thread(name = "trilith-update") {
            val release = fromApi() ?: fromRedirect()
            main.post {
                checking = false
                if (release == null) {
                    lastResult = app.getString(R.string.update_unreachable)
                    if (userAsked) toast(app, lastResult!!)
                } else {
                    prefs(app).edit().putLong("last", System.currentTimeMillis()).apply()
                    val current = version(app)
                    if (isNewer(release.version, current)) {
                        val isNew = available?.version != release.version
                        available = release
                        lastResult = app.getString(R.string.update_available, release.version)
                        if (isNew || userAsked) toast(app, app.getString(R.string.update_available_toast, release.version))
                    } else {
                        available = null
                        lastResult = app.getString(R.string.update_latest, current)
                        if (userAsked) toast(app, lastResult!!)
                    }
                }
                onChange?.invoke()
            }
        }
    }

    /** Downloads the release APK with HTTPS redirect checks and launches Android's package installer. */
    fun download(context: Context) {
        val r = available ?: return
        if (step != null) return
        val app = context.applicationContext
        val apkUrl = r.apk
        if (apkUrl == null) {
            open(app, r.page)
            return
        }
        step = Step.Downloading(0f)
        toast(app, app.getString(R.string.update_downloading_toast, r.version))
        onChange?.invoke()
        thread(name = "trilith-download") {
            val updatesDir = File(app.cacheDir, "updates").apply { mkdirs() }
            updatesDir.listFiles()?.forEach { old ->
                if (old.name.endsWith(".apk") || old.name.endsWith(".part")) old.delete()
            }
            val partFile = File(updatesDir, "Trilith-${r.version}.apk.part")
            val apkFile = File(updatesDir, "Trilith-${r.version}.apk")
            var failure: String? = null
            var conn: HttpURLConnection? = null
            try {
                var url = URL(apkUrl)
                var hops = 0
                while (true) {
                    conn = (url.openConnection() as HttpURLConnection).apply {
                        connectTimeout = 15_000
                        readTimeout = 30_000
                        instanceFollowRedirects = false
                        setRequestProperty("User-Agent", "Trilith")
                    }
                    val code = conn.responseCode
                    if (code in 300..399 && hops++ < 5) {
                        val location = conn.getHeaderField("Location") ?: error("Missing redirect Location")
                        val nextUrl = URL(url, location)
                        require(nextUrl.protocol.equals("https", ignoreCase = true)) {
                            "Refusing non-HTTPS redirect"
                        }
                        conn.disconnect()
                        conn = null
                        url = nextUrl
                        continue
                    }
                    if (code != 200) error("HTTP $code")
                    break
                }
                val active = checkNotNull(conn)
                val total = active.contentLengthLong
                var lastPct = -1
                active.inputStream.use { input ->
                    partFile.outputStream().use { out ->
                        val buf = ByteArray(64 * 1024)
                        var done = 0L
                        while (true) {
                            val n = input.read(buf)
                            if (n < 0) break
                            out.write(buf, 0, n)
                            done += n
                            if (total > 0) {
                                val pct = ((done * 100L) / total).toInt().coerceIn(0, 100)
                                if (pct != lastPct) {
                                    lastPct = pct
                                    step = Step.Downloading(pct / 100f)
                                    main.post { onChange?.invoke() }
                                }
                            }
                        }
                        out.flush()
                    }
                }
                if (apkFile.exists()) apkFile.delete()
                if (!partFile.renameTo(apkFile)) {
                    partFile.copyTo(apkFile, overwrite = true)
                    partFile.delete()
                }
            } catch (t: Throwable) {
                failure = t.message ?: t.javaClass.simpleName
            } finally {
                conn?.disconnect()
            }
            main.post {
                if (failure != null) {
                    step = null
                    partFile.delete()
                    apkFile.delete()
                    toast(app, app.getString(R.string.update_download_failed, failure))
                    onChange?.invoke()
                    return@post
                }
                step = Step.Installing
                onChange?.invoke()
                val uri = UpdateFileProvider.uriFor(app, apkFile)
                val intent = Intent(Intent.ACTION_VIEW)
                    .setDataAndType(uri, "application/vnd.android.package-archive")
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
                runCatching { app.startActivity(intent) }
                    .onFailure { toast(app, app.getString(R.string.update_install_failed)) }
                step = null
                onChange?.invoke()
            }
        }
    }

    private fun fromApi(): Release? = runCatching {
        val conn = (URL("https://api.github.com/repos/$REPO/releases/latest").openConnection() as HttpURLConnection).apply {
            connectTimeout = 15_000
            readTimeout = 15_000
            setRequestProperty("Accept", "application/vnd.github+json")
            setRequestProperty("User-Agent", "Trilith")
        }
        try {
            if (conn.responseCode != 200) return null
            val json = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
            val assets = json.optJSONArray("assets")
            var apk: String? = null
            if (assets != null) for (i in 0 until assets.length()) {
                val a = assets.getJSONObject(i)
                if (a.optString("name").lowercase().endsWith(".apk")) {
                    apk = a.optString("browser_download_url").ifBlank { null }
                    break
                }
            }
            Release(json.getString("tag_name").removePrefix("v"), json.getString("html_url"), apk)
        } finally {
            conn.disconnect()
        }
    }.getOrNull()

    /** github.com's /releases/latest redirect has no API rate limit (60 an hour, often shared on mobile networks). */
    private fun fromRedirect(): Release? = runCatching {
        val conn = (URL("https://github.com/$REPO/releases/latest").openConnection() as HttpURLConnection).apply {
            requestMethod = "HEAD"
            instanceFollowRedirects = false
            connectTimeout = 15_000
            readTimeout = 15_000
            setRequestProperty("User-Agent", "Trilith")
        }
        try {
            val location = conn.getHeaderField("Location") ?: return null
            if (!location.contains("/releases/tag/")) return null
            val tag = location.substringAfterLast('/')
            val v = tag.removePrefix("v")
            Release(v, location, "https://github.com/$REPO/releases/download/$tag/Trilith-$v.apk")
        } finally {
            conn.disconnect()
        }
    }.getOrNull()

    /** "0.1.10" is newer than "0.1.9". */
    fun isNewer(a: String, than: String): Boolean {
        val x = a.split('.').map { it.takeWhile(Char::isDigit).toIntOrNull() ?: 0 }
        val y = than.split('.').map { it.takeWhile(Char::isDigit).toIntOrNull() ?: 0 }
        for (i in 0 until maxOf(x.size, y.size)) {
            val p = x.getOrElse(i) { 0 }
            val q = y.getOrElse(i) { 0 }
            if (p != q) return p > q
        }
        return false
    }

    // Crash handling

    fun installCrashHandler(context: Context) {
        val appCtx = context.applicationContext
        runCatching { TrilithCore.setCrashLogPath(File(appCtx.filesDir, NATIVE_CRASH_FILE).absolutePath) }
        val file = File(appCtx.filesDir, CRASH_FILE)
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            runCatching {
                val trace = StringWriter().also { e.printStackTrace(PrintWriter(it)) }.toString()
                file.writeText("Exception: ${e.javaClass.name}: ${e.message.orEmpty()}\nThread: ${t.name}\nTime: ${stamp()}\n\n$trace")
            }
            previous?.uncaughtException(t, e)
        }
    }

    fun recordVmMemory(context: Context, operation: String, ramMb: Int, cpus: Int) {
        if (Build.VERSION.SDK_INT < 30) return
        val am = context.getSystemService(ActivityManager::class.java)
        val info = ActivityManager.MemoryInfo()
        runCatching {
            am.getMemoryInfo(info)
            val summary = "$operation; guest RAM ${ramMb} MiB, vCPUs $cpus; " +
                "host RAM ${info.totalMem shr 20} MiB total, ${info.availMem shr 20} MiB available"
            am.setProcessStateSummary(summary.encodeToByteArray())
        }
    }

    /** The last run's crash, if any: a Kotlin crash file, else a native crash or ANR Android recorded. Shown once. */
    private fun takeLastReport(context: Context): String? {
        val file = File(context.filesDir, CRASH_FILE)
        val nativeFile = File(context.filesDir, NATIVE_CRASH_FILE)
        val p = prefs(context)
        val lastSeen = p.getLong("exit_seen", 0L)
        var report: String? = null
        if (file.exists()) {
            report = runCatching { file.readText() }.getOrNull()
            file.delete()
        }
        val nativeDetail = if (nativeFile.exists()) {
            runCatching { nativeFile.readText() }.getOrNull()?.trim().also { nativeFile.delete() }
        } else {
            null
        }
        if (Build.VERSION.SDK_INT >= 30) {
            val am = context.getSystemService(ActivityManager::class.java)
            val exit = runCatching { am.getHistoricalProcessExitReasons(context.packageName, 0, 1).firstOrNull() }.getOrNull()
            if (lastSeen == 0L) {
                // Record the first launch even on a fresh install with no exit history.
                p.edit().putLong("exit_seen", exit?.timestamp ?: System.currentTimeMillis()).apply()
            } else if (exit != null && exit.timestamp > lastSeen) {
                p.edit().putLong("exit_seen", exit.timestamp).apply()
                val kind = when (exit.reason) {
                    ApplicationExitInfo.REASON_CRASH_NATIVE -> "Native crash"
                    ApplicationExitInfo.REASON_ANR -> "Not responding (ANR)"
                    ApplicationExitInfo.REASON_CRASH -> if (report == null) "Crash" else null
                    ApplicationExitInfo.REASON_LOW_MEMORY -> "Closed by Android: low memory"
                    else -> null
                }
                if (kind != null && report == null) {
                    report = buildString {
                        appendLine("Exception: $kind")
                        appendLine("Time: ${SimpleDateFormat("yyyy-MM-dd HH:mm:ss Z", Locale.US).format(Date(exit.timestamp))}")
                        appendLine("Status: ${exit.status}")
                        appendLine("Description: ${exit.description.orEmpty()}")
                        appendLine("Last Android sample: PSS ${exit.pss} kB, RSS ${exit.rss} kB")
                        exit.processStateSummary?.decodeToString()?.takeIf { it.startsWith("Mac ") }?.let {
                            appendLine("Last VM operation: $it")
                        }
                        if (!nativeDetail.isNullOrBlank()) {
                            appendLine()
                            appendLine(nativeDetail)
                        }
                    }
                }
            }
        }
        if (report == null && !nativeDetail.isNullOrBlank()) {
            report = "Exception: Native crash\n\n$nativeDetail"
        }
        return report?.takeIf { it.isNotBlank() }?.let { if (it.length > 6000) it.take(6000) + "\n..." else it }
    }

    /** At launch: shows the last run's crash, with Send report / Copy error. */
    fun offerCrashReport(activity: android.app.Activity) {
        val report = takeLastReport(activity) ?: return
        AlertDialog.Builder(activity, android.R.style.Theme_DeviceDefault_Dialog_Alert)
            .setTitle("Trilith")
            .setMessage(activity.getString(R.string.crash_notice))
            .setPositiveButton(activity.getString(R.string.crash_send)) { _, _ -> open(activity, issueUrl(activity, report)) }
            .setNegativeButton(activity.getString(R.string.crash_copy)) { _, _ ->
                activity.getSystemService(ClipboardManager::class.java)?.setPrimaryClip(ClipData.newPlainText("Trilith crash", report))
            }
            .setNeutralButton("OK", null)
            .show()
    }

    private fun issueUrl(context: Context, report: String): String {
        val v = version(context)
        val short = if (report.length > 3000) report.take(3000) + "\n..." else report
        val first = report.lineSequence().firstOrNull { it.startsWith("Exception:") }?.removePrefix("Exception:")?.trim()?.take(80)
        val device = "${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE}) - Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})"
        val body = """
            |**Trilith:** $v
            |**Thiết bị / Device:** $device
            |**Lúc đó đang làm gì? / What were you doing?**
            |
            |
            |```
            |$short
            |```
        """.trimMargin()
        return Uri.parse("https://github.com/$REPO/issues/new").buildUpon()
            .appendQueryParameter("title", "[Crash] Trilith $v" + (first?.let { " - $it" } ?: ""))
            .appendQueryParameter("labels", "bug")
            .appendQueryParameter("body", body)
            .build().toString()
    }

    fun bugReportUrl(context: Context): String {
        val v = version(context)
        val device = "${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE}) - Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})"
        val body = """
            |**Trilith:** $v
            |**Thiết bị / Device:** $device
            |**Mô tả lỗi / Description:**
            |
            |
        """.trimMargin()
        return Uri.parse("https://github.com/$REPO/issues/new").buildUpon()
            .appendQueryParameter("title", "[Bug] Trilith $v")
            .appendQueryParameter("labels", "bug")
            .appendQueryParameter("body", body)
            .build().toString()
    }

    fun openBugReport(context: Context) {
        open(context, bugReportUrl(context))
    }

    private fun open(context: Context, url: String) {
        runCatching { context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
            .onFailure { e -> android.util.Log.w("AppUpdates", "Failed to open URL: ${e.message}") }
    }

    private fun toast(context: Context, text: String) = Toast.makeText(context, text, Toast.LENGTH_LONG).show()
    private fun stamp() = SimpleDateFormat("yyyy-MM-dd HH:mm:ss Z", Locale.US).format(Date())
    private fun prefs(context: Context) = context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
}

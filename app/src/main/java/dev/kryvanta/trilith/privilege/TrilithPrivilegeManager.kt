// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith.privilege

import android.content.ComponentName
import android.content.Context
import android.content.ServiceConnection
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.os.IBinder
import dev.kryvanta.trilith.BuildConfig
import rikka.shizuku.Shizuku
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

enum class PrivilegeTier(val label: String) {
    ROOT("Root (uid 0)"),
    SHIZUKU("Shizuku (uid 2000)"),
    NONE("Non-Root"),
}

data class PrivilegeSnapshot(
    val tier: PrivilegeTier = PrivilegeTier.NONE,
    val rootGranted: Boolean = false,
    val shizukuRunning: Boolean = false,
    val shizukuGranted: Boolean = false,
    val phantomProtected: Boolean = false,
    val detail: String = "Non-Root",
)

/**
 * 3-tier privilege helper for Trilith: Root (uid 0) -> Shizuku (uid 2000) -> Non-Root.
 * Supports 1-tap Phantom Process Killer disabling, Doze whitelist, and Root VM memory/priority tuning.
 */
object TrilithPrivilegeManager {
    const val PERMISSION_REQUEST_CODE = 4001
    private const val SU_PATH_PREFIX =
        "PATH=/product/bin:/apex/com.android.runtime/bin:/system/bin:/system/xbin:/sbin:/debug_ramdisk:\$PATH"
    private const val PROBE_TIMEOUT_MS = 2_000L
    private const val CMD_TIMEOUT_MS = 10_000L
    private val PACKAGE_NAME_RE = Regex("^[a-zA-Z0-9._]+$")

    private val lock = Any()
    @Volatile
    private var initialized = false
    private lateinit var userServiceArgs: Shizuku.UserServiceArgs
    private var service: ITrilithShellService? = null
    private var pendingLatch: CountDownLatch? = null
    private val changeCallback = AtomicReference<(() -> Unit)?>(null)

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            if (binder != null && binder.pingBinder()) {
                synchronized(lock) {
                    service = ITrilithShellService.Stub.asInterface(binder)
                    pendingLatch?.countDown()
                }
            }
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            synchronized(lock) { service = null }
        }
    }

    private val binderReceived = Shizuku.OnBinderReceivedListener { changeCallback.get()?.invoke() }
    private val binderDead = Shizuku.OnBinderDeadListener {
        synchronized(lock) { service = null }
        changeCallback.get()?.invoke()
    }
    private val permListener = Shizuku.OnRequestPermissionResultListener { code, _ ->
        if (code == PERMISSION_REQUEST_CODE) {
            changeCallback.get()?.invoke()
        }
    }

    fun init(context: Context) {
        if (initialized) return
        val appCtx = context.applicationContext
        val pkgInfo = appCtx.packageManager.getPackageInfo(appCtx.packageName, 0)
        val installedSec = (pkgInfo.lastUpdateTime / 1000L).toInt()
        val isDebug = (appCtx.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
        userServiceArgs = Shizuku.UserServiceArgs(
            ComponentName(appCtx.packageName, TrilithShellService::class.java.name),
        )
            .daemon(false)
            .processNameSuffix("shell")
            .debuggable(isDebug)
            .version(BuildConfig.VERSION_CODE * 31 + installedSec)

        runCatching {
            Shizuku.addBinderReceivedListenerSticky(binderReceived)
            Shizuku.addBinderDeadListener(binderDead)
            Shizuku.addRequestPermissionResultListener(permListener)
        }
        initialized = true
    }

    fun release() {
        changeCallback.set(null)
        if (!initialized) return
        runCatching {
            val shouldUnbind = synchronized(lock) {
                val hadService = service != null || pendingLatch != null
                service = null
                pendingLatch?.countDown()
                pendingLatch = null
                hadService
            }
            if (shouldUnbind && ::userServiceArgs.isInitialized) {
                Shizuku.unbindUserService(userServiceArgs, connection, true)
            }
            Shizuku.removeBinderReceivedListener(binderReceived)
            Shizuku.removeBinderDeadListener(binderDead)
            Shizuku.removeRequestPermissionResultListener(permListener)
        }
        initialized = false
    }

    fun setOnChangedListener(callback: (() -> Unit)?) {
        changeCallback.set(callback)
    }

    fun resolveTier(rootGranted: Boolean, shizukuGranted: Boolean): PrivilegeTier = when {
        rootGranted -> PrivilegeTier.ROOT
        shizukuGranted -> PrivilegeTier.SHIZUKU
        else -> PrivilegeTier.NONE
    }

    fun parsePhantomProtected(maxRaw: String, monitorRaw: String): Boolean {
        val mon = monitorRaw.trim()
        val maxInt = maxRaw.trim().toIntOrNull()
        return mon.equals("false", ignoreCase = true) || (maxInt != null && maxInt >= 256)
    }

    fun buildRootVmBoostCommand(pid: Int): String =
        "sysctl -w vm.max_map_count=524288 >/dev/null 2>&1 || true; " +
            "renice -n -5 -p $pid >/dev/null 2>&1 || true"

    fun buildPhantomAndWhitelistCommand(packageName: String): String {
        require(PACKAGE_NAME_RE.matches(packageName)) { "Invalid package name: $packageName" }
        return "device_config set_sync_disabled_for_tests persistent && " +
            "device_config put activity_manager max_phantom_processes 2147483647 && " +
            "settings put global settings_enable_monitor_phantom_procs false && " +
            "dumpsys deviceidle whitelist +$packageName"
    }

    fun isRootGranted(): Boolean {
        val (code, out, _) = execSu("id", PROBE_TIMEOUT_MS)
        return code == 0 && out.contains("uid=0")
    }

    fun isShizukuRunning(): Boolean =
        runCatching { Shizuku.pingBinder() && !Shizuku.isPreV11() }.getOrDefault(false)

    fun isShizukuGranted(): Boolean =
        isShizukuRunning() && runCatching {
            Shizuku.checkSelfPermission() == PackageManager.PERMISSION_GRANTED
        }.getOrDefault(false)

    fun requestShizukuPermission() {
        runCatching {
            if (isShizukuRunning() && Shizuku.checkSelfPermission() != PackageManager.PERMISSION_GRANTED) {
                Shizuku.requestPermission(PERMISSION_REQUEST_CODE)
            }
        }
    }

    fun probe(): PrivilegeSnapshot {
        val rootOk = isRootGranted()
        val shizukuUp = isShizukuRunning()
        val shizukuOk = if (shizukuUp) isShizukuGranted() else false
        val tier = resolveTier(rootOk, shizukuOk)
        var phantomOk = false
        var detail = tier.label
        if (tier != PrivilegeTier.NONE) {
            val probeCmd = "printf '%s\\n%s\\n' " +
                "\"\$(device_config get activity_manager max_phantom_processes 2>/dev/null)\" " +
                "\"\$(settings get global settings_enable_monitor_phantom_procs 2>/dev/null)\""
            val (code, out, _) = execWithKnownState(probeCmd, rootOk, shizukuOk)
            val lines = out.split('\n')
            val maxOut = lines.getOrElse(0) { "" }
            val monOut = lines.getOrElse(1) { "" }
            if (code == 0 || maxOut.isNotBlank() || monOut.isNotBlank()) {
                phantomOk = parsePhantomProtected(maxOut, monOut)
                detail = if (phantomOk) {
                    "Phantom Killer: Off"
                } else {
                    "Phantom Killer: On (max=${maxOut.trim().ifBlank { "32" }})"
                }
            }
        }
        return PrivilegeSnapshot(tier, rootOk, shizukuUp, shizukuOk, phantomOk, detail)
    }

    fun disablePhantomAndWhitelist(packageName: String): PrivilegeSnapshot {
        val (code, _, err) = execWithKnownState(
            buildPhantomAndWhitelistCommand(packageName),
            useRoot = isRootGranted(),
            useShizuku = isShizukuGranted(),
        )
        val snap = probe()
        if (code != 0 && !snap.phantomProtected) {
            return snap.copy(detail = err.ifBlank { "exit=$code" })
        }
        return snap
    }

    fun applyRootVmBoost(pid: Int): Boolean {
        if (pid <= 0) return false
        val (code, _, _) = execSu(buildRootVmBoostCommand(pid), PROBE_TIMEOUT_MS)
        return code == 0
    }

    private fun execWithKnownState(command: String, useRoot: Boolean, useShizuku: Boolean): Triple<Int, String, String> {
        if (useRoot) return execSu(command, CMD_TIMEOUT_MS)
        if (useShizuku) return execShizuku(command, CMD_TIMEOUT_MS)
        return Triple(-2, "", "No privilege backend active")
    }

    private fun execShizuku(command: String, timeoutMs: Long): Triple<Int, String, String> = try {
        val svc = getOrBindShizukuService() ?: return Triple(-2, "", "ShellService unavailable")
        val encoded = svc.exec(command, timeoutMs) ?: return Triple(-2, "", "Null response")
        val parts = encoded.split("\u0000", limit = 3)
        val code = parts.getOrNull(0)?.toIntOrNull() ?: -2
        Triple(code, parts.getOrNull(1).orEmpty(), parts.getOrNull(2).orEmpty())
    } catch (t: Throwable) {
        Triple(-2, "", t.message ?: "Shizuku failed")
    }

    private fun getOrBindShizukuService(): ITrilithShellService? {
        if (!::userServiceArgs.isInitialized) return null
        val latch: CountDownLatch
        synchronized(lock) {
            service?.takeIf { it.asBinder().pingBinder() }?.let { return it }
            service = null
            val current = pendingLatch
            if (current == null || current.count == 0L) {
                val next = CountDownLatch(1)
                pendingLatch = next
                try {
                    Shizuku.bindUserService(userServiceArgs, connection)
                } catch (t: Throwable) {
                    pendingLatch = null
                    next.countDown()
                    throw t
                }
                latch = next
            } else {
                latch = current
            }
        }
        latch.await(8_000L, TimeUnit.MILLISECONDS)
        return synchronized(lock) {
            if (pendingLatch === latch && service == null) {
                pendingLatch = null
            }
            service
        }
    }

    private fun execSu(command: String, timeoutMs: Long): Triple<Int, String, String> {
        val escaped = "'" + command.replace("'", "'\\''") + "'"
        return ProcessRunner.run(
            listOf("/system/bin/sh", "-c", "$SU_PATH_PREFIX exec su -c $escaped"),
            timeoutMs,
            "trilith-su",
        )
    }
}

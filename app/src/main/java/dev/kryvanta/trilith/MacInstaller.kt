// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.content.Context
import android.os.StatFs
import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/** Downloads Apple macOS restore images (IPSW) with Range resume and installs onto a new virtual Mac via libtrilith. */
class MacInstaller(private val context: Context) {
    data class Release(
        val id: String,
        val name: String,
        val url: String,
        val bytes: Long,
        val diskBytes: Long,
        val note: String
    )

    enum class Phase { IDLE, DOWNLOADING, PREPARING, INSTALLING, DONE, FAILED }

    @Volatile var phase = Phase.IDLE
        private set
    @Volatile var statusMessage = ""
        private set
    @Volatile var receivedBytes = 0L
        private set
    @Volatile var expectedBytes = 0L
        private set
    @Volatile var speedBytesPerSec = 0L
        private set
    @Volatile var installStep = 0
        private set
    @Volatile var installProgress = 0.0
        private set
    @Volatile var targetName = ""
        private set

    private val cancelFlag = AtomicBoolean(false)
    val isBusy: Boolean
        get() = phase == Phase.DOWNLOADING || phase == Phase.PREPARING || phase == Phase.INSTALLING

    val imageDir: File get() = File(context.filesDir, "restore-images")

    fun imageFile(r: Release): File = File(imageDir, "${r.id}.ipsw")
    fun partFile(r: Release): File = File(imageDir, "${r.id}.ipsw.part")

    fun haveImage(r: Release): Boolean {
        val f = imageFile(r)
        return f.exists() && f.length() > r.bytes / 2
    }

    fun partSize(r: Release): Long {
        val f = partFile(r)
        return if (f.exists() && f.length() > 0L) f.length() else 0L
    }

    fun deleteDownload(r: Release) {
        if (isBusy) return
        runCatching { imageFile(r).delete() }
        runCatching { partFile(r).delete() }
    }

    fun freeBytes(): Long = runCatching {
        val sf = StatFs(context.filesDir.path)
        sf.availableBytes
    }.getOrDefault(0L)

    fun spaceNeeded(r: Release): Long {
        val dlLeft = if (haveImage(r)) 0L else (r.bytes - partSize(r)).coerceAtLeast(0L)
        return dlLeft + r.diskBytes
    }

    fun formatGb(bytes: Long): String =
        String.format(Locale.US, "%.2f GB", bytes / (1024.0 * 1024.0 * 1024.0))

    fun stepName(step: Int): String = when (step) {
        0 -> "Finding the Mac…"
        1 -> "Starting the installer…"
        2 -> "Writing macOS system image…"
        3 -> "Verifying macOS…"
        4 -> "Installing firmware…"
        6, 7 -> "Installing system files…"
        100 -> "macOS installed"
        else -> "Installing macOS…"
    }

    fun resetIfFinished() {
        if (!isBusy) {
            phase = Phase.IDLE
            statusMessage = ""
        }
    }

    fun cancel() {
        cancelFlag.set(true)
        if (phase == Phase.INSTALLING && TrilithCore.state() == 1) {
            TrilithCore.stop()
        }
    }

    fun startInstall(
        release: Release,
        macName: String,
        ramMb: Int,
        cpus: Int,
        deleteAfter: Boolean,
        onFinished: (Boolean, String?) -> Unit
    ) {
        if (isBusy) return
        cancelFlag.set(false)
        targetName = macName.ifBlank { "Mac" }
        phase = Phase.DOWNLOADING
        statusMessage = "Connecting to Apple CDN…"
        receivedBytes = if (haveImage(release)) release.bytes else partSize(release)
        expectedBytes = release.bytes
        speedBytesPerSec = 0L
        installStep = 0
        installProgress = 0.0

        Thread {
            var createdMacId: String? = null
            try {
                imageDir.mkdirs()
                val ipsw = imageFile(release)
                if (!haveImage(release)) {
                    downloadWithResume(release, ipsw)
                }
                if (cancelFlag.get()) throw IllegalStateException("Cancelled.")

                phase = Phase.PREPARING
                statusMessage = "Preparing virtual Mac…"
                val rom = findBootRom() ?: fetchBootRom()

                val slugBase = targetName.lowercase(Locale.US).replace(Regex("[^a-z0-9]+"), "-").trim('-').ifEmpty { "mac" }
                var macDir = File(context.filesDir, "macs/$slugBase")
                var suffix = 2
                while (File(macDir, "disk.img").exists()) {
                    macDir = File(context.filesDir, "macs/${slugBase}-$suffix")
                    suffix++
                }
                macDir.mkdirs()
                createdMacId = macDir.name

                File(macDir, "name.txt").writeText("$targetName\n")
                File(macDir, "os-name").writeText("${release.name}\n")
                File(macDir, "ram-mb").writeText("$ramMb\n")
                File(macDir, "cpus").writeText("$cpus\n")
                File(macDir, "display-size").writeText("1280 720\n")
                File(macDir, "refresh-hz").writeText("24\n")

                val dstRom = File(macDir, "AVPBooter.vmapple2.bin")
                if (rom.canonicalPath != dstRom.canonicalPath) {
                    rom.copyTo(dstRom, overwrite = true)
                }

                val disk = File(macDir, "disk.img")
                RandomAccessFile(disk, "rw").use { raf ->
                    raf.setLength(64L shl 30) // 64 GB sparse disk
                }
                val aux = File(macDir, "aux.img")
                if (!TrilithCore.makeAux(aux.path)) {
                    throw IllegalStateException("Could not create auxiliary storage.")
                }

                val ecid = (1L shl 40) + (SecureRandom().nextLong() and ((1L shl 52) - 1L))
                File(macDir, "disk.img.ecid").writeText(java.lang.Long.toHexString(ecid) + "\n")

                val workDir = File(macDir, "restore").apply { mkdirs() }
                val restoreRam = ramMb.coerceIn(2048, 4096)

                phase = Phase.INSTALLING
                statusMessage = "Starting DFU restore…"
                val err = TrilithCore.install(
                    dstRom.path,
                    disk.path,
                    aux.path,
                    ecid,
                    ipsw.path,
                    workDir.path,
                    restoreRam,
                    cpus
                )
                if (err != null) throw IllegalStateException(err)

                while (!cancelFlag.get()) {
                    Thread.sleep(1000)
                    val s = TrilithCore.installStep()
                    val p = TrilithCore.installProgress()
                    installStep = s
                    installProgress = p
                    statusMessage = stepName(s)
                    if (s == 100) break
                    if (s == 101) {
                        val reason = TrilithCore.exitReason()
                        throw IllegalStateException(reason ?: "macOS restore failed.")
                    }
                    if (TrilithCore.state() == 2 && s < 100) {
                        var finished = false
                        for (i in 0 until 60) {
                            Thread.sleep(1000)
                            if (TrilithCore.installStep() == 100) {
                                finished = true
                                break
                            }
                        }
                        if (finished) break
                        throw IllegalStateException("Mac stopped during restore (${TrilithCore.exitReason() ?: "unknown error"}). ")
                    }
                }
                if (cancelFlag.get()) throw IllegalStateException("Restore cancelled.")

                if (TrilithCore.state() == 1) TrilithCore.stop()
                runCatching { workDir.deleteRecursively() }
                if (deleteAfter) runCatching { ipsw.delete() }
                MacConfig.select(context, macDir.name)
                phase = Phase.DONE
                statusMessage = "$targetName is ready to boot."
                onFinished(true, macDir.name)
            } catch (t: Throwable) {
                phase = Phase.FAILED
                statusMessage = t.message ?: "Installation failed."
                if (createdMacId != null) {
                    val partial = File(context.filesDir, "macs/$createdMacId")
                    if (!File(partial, "disk.img").exists() || phase == Phase.FAILED) {
                        // Leave partial files removed only if restore never completed.
                        runCatching { partial.deleteRecursively() }
                    }
                }
                onFinished(false, null)
            }
        }.start()
    }

    private fun downloadWithResume(r: Release, dest: File) {
        val part = partFile(r)
        val buf = ByteArray(256 * 1024)
        var lastTickMs = System.currentTimeMillis()
        var lastTickBytes = part.length()

        for (attempt in 1..20) {
            if (cancelFlag.get()) return
            var have = if (part.exists()) part.length() else 0L
            if (r.bytes > 0L && have == r.bytes) break

            val conn = (URL(r.url).openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 30_000
                instanceFollowRedirects = true
                if (have > 0L) setRequestProperty("Range", "bytes=$have-")
            }
            try {
                val code = conn.responseCode
                if (have > 0L && code == 200) {
                    part.delete()
                    have = 0L
                } else if (code >= 400) {
                    throw IllegalStateException("Apple CDN returned HTTP $code")
                }
                val contentLen = conn.contentLengthLong
                if (contentLen > 0L) expectedBytes = have + contentLen

                RandomAccessFile(part, "rw").use { raf ->
                    raf.seek(have)
                    conn.inputStream.use { input ->
                        while (!cancelFlag.get()) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            raf.write(buf, 0, n)
                            have += n
                            receivedBytes = have
                            val now = System.currentTimeMillis()
                            val dt = now - lastTickMs
                            if (dt >= 500L) {
                                speedBytesPerSec = ((have - lastTickBytes) * 1000L) / dt
                                lastTickMs = now
                                lastTickBytes = have
                                statusMessage = "Downloading ${r.name}…"
                            }
                        }
                    }
                }
                if (cancelFlag.get()) return
                if (have >= expectedBytes && expectedBytes > 0L) break
            } catch (e: Exception) {
                if (attempt >= 20) throw e
                statusMessage = "Connection interrupted, resuming (attempt $attempt)…"
                Thread.sleep(2000)
            } finally {
                conn.disconnect()
            }
        }
        if (cancelFlag.get()) return
        if (dest.exists()) dest.delete()
        if (!part.renameTo(dest)) throw IllegalStateException("Could not save downloaded IPSW.")
    }

    /** Downloads the boot ROM from Apple's CDN (one ranged request, as tools/fetch_boot_rom.sh does) and checks its SHA-256. */
    private fun fetchBootRom(): File {
        statusMessage = "Fetching the boot ROM…"
        val dir = File(context.filesDir, "bootrom").apply { mkdirs() }
        val block = File(dir, "block.part")
        val rom = File(dir, "AVPBooter.vmapple2.bin")
        try {
            val conn = URL(BOOT_ROM_URL).openConnection() as HttpURLConnection
            conn.setRequestProperty("Range", "bytes=$BOOT_ROM_OFFSET-${BOOT_ROM_OFFSET + BOOT_ROM_LENGTH - 1}")
            conn.connectTimeout = 30_000
            conn.readTimeout = 60_000
            try {
                if (conn.responseCode != 206) throw IllegalStateException("The boot ROM download failed (HTTP ${conn.responseCode}).")
                conn.inputStream.use { input -> block.outputStream().use { input.copyTo(it) } }
            } finally {
                conn.disconnect()
            }
            if (block.length() != BOOT_ROM_LENGTH) throw IllegalStateException("The boot ROM download is incomplete.")
            if (!TrilithCore.extractBootRom(block.path, rom.path)) throw IllegalStateException("Could not unpack the boot ROM.")
            val sha = java.security.MessageDigest.getInstance("SHA-256").digest(rom.readBytes())
                .joinToString("") { "%02x".format(it) }
            if (sha != BOOT_ROM_SHA256) {
                rom.delete()
                throw IllegalStateException("The boot ROM does not match the one the engine expects.")
            }
            return rom
        } catch (e: java.io.IOException) {
            throw IllegalStateException("Could not download the boot ROM: ${e.message}")
        } finally {
            block.delete()
        }
    }

    private fun findBootRom(): File? {
        val dedicated = File(context.filesDir, "bootrom/AVPBooter.vmapple2.bin")
        if (dedicated.exists() && dedicated.length() > 100_000L) return dedicated
        // A ROM dropped into the app's shared folder (adb push or a file manager) is moved into private storage.
        val dropped = context.getExternalFilesDir(null)?.let { File(it, "AVPBooter.vmapple2.bin") }
        if (dropped != null && dropped.exists() && dropped.length() > 100_000L) {
            dedicated.parentFile?.mkdirs()
            runCatching { dropped.copyTo(dedicated, overwrite = true) }
            if (dedicated.exists() && dedicated.length() > 100_000L) return dedicated
            return dropped
        }
        val macs = File(context.filesDir, "macs").listFiles() ?: return null
        for (dir in macs) {
            val cand = File(dir, "AVPBooter.vmapple2.bin")
            if (cand.exists() && cand.length() > 100_000L) return cand
        }
        return null
    }

    companion object {
        private const val BOOT_ROM_URL =
            "https://updates.cdn-apple.com/2024SummerFCS/fullrestores/062-52859/932E0A8F-6644-4759-82DA-F8FA8DEA806A/UniversalMac_14.6.1_23G93_Restore.ipsw"
        private const val BOOT_ROM_OFFSET = 5349700747L
        private const val BOOT_ROM_LENGTH = 859848L
        private const val BOOT_ROM_SHA256 = "fd4973e42e609751830df6f3dd2d2b2ad2309fe38f0ca0f5aba02dcbefe45f91"

        val RELEASES = listOf(
            Release(
                id = "24G90",
                name = "macOS Sequoia 15.6.1",
                url = "https://updates.cdn-apple.com/2025SummerFCS/fullrestores/093-10809/CFD6DD38-DAF0-40DA-854F-31AAD1294C6F/UniversalMac_15.6.1_24G90_Restore.ipsw",
                bytes = 16_035L shl 20,
                diskBytes = 26L shl 30,
                note = "Recommended: verified on Trilith for Android."
            ),
            Release(
                id = "23G93",
                name = "macOS Sonoma 14.6.1",
                url = "https://updates.cdn-apple.com/2024SummerFCS/fullrestores/062-52859/932E0A8F-6644-4759-82DA-F8FA8DEA806A/UniversalMac_14.6.1_23G93_Restore.ipsw",
                bytes = 13_482L shl 20,
                diskBytes = 24L shl 30,
                note = "Smaller download for devices short on storage."
            ),
            Release(
                id = "25G83",
                name = "macOS Tahoe 26.6.2",
                url = "https://updates.cdn-apple.com/2026SummerFCS/fullrestores/140-75212/A2A24B94-1FC1-45A3-93F7-C51B02AF1F4D/UniversalMac_26.6.2_25G83_Restore.ipsw",
                bytes = 18_856L shl 20,
                diskBytes = 28L shl 30,
                note = "Experimental: slower first-time setup on mobile."
            )
        )
    }
}

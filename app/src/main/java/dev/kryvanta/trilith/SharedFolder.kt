// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.UUID

/** Manages the host/guest WebDAV shared folder (`files/shared/`, mounted in macOS at `http://10.0.2.4/`). */
object SharedFolder {
    const val WEBDAV_URL = "http://10.0.2.4/"
    const val MOUNT_CMD = "osascript -e 'mount volume \"http://10.0.2.4/\"'\n"
    const val CLIPBOARD_AGENT_CMD = "curl -s http://10.0.2.4/.trilith/install | sh\n"
    const val INSTALL_APP_CMD = "curl -s http://10.0.2.4/.trilith/install-app | sh\n"
    const val LIGHTEN_CMD = "curl -s http://10.0.2.4/.trilith/lighten | sh\n"
    const val SHRINK_CMD = "curl -s http://10.0.2.4/.trilith/shrink | sh\n"
    const val SHRINK_COMPACT_CMD = "curl -s http://10.0.2.4/.trilith/shrink-compact | sh\n"

    data class Entry(
        val file: File,
        val name: String,
        val size: Long,
        val isDir: Boolean,
        val modifiedMs: Long
    )

    fun dir(context: Context): File = File(context.filesDir, "shared").apply { mkdirs() }

    fun list(root: File): List<Entry> {
        val children = root.listFiles() ?: return emptyList()
        return children
            .filter { !it.name.startsWith(".") }
            .map { f ->
                Entry(
                    file = f,
                    name = f.name,
                    size = if (f.isDirectory) 0L else f.length(),
                    isDir = f.isDirectory,
                    modifiedMs = f.lastModified()
                )
            }
            .sortedWith(compareBy<Entry> { !it.isDir }.thenByDescending { it.modifiedMs })
    }

    fun totalBytes(root: File): Long = list(root).filter { !it.isDir }.sumOf { it.size }

    fun sanitizeFilename(raw: String?): String {
        val normalized = (raw ?: "")
            .trim()
            .replace('/', '_')
            .replace('\\', '_')
            .filter { ch -> ch.code >= 32 && ch.code != 127 }
            .trimStart('.')
            .trim()
        val safe = if (normalized.isEmpty() || normalized == "." || normalized == "..") "file" else normalized
        return if (safe.length > 180) safe.take(180) else safe
    }

    fun uniqueFile(root: File, name: String): File {
        val clean = sanitizeFilename(name)
        var candidate = File(root, clean)
        if (!candidate.exists()) return candidate
        val dot = clean.lastIndexOf('.')
        val (base, ext) = if (dot > 0) clean.substring(0, dot) to clean.substring(dot) else clean to ""
        var index = 2
        while (candidate.exists()) {
            candidate = File(root, "$base ($index)$ext")
            index++
        }
        return candidate
    }

    fun deleteEntry(root: File, target: File): Boolean {
        val rootPath = runCatching { root.canonicalFile.path }.getOrNull() ?: return false
        val targetPath = runCatching { target.canonicalFile.path }.getOrNull() ?: return false
        if (!targetPath.startsWith(rootPath + File.separator)) return false
        return target.deleteRecursively()
    }

    fun importUri(context: Context, uri: Uri): Result<File> = runCatching {
        val root = dir(context)
        val rawName = resolveDisplayName(context, uri)
        val cleanName = sanitizeFilename(rawName)
        val temp = File(root, ".import-${UUID.randomUUID()}.part")
        try {
            val input = context.contentResolver.openInputStream(uri)
                ?: throw IllegalStateException("Cannot read selected file")
            input.use { src ->
                FileOutputStream(temp).use { dst ->
                    val buf = ByteArray(65536)
                    while (true) {
                        val n = src.read(buf)
                        if (n <= 0) break
                        dst.write(buf, 0, n)
                    }
                    dst.flush()
                }
            }
            val dest = uniqueFile(root, cleanName)
            if (!temp.renameTo(dest)) {
                temp.copyTo(dest, overwrite = true)
                temp.delete()
            }
            dest
        } catch (t: Throwable) {
            temp.delete()
            throw t
        }
    }

    fun exportFile(context: Context, source: File, targetUri: Uri): Result<Long> = runCatching {
        val output = context.contentResolver.openOutputStream(targetUri)
            ?: throw IllegalStateException("Cannot write destination file")
        var copied = 0L
        source.inputStream().use { src ->
            output.use { dst ->
                val buf = ByteArray(65536)
                while (true) {
                    val n = src.read(buf)
                    if (n <= 0) break
                    dst.write(buf, 0, n)
                    copied += n
                }
                dst.flush()
            }
        }
        copied
    }

    fun formatSize(bytes: Long): String {
        if (bytes < 1024L) return "$bytes B"
        val kb = bytes / 1024.0
        if (kb < 1024.0) return String.format(Locale.US, "%.1f KB", kb)
        val mb = kb / 1024.0
        if (mb < 1024.0) return String.format(Locale.US, "%.1f MB", mb)
        return String.format(Locale.US, "%.2f GB", mb / 1024.0)
    }

    private fun resolveDisplayName(context: Context, uri: Uri): String? {
        runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) return c.getString(idx)
                }
            }
        }
        return uri.lastPathSegment
    }
}

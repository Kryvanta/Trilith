// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.content.ContentProvider
import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import java.io.File
import java.io.FileNotFoundException

/**
 * Minimal zero-AndroidX read-only ContentProvider serving downloaded update APKs from `cacheDir/updates/`.
 */
class UpdateFileProvider : ContentProvider() {

    override fun onCreate(): Boolean = true

    override fun getType(uri: Uri): String = APK_MIME

    override fun query(
        uri: Uri,
        projection: Array<out String>?,
        selection: String?,
        selectionArgs: Array<out String>?,
        sortOrder: String?
    ): Cursor? {
        val file = resolveApk(uri) ?: return null
        val cols = projection ?: arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        val cursor = MatrixCursor(cols, 1)
        val row = Array<Any?>(cols.size) { idx ->
            when (cols[idx]) {
                OpenableColumns.DISPLAY_NAME -> file.name
                OpenableColumns.SIZE -> file.length()
                else -> null
            }
        }
        cursor.addRow(row)
        return cursor
    }

    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        if ("r" !in mode) throw SecurityException("Read-only provider")
        val file = resolveApk(uri) ?: throw FileNotFoundException("Invalid update APK URI: $uri")
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
    }

    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?): Int = 0

    private fun resolveApk(uri: Uri): File? {
        val ctx = context ?: return null
        val name = uri.lastPathSegment?.takeIf {
            it.isNotEmpty() && !it.contains('/') && !it.contains('\\') && it != "." && it != ".." && it.endsWith(".apk")
        } ?: return null
        val baseDir = File(ctx.cacheDir, "updates").canonicalFile
        val target = File(baseDir, name).canonicalFile
        val prefix = baseDir.path.let { if (it.endsWith(File.separator)) it else it + File.separator }
        if (!target.path.startsWith(prefix) || !target.isFile) return null
        return target
    }

    companion object {
        private const val APK_MIME = "application/vnd.android.package-archive"

        fun uriFor(context: Context, file: File): Uri =
            Uri.Builder()
                .scheme("content")
                .authority("${context.packageName}.updates")
                .appendPath(file.name)
                .build()
    }
}

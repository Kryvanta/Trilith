// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class SharedFolderAndConfigTest {
    @get:Rule val temp = TemporaryFolder()

    @Test fun sanitizesUntrustedFilenames() {
        assertEquals("report.pdf", SharedFolder.sanitizeFilename("report.pdf"))
        val traversal = SharedFolder.sanitizeFilename("../../etc/passwd")
        assertFalse(traversal.contains("/"))
        assertFalse(traversal.startsWith("."))
        assertEquals("_.._etc_passwd", traversal)
        assertEquals("_._sub_dir_file.txt", SharedFolder.sanitizeFilename("..\\.\\sub\\dir/file.txt"))
        assertEquals("hidden", SharedFolder.sanitizeFilename("...hidden"))
        assertEquals("file", SharedFolder.sanitizeFilename("..."))
        assertEquals("file", SharedFolder.sanitizeFilename("   "))
        assertEquals("file", SharedFolder.sanitizeFilename(null))
        assertEquals(180, SharedFolder.sanitizeFilename("a".repeat(250)).length)
    }

    @Test fun uniqueFileAppendsCounterWithoutOverwriting() {
        val root = temp.newFolder("shared")
        val first = SharedFolder.uniqueFile(root, "notes.txt")
        first.writeText("one")
        val second = SharedFolder.uniqueFile(root, "notes.txt")
        assertEquals("notes (2).txt", second.name)
        second.writeText("two")
        val third = SharedFolder.uniqueFile(root, "notes.txt")
        assertEquals("notes (3).txt", third.name)
    }

    @Test fun listSkipsHiddenEntriesAndCalculatesBytes() {
        val root = temp.newFolder("shared")
        File(root, ".import-temp.part").writeBytes(ByteArray(100))
        File(root, "folder").mkdirs()
        File(root, "alpha.bin").writeBytes(ByteArray(512))

        val entries = SharedFolder.list(root)
        assertEquals(2, entries.size)
        assertEquals("folder", entries[0].name)
        assertTrue(entries[0].isDir)
        assertEquals("alpha.bin", entries[1].name)
        assertEquals(512L, SharedFolder.totalBytes(root))
    }

    @Test fun deleteEntryRejectsPathsOutsideRoot() {
        val root = temp.newFolder("shared")
        val inside = File(root, "safe.txt").apply { writeText("ok") }
        val outside = temp.newFile("outside.txt").apply { writeText("keep") }

        assertFalse(SharedFolder.deleteEntry(root, root))
        assertFalse(SharedFolder.deleteEntry(root, outside))
        assertTrue(outside.exists())

        assertTrue(SharedFolder.deleteEntry(root, inside))
        assertFalse(inside.exists())
    }

    @Test fun formatSizeDisplaysReadableUnits() {
        assertEquals("0 B", SharedFolder.formatSize(0))
        assertEquals("512 B", SharedFolder.formatSize(512))
        assertEquals("2.0 KB", SharedFolder.formatSize(2048))
        assertEquals("1.5 MB", SharedFolder.formatSize(1572864))
    }

    @Test fun detectsPerformanceProfilesAccurately() {
        assertEquals(MacConfig.PerformanceProfile.ECO, MacConfig.detectProfile(2, 1280, 720, 24))
        assertEquals(MacConfig.PerformanceProfile.BALANCED, MacConfig.detectProfile(2, 1280, 800, 30))
        assertEquals(MacConfig.PerformanceProfile.PERFORMANCE, MacConfig.detectProfile(4, 1440, 900, 60))
        assertNull(MacConfig.detectProfile(4, 1280, 720, 30))
    }

    @Test fun comparesSemanticVersions() {
        assertTrue(AppUpdates.isNewer("0.2.0", "0.1.5"))
        assertTrue(AppUpdates.isNewer("0.10.0", "0.2.0"))
        assertFalse(AppUpdates.isNewer("0.2.0", "0.2.0"))
        assertFalse(AppUpdates.isNewer("0.1.9", "0.2.0"))
    }
}

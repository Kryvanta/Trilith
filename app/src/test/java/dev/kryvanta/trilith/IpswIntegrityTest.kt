package dev.kryvanta.trilith

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.BufferedReader
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStreamReader
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.SocketException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class IpswIntegrityTest {
    @get:Rule val files = TemporaryFolder()

    private fun makeZipBytes(payload: String = "manifest-data"): ByteArray {
        val out = ByteArrayOutputStream()
        ZipOutputStream(out).use { zip ->
            zip.putNextEntry(ZipEntry("BuildManifest.plist"))
            zip.write(payload.toByteArray())
            zip.closeEntry()
        }
        return out.toByteArray()
    }

    private fun writeHttpResponse(
        out: OutputStream,
        status: Int,
        headers: Map<String, String>,
        body: ByteArray,
        writeBytes: Int = body.size,
        afterChunk: (() -> Unit)? = null,
    ) {
        val reason = when (status) {
            200 -> "OK"
            206 -> "Partial Content"
            else -> "Error"
        }
        val sb = StringBuilder("HTTP/1.1 $status $reason\r\n")
        sb.append("Content-Length: ${body.size}\r\n")
        sb.append("Connection: close\r\n")
        for ((k, v) in headers) sb.append("$k: $v\r\n")
        sb.append("\r\n")
        out.write(sb.toString().toByteArray(Charsets.US_ASCII))
        out.write(body, 0, writeBytes)
        out.flush()
        afterChunk?.invoke()
    }

    private fun withServer(
        handler: (Map<String, String>, OutputStream) -> Unit,
        block: (String) -> Unit,
    ) {
        val server = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        val worker = Thread {
            while (!server.isClosed) {
                val sock = try {
                    server.accept()
                } catch (_: SocketException) {
                    break
                }
                sock.use { s ->
                    val reader = BufferedReader(InputStreamReader(s.getInputStream(), Charsets.US_ASCII))
                    val headers = linkedMapOf<String, String>()
                    reader.readLine() // request line
                    while (true) {
                        val line = reader.readLine() ?: break
                        if (line.isEmpty()) break
                        val idx = line.indexOf(':')
                        if (idx > 0) {
                            headers[line.substring(0, idx).trim().lowercase()] = line.substring(idx + 1).trim()
                        }
                    }
                    handler(headers, s.getOutputStream())
                }
            }
        }.apply { isDaemon = true; start() }
        try {
            block("http://127.0.0.1:${server.localPort}/test.ipsw")
        } finally {
            server.close()
            worker.join(2000)
        }
    }

    @Test fun rejectsTruncatedArchive() {
        val complete = files.newFile("complete.ipsw")
        ZipOutputStream(complete.outputStream()).use { zip ->
            zip.putNextEntry(ZipEntry("BuildManifest.plist"))
            zip.write("manifest".toByteArray())
            zip.closeEntry()
        }
        val truncated = files.newFile("truncated.ipsw")
        truncated.writeBytes(complete.readBytes().dropLast(22).toByteArray())

        assertTrue(hasZipDirectory(complete))
        assertFalse(hasZipDirectory(truncated))
    }

    @Test fun acceptsOnlyMatchingResumeResponse() {
        assertTrue(matchesIpswResume("bytes 4-9/10", 4, 10, 6, "\"version-a\"", "\"version-a\""))
        assertFalse(matchesIpswResume("bytes 3-9/10", 4, 10, 7, "\"version-a\"", "\"version-a\""))
        assertFalse(matchesIpswResume("bytes 4-9/11", 4, 10, 6, "\"version-a\"", "\"version-a\""))
        assertFalse(matchesIpswResume("bytes 4-9/10", 4, 10, 5, "\"version-a\"", "\"version-a\""))
        assertFalse(matchesIpswResume("bytes 4-9/10", 4, 10, 6, "\"version-a\"", "\"version-b\""))
        assertFalse(matchesIpswResume(null, 4, 10, 6, "\"version-a\"", "\"version-a\""))
    }

    @Test fun cachedImageNeedsExactLengthAndMatchingDigest() {
        val image = files.newFile("cached.ipsw")
        ZipOutputStream(image.outputStream()).use { zip ->
            zip.putNextEntry(ZipEntry("BuildManifest.plist"))
            zip.write("manifest".toByteArray())
            zip.closeEntry()
        }
        val receipt = files.newFile("cached.ipsw.receipt")
        receipt.writeText("${image.length()}\n${sha256(image)}\n")
        assertTrue(imageMatchesReceipt(image, receipt, checkDigest = true))

        receipt.writeText("${image.length() + 1}\n${sha256(image)}\n")
        assertFalse(imageMatchesReceipt(image, receipt, checkDigest = false))

        receipt.writeText("${image.length()}\n${"0".repeat(64)}\n")
        assertTrue(imageMatchesReceipt(image, receipt, checkDigest = false))
        assertFalse(imageMatchesReceipt(image, receipt, checkDigest = true))
    }

    @Test fun storageEstimateCreditsOnlyResumableParts() {
        val part = files.newFile("cached.ipsw.part")
        val validator = files.newFile("cached.ipsw.part.validator")
        part.writeBytes(ByteArray(4))
        assertEquals(0L, usableIpswPartBytes(part, validator))

        validator.writeText("10\n\"version-a\"")
        assertEquals(4L, usableIpswPartBytes(part, validator))

        validator.writeText("3\n\"version-a\"")
        assertEquals(0L, usableIpswPartBytes(part, validator))

        validator.writeText("4\n\"version-a\"")
        assertEquals(0L, usableIpswPartBytes(part, validator))
    }

    @Test fun controlledHttpFullDownloadCreatesVerifiedReceipt() {
        val body = makeZipBytes("full-download")
        val dir = files.newFolder("full")
        val dest = File(dir, "test.ipsw")
        val part = File(dir, "test.ipsw.part")
        val validator = File(dir, "test.ipsw.part.validator")
        val receipt = File(dir, "test.ipsw.receipt")

        withServer({ _, out ->
            writeHttpResponse(out, 200, mapOf("ETag" to "\"v1\""), body)
        }) { url ->
            downloadIpswWithResume(url, "Test", dest, part, validator, receipt, maxAttempts = 2, retryDelayMs = 0)
        }

        assertTrue(dest.exists())
        assertFalse(part.exists())
        assertFalse(validator.exists())
        assertArrayEquals(body, dest.readBytes())
        assertTrue(imageMatchesReceipt(dest, receipt, checkDigest = true))
    }

    @Test fun controlledHttpResumesPartialDownloadWhenRangeMatches() {
        val body = makeZipBytes("resumed-download-payload")
        val split = body.size / 2
        val dir = files.newFolder("resume")
        val dest = File(dir, "test.ipsw")
        val part = File(dir, "test.ipsw.part").apply { writeBytes(body.copyOfRange(0, split)) }
        val validator = File(dir, "test.ipsw.part.validator").apply { writeText("${body.size}\n\"v1\"") }
        val receipt = File(dir, "test.ipsw.receipt")
        var sawRangeHeader: String? = null
        var sawIfRangeHeader: String? = null

        withServer({ headers, out ->
            sawRangeHeader = headers["range"]
            sawIfRangeHeader = headers["if-range"]
            val tail = body.copyOfRange(split, body.size)
            writeHttpResponse(
                out,
                206,
                mapOf("ETag" to "\"v1\"", "Content-Range" to "bytes $split-${body.size - 1}/${body.size}"),
                tail
            )
        }) { url ->
            downloadIpswWithResume(url, "Test", dest, part, validator, receipt, maxAttempts = 2, retryDelayMs = 0)
        }

        assertEquals("bytes=$split-", sawRangeHeader)
        assertEquals("\"v1\"", sawIfRangeHeader)
        assertArrayEquals(body, dest.readBytes())
        assertTrue(imageMatchesReceipt(dest, receipt, checkDigest = true))
    }

    @Test fun controlledHttpDiscardsPartOnWrongRangeResponse() {
        val body = makeZipBytes("wrong-range-check")
        val split = body.size / 2
        val dir = files.newFolder("wrong-range")
        val dest = File(dir, "test.ipsw")
        val part = File(dir, "test.ipsw.part").apply { writeBytes(body.copyOfRange(0, split)) }
        val validator = File(dir, "test.ipsw.part.validator").apply { writeText("${body.size}\n\"v1\"") }
        val receipt = File(dir, "test.ipsw.receipt")

        withServer({ _, out ->
            val tail = body.copyOfRange(split, body.size)
            writeHttpResponse(
                out,
                206,
                mapOf("ETag" to "\"v1\"", "Content-Range" to "bytes ${split - 1}-${body.size - 1}/${body.size}"),
                tail
            )
        }) { url ->
            try {
                downloadIpswWithResume(url, "Test", dest, part, validator, receipt, maxAttempts = 1, retryDelayMs = 0)
                fail("Expected wrong-range 206 to fail")
            } catch (e: IllegalStateException) {
                assertTrue(e.message!!.contains("different IPSW range"))
            }
        }

        assertFalse(dest.exists())
        assertFalse(part.exists())
        assertFalse(validator.exists())
    }

    @Test fun controlledHttpRestartsCleanlyWhenRemoteObjectChanges() {
        val oldBody = makeZipBytes("old-release")
        val newBody = makeZipBytes("new-release-with-different-length")
        val dir = files.newFolder("changed")
        val dest = File(dir, "test.ipsw")
        val part = File(dir, "test.ipsw.part").apply { writeBytes(oldBody.copyOfRange(0, oldBody.size / 2)) }
        val validator = File(dir, "test.ipsw.part.validator").apply { writeText("${oldBody.size}\n\"v1\"") }
        val receipt = File(dir, "test.ipsw.receipt")

        withServer({ _, out ->
            writeHttpResponse(out, 200, mapOf("ETag" to "\"v2\""), newBody)
        }) { url ->
            downloadIpswWithResume(url, "Test", dest, part, validator, receipt, maxAttempts = 2, retryDelayMs = 0)
        }

        assertArrayEquals(newBody, dest.readBytes())
        assertTrue(imageMatchesReceipt(dest, receipt, checkDigest = true))
    }

    @Test fun controlledHttpDiscardsOversizedPartialAndDownloadsCleanly() {
        val body = makeZipBytes("clean-download")
        val dir = files.newFolder("oversized")
        val dest = File(dir, "test.ipsw")
        val part = File(dir, "test.ipsw.part").apply { writeBytes(ByteArray(body.size + 50)) }
        val validator = File(dir, "test.ipsw.part.validator").apply { writeText("${body.size}\n\"v1\"") }
        val receipt = File(dir, "test.ipsw.receipt")
        val requests = AtomicInteger(0)

        withServer({ headers, out ->
            requests.incrementAndGet()
            assertEquals(null, headers["range"])
            writeHttpResponse(out, 200, mapOf("ETag" to "\"v1\""), body)
        }) { url ->
            downloadIpswWithResume(url, "Test", dest, part, validator, receipt, maxAttempts = 2, retryDelayMs = 0)
        }

        assertEquals(1, requests.get())
        assertArrayEquals(body, dest.readBytes())
        assertTrue(imageMatchesReceipt(dest, receipt, checkDigest = true))
    }

    @Test fun controlledHttpCancellationLeavesRecoverablePart() {
        val body = makeZipBytes("cancel-and-recover-payload")
        val dir = files.newFolder("cancel")
        val dest = File(dir, "test.ipsw")
        val part = File(dir, "test.ipsw.part")
        val validator = File(dir, "test.ipsw.part.validator")
        val receipt = File(dir, "test.ipsw.receipt")
        val cancelled = AtomicBoolean(false)

        withServer({ headers, out ->
            val range = headers["range"]
            if (range == null) {
                writeHttpResponse(out, 200, mapOf("ETag" to "\"v1\""), body, writeBytes = 16)
            } else {
                val start = range.removePrefix("bytes=").removeSuffix("-").toInt()
                val tail = body.copyOfRange(start, body.size)
                writeHttpResponse(
                    out,
                    206,
                    mapOf("ETag" to "\"v1\"", "Content-Range" to "bytes $start-${body.size - 1}/${body.size}"),
                    tail
                )
            }
        }) { url ->
            downloadIpswWithResume(
                url, "Test", dest, part, validator, receipt,
                isCancelled = { cancelled.get() },
                onReceivedBytes = { if (it >= 16L) cancelled.set(true) },
                maxAttempts = 1, retryDelayMs = 0
            )
            assertFalse(dest.exists())
            assertTrue(part.exists())
            assertTrue(usableIpswPartBytes(part, validator) > 0L)

            cancelled.set(false)
            downloadIpswWithResume(url, "Test", dest, part, validator, receipt, maxAttempts = 2, retryDelayMs = 0)
        }

        assertArrayEquals(body, dest.readBytes())
        assertTrue(imageMatchesReceipt(dest, receipt, checkDigest = true))
    }
}

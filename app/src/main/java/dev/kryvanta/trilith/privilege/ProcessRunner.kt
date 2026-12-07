// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith.privilege

import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

internal object ProcessRunner {
    fun run(command: List<String>, timeoutMs: Long, threadPrefix: String): Triple<Int, String, String> = try {
        val process = ProcessBuilder(command).start()
        process.outputStream.close()
        var out = ""
        var err = ""
        val tOut = thread(isDaemon = true, name = "$threadPrefix-out") {
            out = runCatching { process.inputStream.bufferedReader().readText() }.getOrDefault("")
        }
        val tErr = thread(isDaemon = true, name = "$threadPrefix-err") {
            err = runCatching { process.errorStream.bufferedReader().readText() }.getOrDefault("")
        }
        val finished = process.waitFor(timeoutMs, TimeUnit.MILLISECONDS)
        if (!finished) process.destroyForcibly()
        tOut.join(500)
        tErr.join(500)
        if (finished) {
            Triple(process.exitValue(), out.trimEnd(), err.trimEnd())
        } else {
            Triple(-1, out.trimEnd(), "Timed out")
        }
    } catch (e: Exception) {
        Triple(-2, "", e.message ?: "exec failed")
    }
}

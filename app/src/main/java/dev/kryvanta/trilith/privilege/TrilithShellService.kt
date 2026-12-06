// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith.privilege

import kotlin.system.exitProcess

class TrilithShellService : ITrilithShellService.Stub() {
    override fun destroy() {
        exitProcess(0)
    }

    override fun exec(command: String, timeoutMs: Long): String {
        val bounded = timeoutMs.coerceIn(500L, 60_000L)
        val (code, out, err) = ProcessRunner.run(
            listOf("/system/bin/sh", "-c", command),
            bounded,
            "trilith-shizuku",
        )
        return "$code\u0000$out\u0000$err"
    }
}

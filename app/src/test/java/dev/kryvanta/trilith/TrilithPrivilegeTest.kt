// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import dev.kryvanta.trilith.privilege.PrivilegeTier
import dev.kryvanta.trilith.privilege.TrilithPrivilegeManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TrilithPrivilegeTest {

    @Test
    fun resolveTierPrioritizesRootThenShizukuThenNone() {
        assertEquals(PrivilegeTier.ROOT, TrilithPrivilegeManager.resolveTier(rootGranted = true, shizukuGranted = true))
        assertEquals(PrivilegeTier.ROOT, TrilithPrivilegeManager.resolveTier(rootGranted = true, shizukuGranted = false))
        assertEquals(PrivilegeTier.SHIZUKU, TrilithPrivilegeManager.resolveTier(rootGranted = false, shizukuGranted = true))
        assertEquals(PrivilegeTier.NONE, TrilithPrivilegeManager.resolveTier(rootGranted = false, shizukuGranted = false))
    }

    @Test
    fun parsePhantomProtectedHandlesMonitorAndLimit() {
        assertTrue(TrilithPrivilegeManager.parsePhantomProtected("32", "false\n"))
        assertTrue(TrilithPrivilegeManager.parsePhantomProtected("2147483647", "true"))
        assertFalse(TrilithPrivilegeManager.parsePhantomProtected("32", "true"))
    }

    @Test
    fun commandBuildersIncludeExpectedSysctlReniceAndWhitelist() {
        val boost = TrilithPrivilegeManager.buildRootVmBoostCommand(4242)
        assertTrue(boost.contains("vm.max_map_count=524288"))
        assertTrue(boost.contains("renice -n -5 -p 4242"))

        val disable = TrilithPrivilegeManager.buildPhantomAndWhitelistCommand("dev.kryvanta.trilith")
        assertTrue(disable.contains("settings_enable_monitor_phantom_procs false"))
        assertTrue(disable.contains("dumpsys deviceidle whitelist +dev.kryvanta.trilith"))
    }
}

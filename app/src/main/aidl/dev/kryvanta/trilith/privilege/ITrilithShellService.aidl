// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith.privilege;

interface ITrilithShellService {
    void destroy() = 16777114;
    String exec(String command, long timeoutMs) = 1;
}

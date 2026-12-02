/* Trilith: does this phone's CPU have every instruction the engine promises the guest?
 *
 * Copyright (C) 2026 the Trilith contributors.
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * core/sysreg.c reports fixed ID registers (ID_AA64ISAR0/1, PFR0) chosen for Apple M1 and later:
 * "host features are a superset, so copied instructions always exist". The engine copies most guest
 * instructions into translated blocks unchanged, so on a phone that lacks one of these features
 * macOS would take SIGILL in the middle of whatever used it. Until sysreg.c can be told the host's
 * features (an upstream change), the app refuses to start a Mac on such a CPU.
 *
 * Pointer authentication is not checked: the translator turns PAC instructions into strips or no-ops.
 */
#include "cpu_features.h"

#include <stdio.h>
#include <string.h>
#include <sys/auxv.h>

#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif

/* Linux's arm64 HWCAP bits (arch/arm64/include/uapi/asm/hwcap.h). */
enum {
    HC_FP = 1 << 0, HC_ASIMD = 1 << 1, HC_AES = 1 << 3, HC_PMULL = 1 << 4, HC_SHA1 = 1 << 5, HC_SHA2 = 1 << 6,
    HC_CRC32 = 1 << 7, HC_ATOMICS = 1 << 8, HC_FPHP = 1 << 9, HC_ASIMDHP = 1 << 10, HC_ASIMDRDM = 1 << 12,
    HC_JSCVT = 1 << 13, HC_FCMA = 1 << 14, HC_LRCPC = 1 << 15, HC_DCPOP = 1 << 16, HC_SHA3 = 1 << 17,
    HC_ASIMDDP = 1 << 20, HC_SHA512 = 1 << 21, HC_ASIMDFHM = 1 << 23, HC_ILRCPC = 1 << 26, HC_FLAGM = 1 << 27,
    HC_SB = 1 << 29,
};
enum { HC2_FRINT = 1 << 8 };

static const struct {
    int hwcap2;
    unsigned long bit;
    const char *name; /* as /proc/cpuinfo spells it */
    const char *what; /* the ID register field the engine sets */
} needed[] = {
    {0, HC_FP, "fp", "PFR0.FP"},
    {0, HC_ASIMD, "asimd", "PFR0.AdvSIMD"},
    {0, HC_FPHP, "fphp", "PFR0.FP (FP16)"},
    {0, HC_ASIMDHP, "asimdhp", "PFR0.AdvSIMD (FP16)"},
    {0, HC_AES, "aes", "ISAR0.AES"},
    {0, HC_PMULL, "pmull", "ISAR0.AES (PMULL)"},
    {0, HC_SHA1, "sha1", "ISAR0.SHA1"},
    {0, HC_SHA2, "sha2", "ISAR0.SHA2"},
    {0, HC_SHA512, "sha512", "ISAR0.SHA2 (SHA512)"},
    {0, HC_CRC32, "crc32", "ISAR0.CRC32"},
    {0, HC_ATOMICS, "atomics", "ISAR0.Atomic (LSE)"},
    {0, HC_ASIMDRDM, "asimdrdm", "ISAR0.RDM"},
    {0, HC_SHA3, "sha3", "ISAR0.SHA3"},
    {0, HC_ASIMDDP, "asimddp", "ISAR0.DP"},
    {0, HC_ASIMDFHM, "asimdfhm", "ISAR0.FHM"},
    {0, HC_FLAGM, "flagm", "ISAR0.TS (FlagM)"},
    {0, HC_DCPOP, "dcpop", "ISAR1.DPB"},
    {0, HC_JSCVT, "jscvt", "ISAR1.JSCVT"},
    {0, HC_FCMA, "fcma", "ISAR1.FCMA"},
    {0, HC_LRCPC, "lrcpc", "ISAR1.LRCPC"},
    {0, HC_ILRCPC, "ilrcpc", "ISAR1.LRCPC (LRCPC2)"},
    {1, HC2_FRINT, "frint", "ISAR1.FRINTTS"},
    {0, HC_SB, "sb", "ISAR1.SB"},
};

int trilith_cpu_missing(char *out, size_t cap) {
    unsigned long hw = getauxval(AT_HWCAP), hw2 = getauxval(AT_HWCAP2);
    int missing = 0;
    size_t len = 0;
    if (out && cap) out[0] = 0;
    for (size_t i = 0; i < sizeof needed / sizeof needed[0]; i++) {
        unsigned long have = needed[i].hwcap2 ? hw2 : hw;
        if (have & needed[i].bit) continue;
        missing++;
        if (out && len < cap) {
            int n = snprintf(out + len, cap - len, "%s%s (%s)", len ? ", " : "", needed[i].name, needed[i].what);
            if (n > 0) len += (size_t)n < cap - len ? (size_t)n : cap - len - 1;
        }
    }
    return missing;
}

int trilith_cpu_checked(void) {
    return (int)(sizeof needed / sizeof needed[0]);
}

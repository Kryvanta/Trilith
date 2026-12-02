#!/bin/bash
# Trilith: fetch the boot ROM from Apple as the engine does (ios/the engine/BootROM.swift): one ranged
# request for the block of macOS 14.6.1's restore image that holds AVPBooter.vmapple2.bin, unpacked
# and checked against the engine's SHA-256. The ROM is Apple's: keep it on your own devices (not in git).
# Usage: tools/fetch_boot_rom.sh OUTDIR        (macOS; writes OUTDIR/AVPBooter.vmapple2.bin)
# Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail
OUT=${1:?usage: $0 OUTDIR}
URL=https://updates.cdn-apple.com/2024SummerFCS/fullrestores/062-52859/932E0A8F-6644-4759-82DA-F8FA8DEA806A/UniversalMac_14.6.1_23G93_Restore.ipsw
OFF=5349700747 LEN=859848 SHA=fd4973e42e609751830df6f3dd2d2b2ad2309fe38f0ca0f5aba02dcbefe45f91
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
clang -O2 -o "$WORK/unpack" "$HERE/unpack_boot_rom.c" -lcompression
curl -fsS -r "$OFF-$((OFF + LEN - 1))" -o "$WORK/block" "$URL"
[ "$(stat -f %z "$WORK/block")" = "$LEN" ] || { echo "the download is not $LEN bytes" >&2; exit 1; }
"$WORK/unpack" "$WORK/block" "$WORK/rom"
[ "$(shasum -a 256 "$WORK/rom" | cut -d' ' -f1)" = "$SHA" ] || { echo "the ROM's SHA-256 is not the engine's" >&2; exit 1; }
mv "$WORK/rom" "$OUT/AVPBooter.vmapple2.bin"
echo "$OUT/AVPBooter.vmapple2.bin: genuine (SHA-256 $SHA)"

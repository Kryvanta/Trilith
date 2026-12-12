#!/bin/bash
# Trilith: build the experimental GPU's parts for Android arm64-v8a from pinned sources (docs/experimental-gpu.md):
# reims-vgpu's library and compile helper, Mesa's Turnip, iDroid's Vulkan shim with libadrenotools' hooks, and
# Ambrosia's firmware with a configuration bundle holding reims-vgpu's kexts. Builds on a Mac with the Android
# NDK, rustup and Homebrew's bison and flex. The output is what -Preims=<out> packs into the APK.
#
# Copyright (C) 2026 the Trilith contributors.
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SDK=${ANDROID_HOME:-$HOME/Library/Android/sdk}
NDK=${ANDROID_NDK:-$SDK/ndk/29.0.14206865}
NDK_BIN=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin
WORK=${1:-"$ROOT/scratch/reims-build"}
OUT=${2:-"$ROOT/scratch/reims"}

# iDroid pins reims-vgpu, metal2vulkan, libadrenotools and Mesa (gpu/sources.lock) and patches the first two
# (gpu/patches); its scripts/gpu-sources.sh fetches them so. Ambrosia is not among them.
IDROID=https://github.com/tiann/iDroid@45a3a39c5606
AMBROSIA=https://github.com/steelbrain/ambrosia@1b924d95f077b6e84f300f40fe1dbd1788772f69
# Without keepsyms=1, Graft cannot find _IOLog in the kernel's symbols and refuses ("anchor symbol missing").
BOOT_ARGS="serial=3 -v keepsyms=1"

fetch() { # fetch <dir> <url@rev>
  local dir=$WORK/src/$1 url=${2%@*} rev=${2##*@}
  [ -d "$dir/.git" ] || git clone -q "$url" "$dir"
  git -C "$dir" fetch -q origin
  git -C "$dir" checkout -q --force "$(git -C "$dir" rev-parse "$rev^{commit}")"
  git -C "$dir" submodule update -q --init --recursive
}

mkdir -p "$WORK/src"
export PATH=/opt/homebrew/opt/bison/bin:/opt/homebrew/opt/flex/bin:$HOME/.cargo/bin:$PATH

echo "==> [1/6] Sources"
fetch idroid "$IDROID"
fetch ambrosia "$AMBROSIA"
git -C "$WORK/src/reims-vgpu" checkout -q -- . 2>/dev/null || true # drop our patch before iDroid checks its series
IDROID_GPU_SRC=$WORK/src bash "$WORK/src/idroid/scripts/gpu-sources.sh"
git -C "$WORK/src/reims-vgpu" apply "$ROOT/tools/reims/reims-vgpu-helper-path.patch"

echo "==> [2/6] Turnip (Mesa's Vulkan driver for Adreno, KGSL)"
[ -x "$WORK/venv/bin/meson" ] || { python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" -q install meson mako pyyaml packaging; }
mkdir -p "$WORK/no-pkgconfig"
cat > "$WORK/cross.txt" <<EOF
[binaries]
ar = '$NDK_BIN/llvm-ar'
c = ['$NDK_BIN/aarch64-linux-android33-clang']
cpp = ['$NDK_BIN/aarch64-linux-android33-clang++', '-fno-exceptions', '-fno-unwind-tables', '-fno-asynchronous-unwind-tables', '--start-no-unused-arguments', '-static-libstdc++', '--end-no-unused-arguments']
c_ld = '$NDK_BIN/ld.lld'
cpp_ld = '$NDK_BIN/ld.lld'
strip = '$NDK_BIN/llvm-strip'
pkg-config = ['env', 'PKG_CONFIG_LIBDIR=$WORK/no-pkgconfig', 'pkg-config']

[host_machine]
system = 'android'
cpu_family = 'aarch64'
cpu = 'armv8'
endian = 'little'
EOF
(
  export PATH=$WORK/venv/bin:$PATH
  [ -f "$WORK/mesa-build/build.ninja" ] || meson setup "$WORK/mesa-build" "$WORK/src/mesa" --cross-file "$WORK/cross.txt" \
    -Dbuildtype=release -Db_ndebug=true -Dplatforms=android -Dplatform-sdk-version=33 -Dandroid-stub=true \
    -Dandroid-libbacktrace=disabled -Dgallium-drivers= -Dvideo-codecs= -Dvulkan-drivers=freedreno -Dfreedreno-kmds=kgsl \
    -Degl=disabled -Dzstd=disabled -Dandroid-strict=false
  ninja -C "$WORK/mesa-build" src/freedreno/vulkan/libvulkan_freedreno.so
)

echo "==> [3/6] libadrenotools' hooks and iDroid's Vulkan shim"
A=$WORK/adrenotools
cmake -S "$WORK/src/libadrenotools" -B "$A" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 >/dev/null
ninja -C "$A" >/dev/null
SHIM=$WORK/src/idroid/gpu/host
"$NDK_BIN/aarch64-linux-android33-clang" -std=c11 -O2 -Wall -Wextra -Werror -fPIC -I "$WORK/src/libadrenotools/include" \
  -c "$SHIM/vulkan_shim.c" -o "$A/vulkan_shim.o"
"$NDK_BIN/aarch64-linux-android33-clang++" -shared -o "$A/libidroid_vulkan.so" "$A/vulkan_shim.o" -Wl,-soname,libvulkan.so.1 \
  -Wl,--version-script,"$SHIM/vulkan_shim.map" -Wl,--exclude-libs,ALL "$A/libadrenotools.a" \
  "$A/lib/linkernsbypass/liblinkernsbypass.a" -landroid -ldl -llog -static-libstdc++

echo "==> [4/6] reims-vgpu's library and compile helper"
rustup target add aarch64-linux-android >/dev/null
(
  cd "$WORK/src/reims-vgpu"
  export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NDK_BIN/aarch64-linux-android33-clang
  export CC_aarch64_linux_android=$NDK_BIN/aarch64-linux-android33-clang
  export CXX_aarch64_linux_android=$NDK_BIN/aarch64-linux-android33-clang++
  export AR_aarch64_linux_android=$NDK_BIN/llvm-ar
  export RVG_COMMITTED_METALLIBS=1
  cargo rustc --release --target aarch64-linux-android -p reims-vgpu-c --lib --crate-type cdylib --no-default-features \
    --features vulkan -- -C link-arg=-Wl,-soname,libreims_vgpu.so
  cargo build --release --target aarch64-linux-android -p reims-vgpu-c -p reims-vgpu-vulkan --no-default-features \
    --features reims-vgpu-c/vulkan --bin reims-vgpu-compile
)

echo "==> [5/6] Ambrosia's firmware and the configuration bundle"
make -C "$WORK/src/ambrosia" image
FW=$WORK/src/reims-vgpu/firmware/ambrosia
KEXTS=$WORK/src/reims-vgpu/guest/prebuilt-arm64e
make -C "$FW" config-bundle CC="$NDK_BIN/clang" LD="$NDK_BIN/ld.lld" GRAFT="$KEXTS/Graft-arm64e.kext" \
  REIMS_GRAPHICS="$KEXTS/ReimsGraphics.kext" RGFXGATE="$KEXTS/RgfxGate.kext"
python3 - "$FW/build/config/config.plist" "$BOOT_ARGS" <<'EOF'
import plistlib, sys
with open(sys.argv[1], "rb") as f: p = plistlib.load(f)
p["BootArgs"] = sys.argv[2]
with open(sys.argv[1], "wb") as f: plistlib.dump(p, f)
EOF

echo "==> [6/6] Output in $OUT"
J=$OUT/jni/arm64-v8a
rm -rf "$OUT/jni" "$OUT/assets"
mkdir -p "$J" "$OUT/assets/ambrosia" "$OUT/assets/licenses"
R=$WORK/src/reims-vgpu/target/aarch64-linux-android/release
"$NDK_BIN/llvm-strip" -o "$J/libreims_vgpu.so" "$R/libreims_vgpu_c.so"
"$NDK_BIN/llvm-strip" -o "$J/libreims_vgpu_compile.so" "$R/reims-vgpu-compile" # a library's name, so the APK carries it
"$NDK_BIN/llvm-strip" -o "$J/libvulkan_freedreno.so" "$WORK/mesa-build/src/freedreno/vulkan/libvulkan_freedreno.so"
"$NDK_BIN/llvm-strip" -o "$J/libidroid_vulkan.so" "$A/libidroid_vulkan.so"
for hook in main_hook hook_impl file_redirect_hook gsl_alloc_hook; do
  "$NDK_BIN/llvm-strip" -o "$J/lib$hook.so" "$A/src/hook/lib$hook.so"
done
cp "$WORK/src/ambrosia/target/ambrosia.bin" "$OUT/assets/ambrosia/Ambrosia.bin"
# Ambrosia reads the newc cpio with config.plist first.
(cd "$FW/build/config" && { echo config.plist; echo Drivers/ReimsGraphics.elf; find Kexts -type f | LC_ALL=C sort; } |
  cpio -o -H newc 2>/dev/null) > "$OUT/assets/ambrosia/Ambrosia.cpio"
L=$OUT/assets/licenses
cp "$WORK/src/reims-vgpu/LICENSE" "$L/reims-vgpu.LICENSE"
cp "$WORK/src/reims-vgpu/LICENSES/"*.txt "$L/"
cp "$WORK/src/ambrosia/LICENSE" "$L/ambrosia.LICENSE"
cp "$WORK/src/libadrenotools/LICENSE" "$L/libadrenotools.LICENSE"
cp "$WORK/src/mesa/licenses/MIT" "$L/mesa-turnip.MIT"
cp "$WORK/src/idroid/LICENSE" "$L/idroid.LICENSE"
ls -l "$J" "$OUT/assets/ambrosia"

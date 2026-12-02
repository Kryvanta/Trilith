#!/bin/bash
# Trilith: cross-compile minimal open-source LLVM 23.1.6 (SPIR-V target only) + NDK SPIRV-Tools
# static libraries for Android arm64-v8a (API 29), used to link libair2spv.so for on-device
# Metal AIR -> Vulkan 1.3 SPIR-V compilation.
#
# Copyright (C) 2026 the Trilith contributors.
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SDK=${ANDROID_HOME:-$HOME/Library/Android/sdk}
NDK=${ANDROID_NDK:-$SDK/ndk/29.0.14206865}
CMAKE=${CMAKE_BIN:-$SDK/cmake/3.22.1/bin/cmake}
NINJA=${NINJA_BIN:-$SDK/cmake/3.22.1/bin/ninja}
JOBS=$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)

WORK=${1:-"$ROOT/scratch/llvm-spirv-build"}
OUT=${2:-"$ROOT/scratch/llvm-spirv-android"}
LLVM_VER=23.1.6

mkdir -p "$WORK" "$OUT/lib" "$OUT/include"

echo "==> [1/4] Building NDK SPIRV-Tools + SPIRV-Tools-opt for arm64-v8a..."
if [ ! -f "$OUT/lib/libSPIRV-Tools-opt.a" ]; then
  mkdir -p "$WORK/spvtools-proj/jni"
  cat > "$WORK/spvtools-proj/jni/Application.mk" <<'EOF'
APP_ABI := arm64-v8a
APP_PLATFORM := android-29
APP_STL := c++_static
APP_OPTIM := release
APP_CPPFLAGS := -Oz -ffunction-sections -fdata-sections -fvisibility=hidden
EOF

  "$NDK/ndk-build" \
    NDK_PROJECT_PATH="$WORK/spvtools-proj" \
    NDK_APPLICATION_MK="$WORK/spvtools-proj/jni/Application.mk" \
    APP_BUILD_SCRIPT="$NDK/sources/third_party/shaderc/third_party/spirv-tools/Android.mk" \
    NDK_OUT="$WORK/spvtools-obj" \
    NDK_LIBS_OUT="$WORK/spvtools-libs" \
    -j"$JOBS" SPIRV-Tools SPIRV-Tools-opt

  cp "$WORK/spvtools-obj/local/arm64-v8a/libSPIRV-Tools.a" "$OUT/lib/"
  cp "$WORK/spvtools-obj/local/arm64-v8a/libSPIRV-Tools-opt.a" "$OUT/lib/"
  cp -R "$NDK/sources/third_party/shaderc/third_party/spirv-tools/include/spirv-tools" "$OUT/include/"
fi

echo "==> [2/4] Fetching open-source llvm-project $LLVM_VER (sparse: llvm + cmake + third-party + libc)..."
if [ ! -f "$WORK/llvm-project/llvm/CMakeLists.txt" ]; then
  rm -rf "$WORK/llvm-project"
  git clone --depth 1 --branch "llvmorg-$LLVM_VER" --filter=blob:none --sparse \
    https://github.com/llvm/llvm-project.git "$WORK/llvm-project"
fi
git -C "$WORK/llvm-project" sparse-checkout set llvm cmake third-party libc

HOST_TBLGEN=""
HOST_MIN_TBLGEN=""
if command -v brew >/dev/null 2>&1 && [ -x "$(brew --prefix llvm)/bin/llvm-tblgen" ]; then
  HOST_TBLGEN="$(brew --prefix llvm)/bin/llvm-tblgen"
fi
if [ -z "$HOST_TBLGEN" ] || [ ! -x "$WORK/host-tblgen/bin/llvm-min-tblgen" ]; then
  echo "==> [2b/4] Building host llvm-min-tblgen (and llvm-tblgen if needed)..."
  TBLGEN_TARGETS="llvm-min-tblgen"
  [ -n "$HOST_TBLGEN" ] || TBLGEN_TARGETS="llvm-min-tblgen llvm-tblgen"
  "$CMAKE" -S "$WORK/llvm-project/llvm" -B "$WORK/host-tblgen" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_TARGETS_TO_BUILD="SPIRV" \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_TERMINFO=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF
  "$CMAKE" --build "$WORK/host-tblgen" --target $TBLGEN_TARGETS -j"$JOBS"
  HOST_MIN_TBLGEN="$WORK/host-tblgen/bin/llvm-min-tblgen"
  [ -n "$HOST_TBLGEN" ] || HOST_TBLGEN="$WORK/host-tblgen/bin/llvm-tblgen"
fi

echo "==> [3/4] Cross-compiling LLVM $LLVM_VER SPIR-V static libraries for Android arm64-v8a..."
"$CMAKE" -S "$WORK/llvm-project/llvm" -B "$WORK/llvm-android" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-29 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DLLVM_TABLEGEN="$HOST_TBLGEN" \
  -DLLVM_HEADERS_TABLEGEN="$HOST_MIN_TBLGEN" \
  -DLLVM_DEFAULT_TARGET_TRIPLE="spirv64-unknown-unknown" \
  -DLLVM_TARGETS_TO_BUILD="SPIRV" \
  -DLLVM_ENABLE_ASSERTIONS=OFF \
  -DLLVM_ENABLE_EH=OFF \
  -DLLVM_ENABLE_RTTI=OFF \
  -DLLVM_ENABLE_ZLIB=OFF \
  -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_ENABLE_LIBXML2=OFF \
  -DLLVM_ENABLE_TERMINFO=OFF \
  -DLLVM_ENABLE_BACKTRACES=OFF \
  -DLLVM_ENABLE_CRASH_OVERRIDES=OFF \
  -DLLVM_ENABLE_PIC=ON \
  -DLLVM_INCLUDE_TOOLS=OFF \
  -DLLVM_INCLUDE_UTILS=OFF \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_DOCS=OFF \
  -DCMAKE_C_FLAGS="-Oz -ffunction-sections -fdata-sections -fvisibility=hidden" \
  -DCMAKE_CXX_FLAGS="-Oz -ffunction-sections -fdata-sections -fvisibility=hidden -fvisibility-inlines-hidden"

LLVM_LIBS=(
  LLVMSPIRVCodeGen LLVMSPIRVDesc LLVMSPIRVInfo LLVMSPIRVAnalysis
  LLVMAsmPrinter LLVMPasses LLVMIRPrinter LLVMHipStdPar LLVMCoroutines
  LLVMGlobalISel LLVMSelectionDAG LLVMCodeGen LLVMTarget LLVMObjCARCOpts
  LLVMCodeGenTypes LLVMCGData LLVMCFGuard LLVMipo LLVMInstrumentation
  LLVMVectorize LLVMSandboxIR LLVMLinker LLVMFrontendOpenMP LLVMFrontendDirective
  LLVMFrontendAtomic LLVMFrontendOffloading LLVMObjectYAML LLVMBitWriter
  LLVMScalarOpts LLVMInstCombine LLVMAggressiveInstCombine LLVMTransformUtils
  LLVMAnalysis LLVMProfileData LLVMSymbolize LLVMDebugInfoBTF LLVMDebugInfoPDB
  LLVMDebugInfoMSF LLVMDebugInfoCodeView LLVMDebugInfoGSYM LLVMDebugInfoDWARF
  LLVMObject LLVMTextAPI LLVMMCParser LLVMMC LLVMDebugInfoDWARFLowLevel
  LLVMFrontendHLSL LLVMIRReader LLVMAsmParser LLVMBitReader LLVMCore
  LLVMRemarks LLVMBitstreamReader LLVMBinaryFormat LLVMTargetParser
  LLVMSupport LLVMDemangle
)

"$CMAKE" --build "$WORK/llvm-android" --target "${LLVM_LIBS[@]}" -j"$JOBS"

echo "==> [4/4] Packaging SDK into $OUT..."
cp "$WORK/llvm-android/lib/"libLLVM*.a "$OUT/lib/"
STRIP_BIN=$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip | head -n 1)
"$STRIP_BIN" --strip-debug "$OUT/lib/"*.a
rsync -a "$WORK/llvm-project/llvm/include/llvm" "$WORK/llvm-project/llvm/include/llvm-c" "$OUT/include/"
rsync -a "$WORK/llvm-android/include/llvm" "$OUT/include/"
[ -d "$WORK/llvm-android/include/llvm-c" ] && rsync -a "$WORK/llvm-android/include/llvm-c" "$OUT/include/" || true

TARBALL="$ROOT/scratch/llvm-spirv-ndk29-arm64.tar.gz"
tar -czf "$TARBALL" -C "$OUT" include lib
ls -lh "$TARBALL"
echo "Done: $TARBALL"

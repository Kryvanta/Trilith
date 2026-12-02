# Trilith: the engine as libtrilith.so + on-device Metal AIR->SPIR-V compiler as libair2spv.so.
# Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later
#
# The engine itself is in trilith_engine.cmake.
cmake_minimum_required(VERSION 3.22.1)
project(trilith_android C CXX ASM)

if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
  message(FATAL_ERROR "the engine's JIT translates arm64 to arm64: arm64-v8a only")
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/trilith_engine.cmake)

file(GLOB LZFSE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/lzfse/*.c)
add_library(trilith SHARED trilith_jni.c bootrom.c ${LZFSE_SRC})
# Guest pages are 16 KB; keep the library loadable on 16 KB-page Android devices too.
# -Bsymbolic: calls inside the library bind to its own functions, directly. Without it, host/enter.S's
# `bl hv_tlb_refill` (and the other helpers translated code reaches) goes through the PLT, whose stub
# uses x16/x17 as scratch: those hold the guest's registers there, and macOS panics at once. A static
# executable, like the engine's iOS app, never has the PLT in that path.
target_link_options(trilith PRIVATE -Wl,-z,max-page-size=16384 -Wl,-Bsymbolic)
target_link_libraries(trilith PRIVATE trilith_restore log jnigraphics android nativewindow)

# On-device Metal (.metallib) -> Vulkan 1.3 SPIR-V compiler (built when the open-source LLVM SPIR-V
# + SPIRV-Tools static SDK is present at scratch/llvm-spirv-android).
set(TRILITH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")
if(NOT DEFINED LLVM_SPIRV_SDK)
  set(LLVM_SPIRV_SDK "${TRILITH_ROOT}/scratch/llvm-spirv-android")
endif()
if(EXISTS "${LLVM_SPIRV_SDK}/lib/libLLVMSPIRVCodeGen.a")
  message(STATUS "Building libair2spv.so with LLVM SPIR-V SDK at ${LLVM_SPIRV_SDK}")
  add_library(air2spv SHARED "${TRILITH_ROOT}/gpu/air2spv/air2spv_lib.cpp")
  target_include_directories(air2spv PRIVATE
    "${TRILITH_ROOT}/gpu/air2spv"
    "${LLVM_SPIRV_SDK}/include"
  )
  target_compile_options(air2spv PRIVATE
    -std=c++17 -Oz -fno-exceptions -fno-rtti
    -ffunction-sections -fdata-sections -fvisibility=hidden -fvisibility-inlines-hidden
    -Wno-deprecated-declarations
  )
  file(GLOB LLVM_SPIRV_ARCHIVES "${LLVM_SPIRV_SDK}/lib/libLLVM*.a")
  target_link_options(air2spv PRIVATE
    -Wl,-z,max-page-size=16384
    -Wl,--gc-sections
    -Wl,--exclude-libs,ALL
  )
  target_link_libraries(air2spv PRIVATE
    -Wl,--start-group
    ${LLVM_SPIRV_ARCHIVES}
    "${LLVM_SPIRV_SDK}/lib/libSPIRV-Tools-opt.a"
    "${LLVM_SPIRV_SDK}/lib/libSPIRV-Tools.a"
    -Wl,--end-group
    log m dl
  )
else()
  message(WARNING "LLVM SPIR-V SDK not found at ${LLVM_SPIRV_SDK}; libair2spv.so will not be bundled")
endif()

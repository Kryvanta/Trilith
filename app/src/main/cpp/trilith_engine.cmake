# Trilith: the engine as a static library (trilith_engine), linked into libtrilith.so.
# Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later
#
# Darwin APIs missing on Linux/Bionic are provided by compat/ and android/.
set(TRILITH_CPP_DIR ${CMAKE_CURRENT_LIST_DIR})
set(ENGINE ${TRILITH_CPP_DIR}/../../../../engine)
get_filename_component(ENGINE ${ENGINE} ABSOLUTE)
if(NOT EXISTS ${ENGINE}/core/translate.c)
  message(FATAL_ERROR "engine sources are missing at ${ENGINE}")
endif()
set(COMPAT ${TRILITH_CPP_DIR}/compat)
set(PORT ${TRILITH_CPP_DIR}/android)

# Engine core (translator, MMU, exceptions, sysregs), virtual devices, disk, and snapshot/share host code.
file(GLOB ENGINE_CORE ${ENGINE}/core/*.c)
set(ENGINE_DEVICES
  ${ENGINE}/devices/aes.c ${ENGINE}/devices/bdif.c ${ENGINE}/devices/cfg.c ${ENGINE}/devices/gicv3.c
  ${ENGINE}/devices/metallib.c ${ENGINE}/devices/pcie.c ${ENGINE}/devices/pl011.c ${ENGINE}/devices/pl031.c
  ${ENGINE}/devices/pl061.c ${ENGINE}/devices/pvg_lite.c ${ENGINE}/devices/reims_gfx.c ${ENGINE}/devices/timer.c ${ENGINE}/devices/virtio.c
  ${ENGINE}/devices/virtio_balloon.c ${ENGINE}/devices/virtio_blk.c ${ENGINE}/devices/virtio_input.c
  ${ENGINE}/devices/virtio_net.c ${ENGINE}/devices/virtio_snd.c ${ENGINE}/devices/virtio_usb.c
  ${ENGINE}/devices/vmapple.c ${ENGINE}/devices/xhci.c)
set(ENGINE_HOST ${ENGINE}/host/disk.c ${ENGINE}/host/dt_fixup.c ${ENGINE}/host/hvsparse.c ${ENGINE}/host/usb_host.c
  ${ENGINE}/host/share.c
  ${ENGINE}/host/snapshot.c                    # instant resume (compression.h on zlib, GCD on pthreads)
  ${ENGINE}/native/trilith-vm.c)               # C VM control API
# host/vm.c reads Darwin's signal context for crash reports; darwin2linux.pl adapts it for Linux.
set(VM_LINUX ${CMAKE_CURRENT_BINARY_DIR}/trilith_gen/vm_linux.c)
add_custom_command(OUTPUT ${VM_LINUX}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/trilith_gen
  COMMAND perl ${TRILITH_CPP_DIR}/android/darwin2linux.pl ${ENGINE}/host/vm.c ${VM_LINUX}
  DEPENDS ${ENGINE}/host/vm.c ${TRILITH_CPP_DIR}/android/darwin2linux.pl)
list(APPEND ENGINE_HOST ${VM_LINUX})
set(PORT_SRC
  ${COMPAT}/trilith_compat.c
  ${COMPAT}/blocks_runtime.c     # clang blocks for GCD calls
  ${COMPAT}/dispatch_shim.c      # GCD on pthreads
  ${COMPAT}/compression_shim.c   # libcompression on zlib
  ${PORT}/trilith_jit.c          # trilith-jit.h on memfd
  ${PORT}/android_net.c          # user-mode NAT + DNS for virtio-net
  ${PORT}/host_stubs.c           # Android audio and clipboard bridge
  ${PORT}/jit_region_android.c   # JIT region on Android memfd
  ${PORT}/pvg_record.c           # GPU command recorder (TRILITH_PVG_RECORD)
  ${PORT}/mtl_descriptor.c       # Serialized pipeline, sampler, depth/stencil states
  ${PORT}/pvg_vulkan.c           # Vulkan 1.3 GPU replay backend
  ${PORT}/cpu_features.c         # Host CPU feature check against sysreg requirements
  ${PORT}/enter_elf.S)           # host/enter.S with ELF symbol names

# Mbed TLS: CommonCrypto's AES and SHA-256 (aes.c, metallib.c), and TLS for the installer.
set(MBEDTLS ${ENGINE}/third_party/mbedtls)
# The whole library: the installer's HTTPS (android/curl_android.c) uses its TLS.
file(GLOB MBEDTLS_SRC ${MBEDTLS}/library/*.c)
add_library(trilith_mbedtls STATIC ${MBEDTLS_SRC})
target_include_directories(trilith_mbedtls PRIVATE ${MBEDTLS}/library)
target_include_directories(trilith_mbedtls PUBLIC ${MBEDTLS}/include)
target_compile_options(trilith_mbedtls PRIVATE -O2 -w)

add_library(trilith_engine STATIC ${ENGINE_CORE} ${ENGINE_DEVICES} ${ENGINE_HOST} ${PORT_SRC})
set_target_properties(trilith_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(trilith_engine PUBLIC ${COMPAT} ${PORT} ${ENGINE}/core ${ENGINE}/host ${ENGINE}/devices ${ENGINE}/native)
target_compile_definitions(trilith_engine PUBLIC _GNU_SOURCE)
target_compile_options(trilith_engine PUBLIC
  $<$<COMPILE_LANGUAGE:C>:-std=c11 -fblocks -O3 -march=armv8-a -g -Wall -Wextra -include ${COMPAT}/trilith_force.h>
  $<$<COMPILE_LANGUAGE:ASM>:-I${ENGINE}/host>)
# As the engine's Makefile: the MMU's refill runs with the guest's SIMD registers live.
set_source_files_properties(${ENGINE}/core/mmu.c TARGET_DIRECTORY trilith_engine PROPERTIES COMPILE_OPTIONS -mgeneral-regs-only)
target_link_libraries(trilith_engine PUBLIC trilith_mbedtls z vulkan android)

# The installer (trilith_restore): what trilith-vm.c's trilith_vm_install links against.
include(${TRILITH_CPP_DIR}/restore.cmake)

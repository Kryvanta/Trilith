# Trilith: the macOS installer's libraries (the engine's tools/build_ios_restore.sh, as CMake):
# libplist, libimobiledevice-glue, libusbmuxd, libimobiledevice, libtatsu, libirecovery, usbmuxd and
# idevicerestore from the engine's third_party (upstream sources), Mbed TLS, libzip, and the engine's libusb
# stand-in and install driver. HTTPS for the restore comes from android/curl_android.c.
# Copyright (C) 2026 the Trilith contributors. SPDX-License-Identifier: AGPL-3.0-or-later
set(TP ${ENGINE}/third_party)
set(RESTORE_INCLUDES
  ${TRILITH_CPP_DIR}/restore_config ${TP} ${TP}/libusb-1.0 ${TP}/curl_include
  ${TP}/libplist/include ${TP}/libimobiledevice-glue/include ${TP}/libusbmuxd/include
  ${TP}/libimobiledevice/include ${TP}/libimobiledevice ${TP}/libtatsu/include ${TP}/libirecovery/include
  ${TP}/libzip/lib ${CMAKE_CURRENT_BINARY_DIR}/libzip ${TP}/mbedtls/include)

# libzip: its own CMake, zlib from the NDK, no crypto or other codecs.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(opt ENABLE_COMMONCRYPTO ENABLE_GNUTLS ENABLE_MBEDTLS ENABLE_OPENSSL ENABLE_WINDOWS_CRYPTO ENABLE_BZIP2
            ENABLE_LZMA ENABLE_ZSTD BUILD_TOOLS BUILD_REGRESS BUILD_OSSFUZZ BUILD_EXAMPLES BUILD_DOC LIBZIP_DO_INSTALL)
  set(${opt} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(${TP}/libzip ${CMAKE_CURRENT_BINARY_DIR}/libzip EXCLUDE_FROM_ALL)

function(restore_lib name)
  cmake_parse_arguments(A "" "" "DEFS;INCS;SRCS" ${ARGN})
  add_library(${name} STATIC ${A_SRCS})
  target_include_directories(${name} PRIVATE ${A_INCS} ${RESTORE_INCLUDES})
  target_compile_definitions(${name} PRIVATE HAVE_CONFIG_H _GNU_SOURCE ${A_DEFS})
  target_compile_options(${name} PRIVATE -O2 -w)
endfunction()

file(GLOB R_PLIST ${TP}/libplist/src/*.c ${TP}/libplist/libcnary/*.c)
file(GLOB R_GLUE ${TP}/libimobiledevice-glue/src/*.c)
file(GLOB R_USBMUXDC ${TP}/libusbmuxd/src/*.c)
file(GLOB R_IMD ${TP}/libimobiledevice/src/*.c ${TP}/libimobiledevice/common/*.c)
file(GLOB R_TATSU ${TP}/libtatsu/src/*.c)
file(GLOB R_MUXD ${TP}/usbmuxd/src/*.c)
file(GLOB R_IDR ${TP}/idevicerestore/src/*.c)

restore_lib(r_plist INCS ${TP}/libplist/libcnary/include ${TP}/libplist/src DEFS PACKAGE_VERSION="2.8.0-trilith" SRCS ${R_PLIST})
restore_lib(r_glue INCS ${TP}/libimobiledevice-glue/src DEFS PACKAGE_VERSION="1.3.3-trilith" SRCS ${R_GLUE})
restore_lib(r_usbmuxdc INCS ${TP}/libusbmuxd/src DEFS PACKAGE_VERSION="2.1.1-trilith" PACKAGE_STRING="libusbmuxd" SRCS ${R_USBMUXDC})
restore_lib(r_imd INCS ${TP}/libimobiledevice/src ${TP}/libimobiledevice/common
  DEFS HAVE_MBEDTLS PACKAGE_VERSION="1.4.0-trilith" PACKAGE_STRING="libimobiledevice" SRCS ${R_IMD})
restore_lib(r_tatsu INCS ${TP}/libtatsu/src DEFS PACKAGE_VERSION="1.0.5-trilith" SRCS ${R_TATSU})
restore_lib(r_irecv INCS ${TP}/libirecovery/src DEFS PACKAGE_VERSION="1.3.1-trilith" SRCS ${TP}/libirecovery/src/libirecovery.c)
restore_lib(r_muxd INCS ${TP}/usbmuxd/src DEFS PACKAGE_NAME="usbmuxd" PACKAGE_VERSION="1.1.1-trilith" main=usbmuxd_main log_level=usbmuxd_log_level
  SRCS ${R_MUXD})
restore_lib(r_idr INCS ${TP}/idevicerestore/src DEFS IDEVICERESTORE_NOMAIN PACKAGE_NAME="idevicerestore" PACKAGE_VERSION="1.0.0-trilith"
  SRCS ${R_IDR})
add_dependencies(r_idr zip)

# The engine's install driver and libusb stand-in, built like the engine.
add_library(trilith_restore STATIC ${ENGINE}/host/install.c ${ENGINE}/host/libusb_shim.c ${TRILITH_CPP_DIR}/android/curl_android.c)
target_include_directories(trilith_restore PRIVATE ${RESTORE_INCLUDES})
target_compile_definitions(trilith_restore PRIVATE HAVE_CONFIG_H)
target_link_libraries(trilith_restore PUBLIC trilith_engine)
target_link_libraries(trilith_restore PUBLIC r_idr r_irecv r_muxd r_tatsu r_imd r_usbmuxdc r_glue r_plist zip trilith_mbedtls z)

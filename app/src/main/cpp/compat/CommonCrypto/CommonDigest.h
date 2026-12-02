/* Trilith shim: CC_SHA256 on Mbed TLS (vendored in the engine's third_party).
   SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TRILITH_CC_DIGEST_SHIM_H
#define TRILITH_CC_DIGEST_SHIM_H
#include <stdint.h>
typedef uint32_t CC_LONG;
#define CC_SHA256_DIGEST_LENGTH 32
unsigned char *CC_SHA256(const void *data, CC_LONG len, unsigned char *md);
#endif

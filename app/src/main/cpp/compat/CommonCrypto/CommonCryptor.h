/* Trilith shim: the one-shot CCCrypt (AES ECB/CBC, no padding) on Mbed TLS.
   SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TRILITH_CC_CRYPTOR_SHIM_H
#define TRILITH_CC_CRYPTOR_SHIM_H
#include <stddef.h>
#include <stdint.h>
typedef int32_t CCCryptorStatus;
typedef uint32_t CCOperation, CCAlgorithm, CCOptions;
enum { kCCSuccess = 0, kCCParamError = -4300, kCCUnimplemented = -4305 };
enum { kCCEncrypt = 0, kCCDecrypt = 1 };
enum { kCCAlgorithmAES = 0, kCCAlgorithmAES128 = 0 };
enum { kCCOptionPKCS7Padding = 1, kCCOptionECBMode = 2 };
enum { kCCBlockSizeAES128 = 16, kCCKeySizeAES128 = 16, kCCKeySizeAES192 = 24, kCCKeySizeAES256 = 32 };
CCCryptorStatus CCCrypt(CCOperation op, CCAlgorithm alg, CCOptions options, const void *key, size_t keyLength,
                        const void *iv, const void *dataIn, size_t dataInLength, void *dataOut, size_t dataOutAvailable,
                        size_t *dataOutMoved);
#endif

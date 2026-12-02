/* Trilith shim: the only CoreFoundation the engine's portable part uses is
   CFRetain/CFRelease on an opaque display layer, which the Android side owns itself.
   SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TRILITH_CF_SHIM_H
#define TRILITH_CF_SHIM_H
#include <stdlib.h>
typedef const void *CFTypeRef;
static inline CFTypeRef CFRetain(CFTypeRef x) { return x; }
static inline void CFRelease(CFTypeRef x) { (void)x; }
#endif

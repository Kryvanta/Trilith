/* Trilith: minimal Darwin removefile(3) shim for engine/host/share.c on Android.
 * SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TRILITH_REMOVEFILE_H
#define TRILITH_REMOVEFILE_H

#include <stdint.h>

typedef void *removefile_state_t;
typedef uint32_t removefile_flags_t;

#define REMOVEFILE_RECURSIVE 1u

int removefile(const char *path, removefile_state_t state, removefile_flags_t flags);

#endif

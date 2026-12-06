/* Trilith: minimal Darwin copyfile(3) shim for engine/host/share.c on Android.
 * SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TRILITH_COPYFILE_H
#define TRILITH_COPYFILE_H

#include <stdint.h>

typedef void *copyfile_state_t;
typedef uint32_t copyfile_flags_t;

#define COPYFILE_ALL 1u
#define COPYFILE_RECURSIVE 2u

int copyfile(const char *from, const char *to, copyfile_state_t state, copyfile_flags_t flags);

#endif

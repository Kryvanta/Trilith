/* Trilith: the host CPU against the features the engine reports to the guest.
   SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TRILITH_CPU_FEATURES_H
#define TRILITH_CPU_FEATURES_H
#include <stddef.h>
/* How many of the features the engine promises this CPU lacks (0: it can run macOS's code); their names in out. */
int trilith_cpu_missing(char *out, size_t cap);
/* How many features are checked. */
int trilith_cpu_checked(void);
#endif

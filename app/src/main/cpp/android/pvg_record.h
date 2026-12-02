/* Trilith: the GPU recorder (pvg_record.c), used by the dispatcher in pvg_vulkan.c.
   SPDX-License-Identifier: AGPL-3.0-or-later */
#ifndef TRILITH_PVG_RECORD_H
#define TRILITH_PVG_RECORD_H
#include <stdint.h>
#include "pvg_lite.h"
typedef struct Recorder Recorder;
Recorder *pvg_record_create(HvPvgLite *lite); /* NULL unless TRILITH_PVG_RECORD names a folder */
void pvg_record_submit(Recorder *r, HvPvgLite *lite, uint32_t ch, uint32_t *cmd, uint32_t len);
void pvg_record_destroy(Recorder *r);
/* A surface's pixels from guest memory into DIR/NAME as a PPM (BGRA8 or RGBA16F surfaces); 0 if written. */
int pvg_dump_surface(HvPvgLite *lite, const char *dir, uint64_t mapping, const char *name);
#endif

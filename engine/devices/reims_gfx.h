#ifndef TRILITHVM_REIMS_GFX_H
#define TRILITHVM_REIMS_GFX_H

#include <stdint.h>

#include "pcie.h"

/* reims-graphics-pci (1234:5247), the paravirtual GPU of reims-vgpu, whose host side is
   libreims_vgpu, loaded at run time from `lib_path`. Its guest side is the kexts an Ambrosia
   bundle places. NULL where the library is missing or refuses the device. */
typedef struct HvReimsGfx HvReimsGfx;

HvReimsGfx *hv_reims_gfx_create(HvMachine *m, HvPcie *bus, const char *lib_path, uint16_t width, uint16_t height);
/* What the display shows now, BGRA, valid until the next call; at most one read per 16 ms. */
int hv_reims_gfx_frame(HvReimsGfx *g, const uint8_t **pixels, uint32_t *width, uint32_t *height, uint64_t *generation);
/* After the CPUs have stopped. */
void hv_reims_gfx_free(HvReimsGfx *g);

#endif

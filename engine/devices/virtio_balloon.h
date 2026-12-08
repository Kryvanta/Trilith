/* Modified for Trilith on 2026-11-26: names changed. */
#ifndef TRILITHVM_VIRTIO_BALLOON_H
#define TRILITHVM_VIRTIO_BALLOON_H

#include <stdint.h>

#include "virtio.h"

/* virtio memory balloon (device type 5) driven by AppleVirtIOBalloon: reclaims 4 KB guest pages
   back to the host OS once all four quarters of a 16 KB host page are inflated. */
typedef struct HvVirtioBalloon {
    HvVirtio vio;
    uint8_t *ram;
    uint64_t ram_pa, ram_size;
    int ram_fd;                  /* the file under guest RAM (holes are punched in it), or -1: madvise */
    uint32_t target;             /* 4 KB pages wanted, set from any thread; applied under the device lock */
    uint32_t applied;            /* the target the guest was last told */
    /* Counters (16 KB host pages unless said otherwise) */
    uint64_t inflated_pfns, deflated_pfns, given_back, taken_back, partial, out_of_ram, failed;
    int told_pattern;
} HvVirtioBalloon;

/* ram_fd: the guest RAM's file, or -1 for anonymous memory. */
HvVirtioBalloon *hv_virtio_balloon_create(HvMachine *m, HvPcie *bus, uint8_t *ram, uint64_t ram_pa, uint64_t ram_size, int ram_fd);
/* Any thread: how many bytes the guest should hand over (0 = all back). */
void hv_virtio_balloon_set_target(HvVirtioBalloon *b, uint64_t bytes);
/* Bytes the guest says it has handed over (its "actual"). */
uint64_t hv_virtio_balloon_actual(const HvVirtioBalloon *b);
/* Device lock held (the machine tick): tells the guest about a new target. */
void hv_virtio_balloon_poll(HvVirtioBalloon *b);

#endif

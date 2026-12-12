/* Modified for Trilith on 2026-11-26: names changed. */
#ifndef TRILITHVM_PCIE_H
#define TRILITHVM_PCIE_H

#include <pthread.h>
#include <stdint.h>

#include "gicv3.h"

/* Generic PCIe host bridge as vmapple uses it: ECAM config space,
   one MMIO window, legacy INTx on four SPIs, and MSI-X for a device that
   asks for it, delivered through the board's GICv2m-style frame (vmapple has
   no ITS). Bus 0, function 0 only. */
#define HV_PCI_SLOTS 32
#define HV_PCI_MSIX_MAX 4

struct HvPcie;

typedef struct HvPciDev {
    struct HvPcie *bus;
    int slot;
    uint8_t config[4096];
    uint8_t wmask[256];       /* writable bits of the standard header */
    uint64_t bar_size[6];     /* 0: no BAR; a 64-bit BAR's size sits in its low half */
    uint8_t bar64[6];
    int intx;                 /* current INTA level */
    void *opaque;
    uint64_t (*bar_read)(struct HvPciDev *d, int bar, uint64_t off, unsigned size);
    void (*bar_write)(struct HvPciDev *d, int bar, uint64_t off, uint64_t v, unsigned size);
    int self_locked;          /* its BAR handlers take no device lock: the window calls them without it */
    void (*config_written)(struct HvPciDev *d); /* after each config write (a BAR placed), device lock held */
    /* MSI-X (hv_pci_add_msix): the table and PBA in a BAR, guarded by the bus's msi_mu */
    int msix_vectors, msix_bar, msix_cap;
    uint32_t msix_table_off, msix_pba_off;
    uint32_t msix_table[HV_PCI_MSIX_MAX][4];
    uint32_t msix_pending;
} HvPciDev;

typedef struct HvPcie {
    HvMachine *m;
    HvGic *gic;
    int intx_base;            /* INTID of INTx line 0 */
    int line_count[HV_PCI_SLOTS];
    HvPciDev *dev[HV_PCI_SLOTS];
    HvPciDev bridge;
    uint64_t mmio_base, mmio_size;
    uint64_t msi_doorbell;    /* where an MSI write of an INTID makes it pending; 0: no MSI */
    pthread_mutex_t msi_mu;
} HvPcie;

HvPcie *hv_pcie_create(HvMachine *m, HvGic *gic, uint64_t ecam_pa, uint64_t ecam_size, uint64_t mmio_pa,
                       uint64_t mmio_size, int intx_intid);
/* Fills in the header; the caller then adds BARs and capabilities. */
void hv_pci_init(HvPciDev *d, uint16_t vendor, uint16_t device, uint32_t class_rev, uint16_t sub_vendor,
                 uint16_t sub_id);
void hv_pci_add_bar(HvPciDev *d, int bar, uint64_t size, int is64);
int hv_pcie_attach(HvPcie *p, HvPciDev *d); /* returns the slot, or -1 */
uint64_t hv_pci_bar_addr(HvPciDev *d, int bar);
void hv_pci_set_intx(HvPciDev *d, int level);
/* MSI-X capability at config offset `at` (linked to `next`), its table and PBA at those offsets of BAR `bar`. */
void hv_pci_add_msix(HvPciDev *d, uint8_t at, uint8_t next, int bar, uint32_t table_off, uint32_t pba_off, int vectors);
/* A BAR access the MSI-X table or PBA claims: returns 1 and does it, or 0. */
int hv_pci_msix_read(HvPciDev *d, int bar, uint64_t off, unsigned size, uint64_t *v);
int hv_pci_msix_write(HvPciDev *d, int bar, uint64_t off, uint64_t v, unsigned size);
/* Raises MSI-X vector `vector`, or marks it pending while masked. Any thread, device lock held or not. */
void hv_pci_msix_notify(HvPciDev *d, int vector);

#endif

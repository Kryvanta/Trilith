/* Trilith: host/enter.S for ELF. Mach-O prefixes C symbols with "_"; ELF does not.
   SPDX-License-Identifier: AGPL-3.0-or-later */
#define _hv_chain_thunk hv_chain_thunk
#define _hv_enter hv_enter
#define _hv_exit hv_exit
#define _hv_fp_enter hv_fp_enter
#define _hv_fp_leave hv_fp_leave
#define _hv_helper hv_helper
#define _hv_helper_entry hv_helper_entry
#define _hv_helper_thunk hv_helper_thunk
#define _hv_ijc_resolve hv_ijc_resolve
#define _hv_ijc_thunk hv_ijc_thunk
#define _hv_tlb_refill hv_tlb_refill
#define _hv_xjump_thunk hv_xjump_thunk
#include "enter.S"
    .section .note.GNU-stack,"",%progbits

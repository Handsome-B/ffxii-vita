/* pack_main.c - the game pack's side of the HLE interface (hle/core/hle.h, "the game pack's interface").
 *
 * Every function here is optional: the core has empty defaults. Add only what the game needs, and list this
 * directory in pack.toml [build] sources = ["src"]. Hooks of the game's own functions are defined by name:
 *     HLE_FN(MyFunction) { ... GUEST_FN(MyFunction)(c); ... }      (MyFunction bound in hooks.def)
 */
#include "hle.h"

/* boot, after the IOP: the pack's modules (renderer boundary, tunables), its code-overlay table:
 *     rc_overlay_lookup[id] = ov<id>_rc_lookup; rc_overlay_lo / rc_overlay_hi = the overlay window */
void hle_pack_boot_init(void)
{
}

/* end of run: the pack's report lines */
void hle_pack_report(void)
{
}

/* the game's IOP-side services (SIF RPC servers): hle_rpc_register(server_id, handler) */
void hle_pack_iop_init(void)
{
}

void hle_pack_iop_report(void)
{
}

/* 004504e0: store a1 to the hardware register a0 with interrupts off; the original returns through ERET with
   ErrorEPC = ra (an "interrupts off, store, restore" idiom). Entries 00450550/60/70 set a0 to the T2 registers
   (COUNT / MODE / COMP) and jump here. */
HLE_FN(hw_store_di)
{
    hle_mem_write(c, ARG(0), 4, ARG(1));
}

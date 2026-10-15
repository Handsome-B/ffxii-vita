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

/* VU0 micro programs - capture (temporary, until they are translated with ps2rc.vu.micro_gen --code): every distinct
   micro-memory image the game calls into goes to vu0_micro_<k>.bin in the run directory, every entry is logged; the
   call itself is skipped (results wrong - for finding the programs only) */
uint64_t hle_mem_read(R5900Ctx *c, uint32_t a, int size);
void hle_pack_vcallms(R5900Ctx *c, uint32_t pc, uint32_t addr)
{
    static uint64_t img_hash[16];
    static uint32_t ent[16][32];
    static int nimg, nent[16];
    static uint8_t code[4096];
    for (uint32_t i = 0; i < sizeof code; i += 8) {
        uint64_t v = hle_mem_read(c, 0x11000000u + i, 8);
        memcpy(code + i, &v, 8);
    }
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < sizeof code; i++) h = (h ^ code[i]) * 0x100000001B3ull;
    int k = 0;
    while (k < nimg && img_hash[k] != h) k++;
    if (k == nimg && nimg < 16) {
        img_hash[nimg++] = h;
        char name[32];
        snprintf(name, sizeof name, "vu0_micro_%d.bin", k);
        LOG("VU0 micro image %d (fnv %016llx) -> %s: %s\n", k, (unsigned long long)h, name,
            hle_plat_write_file(name, code, sizeof code) == 0 ? "saved" : "NOT saved");
    }
    if (k < 16) {
        int j = 0;
        while (j < nent[k] && ent[k][j] != addr) j++;
        if (j == nent[k] && nent[k] < 32) {
            ent[k][nent[k]++] = addr;
            LOG("VU0 micro image %d: entry %04x (VCALLMS at %08x)\n", k, addr, pc);
        }
    }
}

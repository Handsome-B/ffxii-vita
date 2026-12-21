/* ff12_cheatnat.c - lane CHEATCHK (2026-12-20): native versions of public cheats whose codes are wrong for this disc
 * (core hle_cheats.h "native cheats": a [group] of the player's .pnach named like the cheat, or writing its patch
 * word, turns the native on and is not applied). Off (no such group): every hook here only calls the original.
 *
 * "inActive Party gain EXP and LP" (public code 203EDAA4 00000000): on this disc 0x3edaa4 is the jr ra of
 * fn_003ed570, a HUD geometry builder (rotations, quadword copy fn_003e3e00), not reward code; the NOP falls into
 * fn_003edab0 with leftover registers (a0 = obj+2900, a1 = obj, a2 = 78: ~12.5 KB written over the HUD object).
 * Never reached by battle rewards (host: 0 calls in a fight that paid EXP), so the code does nothing it promises.
 *
 * Native: the reward payout fn_002ec5b0(?, foe) walks the party list (fn_002e9988(0x5778b0, 9, 3, 3): every party
 * member incl. the reserve, skipping KO'd / non-playable) and per member adds EXP = fn_003b3ce8(rec, foe) and LP =
 * fn_003b3f60(rec, foe), then levels up (fn_003b5360 / fn_002f4df0). LP already reaches the reserve in the
 * original game; EXP does not, because fn_003b3ce8 returns 0 for a record that is not on the field
 * (fn_00305608(rec) == 0). The hook on fn_003b3ce8 gives such a reserve record, when it passes the same checks as an
 * active one (record byte 5 == 0, playable char id, no KO / stone status 0x80000003 at +0x3c / +0x64), the share an
 * active member got for the same foe (the first field unit, fn_003056e8(0..3), whose share is non-zero). The caller
 * then applies its usual cap and level-up to it. The (0, foe) call (the reward message) is unchanged. */
#include <stdint.h>
#include <string.h>
#include "hle.h"
#include "hle_cheats.h"
#include "r5900_rt.h"

typedef uint32_t u32;
typedef uint64_t u64;

void fn_00305608(R5900Ctx *c);                     /* (rec) -> the field unit holding rec, or 0 */
void fn_003056e8(R5900Ctx *c);                     /* (slot 0..3) -> field unit or 0; unit+0x670 = its record */

static int ck_reserve_exp;                         /* "inActive Party gain EXP and LP" asked for */
static u64 ck_given, ck_calls;

static const HleCheatNative ck_natives[] = {
    {"inActive Party gain EXP and LP", 0x003edaa4u, 0x00000000u, &ck_reserve_exp},
};

const HleCheatNative *hle_pack_cheat_natives(int *n)
{
    *n = (int)(sizeof ck_natives / sizeof ck_natives[0]);
    return ck_natives;
}

static u32 call1(R5900Ctx *c, void (*fn)(R5900Ctx *), u32 a0)
{
    c->r[4].d[0] = (u64)(int64_t)(int32_t)a0;
    fn(c);
    return c->r[2].w[0];
}

static u32 exp_share(R5900Ctx *c, u32 rec, u32 foe);

void GUEST_FN(ff12_ck_expshare)(R5900Ctx *c);
HLE_FN(ff12_ck_expshare)                           /* fn_003b3ce8(rec, foe): the EXP one party member gets */
{
    if (!ck_reserve_exp) { GUEST_FN(ff12_ck_expshare)(c); return; }
    const u32 rec = c->r[4].w[0], foe = c->r[5].w[0];
    const u64 sp = c->r[29].d[0];
    GUEST_FN(ff12_ck_expshare)(c);
    u64 v = c->r[2].d[0];
    if (rec && !(u32)v) {
        const u32 id = gb(rec + 4);
        if (!gb(rec + 5) && (uint8_t)(id - 7) >= 19 && (uint8_t)(id - 27) >= 13 &&
            !((gw(rec + 0x3c) | gw(rec + 0x64)) & 0x80000003u)) {
            c->r[29].d[0] = sp;
            if (!call1(c, fn_00305608, rec)) {     /* not on the field: the reserve */
                const u32 e = exp_share(c, rec, foe);
                if (e) { v = (u64)(int64_t)(int32_t)e; ck_given++; }
            }
        }
    }
    ck_calls++;
    c->r[29].d[0] = sp;
    c->r[2].d[0] = v;
}

static u32 exp_share(R5900Ctx *c, u32 rec, u32 foe)
{
    for (u32 s = 0; s < 4; s++) {
        const u32 unit = call1(c, fn_003056e8, s);
        if (!unit) continue;
        const u32 r = gw(unit + 0x670);
        if (!r || r == rec) continue;
        c->r[4].d[0] = (u64)(int64_t)(int32_t)r;
        c->r[5].d[0] = (u64)(int64_t)(int32_t)foe;
        GUEST_FN(ff12_ck_expshare)(c);
        const u32 e = c->r[2].w[0];
        if ((int32_t)e > 0) {
            if (ck_given < 8)
                LOG("cheats: reserve EXP (native): record %08x gets %u EXP (the share of field record %08x; frame %llu)\n",
                    rec, e, r, (unsigned long long)hle_frame);
            return e;
        }
    }
    return 0;
}

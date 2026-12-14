# SLUS-20963_v1.00 - a PS2RC game pack (PS Vita)

A PS2RC game pack for one disc version: **SLUS-20963, version 1.00 (NTSC-U)**. It holds no game data. With the
PS2RC Vita core and the recipe (`recipe/RECIPE.md`), it turns a disc image that you made from your own disc into a
VPK for your own PS Vita, on your own PC. Everything made from the disc stays on your machine.

The folder must be named exactly `SLUS-20963_v1.00` (the Vita data folder `ux0:data/ps2rc/<pack name>/` is named
after it).

Contents:

| Path | What |
|---|---|
| `pack.toml` | the pack's settings (disc identity, memory map, translator variant, build inputs) |
| `hooks.def`, `lists/`, `textpatch.tsv` | the hooks, the function lists and the generated-C text patches (function addresses and sizes of the boot program: facts needed for interoperability; see LEGAL.md) |
| `src/` | the pack's C modules: the GS / VIF / GPU model, the Vita GXM back-end, the movie player, and native C replacements |
| `tools/` | generators and checks that run on your machine, including the movie converter `ff12_movies.py` (their outputs are game-derived: they stay in your work folder) |
| `tools/elfshim/` | a minimal ELF reader used in place of pyelftools (the recipe's translation is checked with it) |
| `assets/sce_sys/` | (release only) neutral placeholder LiveArea pictures (no game art) |
| `pgo/` | (release only) the PGO profile of this release (GCC `.gcda` counters and checksums from the maintainers' training runs); `build_vpk.sh --no-pgo` builds without it |

Not affiliated with or endorsed by Sony Interactive Entertainment, the game's developer or publisher, or SandstoneDev.

If you share this pack (free of charge only), keep this credit with it:

    Based on PS2RC by SandstoneDev
    https://github.com/SandstoneDev/PS2RC
    Community: https://discord.gg/wV8x46ZTDu

The parts that come from PS2RC stay under the PS2RC License (version 1.2 at the time of writing; keep PS2RC's
LICENSE and NOTICE.md with them).

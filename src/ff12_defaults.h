/* ff12_defaults.h - the code defaults of the tuned switches.
 *
 * Defaults reset 2026-10-23 (tranche 1): every feature switch of the device's args (vita/args_golden2.txt plus
 * --cenv 1) became the default on both platforms (--n2neon: the Vita only), so a run with no feature args is the tuned
 * setup. Each switch still takes an explicit value (0: off) and its host environment form (FF12_X) still overrides;
 * FF12_X unset = the value here. The effective values are logged at boot as one CONFIG line (pack_main.c). New
 * switches start default-off, as overrides of this set.
 */
#ifndef FF12_DEFAULTS_H
#define FF12_DEFAULTS_H

/* the Vita: characters go as --nchar 3 draw records only (ff12_cchar.h, work/chars/CHARS.md): the builder's chain,
   --cchar3b, --cchar3's builder store, M1's chunk hooks and native2's render mode 2 CPU paths are not built */
#ifdef HLE_VITA
#define FF12_NCREC_ONLY 1
#endif

#define FF12_DEF_RTSYNC       1    /* --rtsync (was 1 already) */
#define FF12_DEF_NATIVEVS     1    /* --nativevs     FF12_NATIVE_VS */
#define FF12_DEF_NATIVE2      4    /* --native2      FF12_NATIVE2 */
#define FF12_DEF_GPUBUSY      0    /* --gpubusy (sceGxm; diagnostics only: GPU busy %, --gsprog GPU ms, gpumode.py). 0 since
                                     2026-11-14: its poll thread (priority 0x40, core 2) took ~4.5 % of the GS thread's core;
                                     device g13 fight f7500-10500 60.6 -> 63.3 % (3+3), shot identical. Profile / base runs that
                                     need GPU numbers pass --gpubusy 1 */
#ifdef HLE_VITA
#define FF12_DEF_UIFAM3      1     /* --uifam3 (2026-11-16: menu expander family by program unit; device 3 rounds license board f2460-2600 44.6 -> 61.1 %, menu 66.5 -> 76.4 %; fights neutral; shots identical; qc 26/26) */
#define FF12_DEF_UIUP        3     /* --uiup (2026-11-16: UI upload chunks off the game thread + fn_00329910 in C; device 3 rounds g13 65.6 -> 66.5 %, g9 51.7 -> 52.0 %; shots identical; qc 26/26; needs trans_v5ks_uiup) */
#define FF12_DEF_MKDEFER     1     /* --mkdefer (2026-11-15: B2 page marks deferred and joined; device 3 rounds g13 65.3 -> 65.6 %, GS ms/vblank 23.7 -> 22.6; g9 51.0 -> 51.2 %; 6 shots identical; host qc exact) */
#define FF12_DEF_MSAA        4     /* --msaa (2026-11-15: user QA "looks way better"; device g13 63.6 -> 63.4 %, g9 50.1 -> 49.6 %; implies --dstencil 2) */
#define FF12_DEF_NGRID       255   /* --ngrid (2026-11-17: 3 -> 255, batch 1 bits on with the batch; device 3 interleaved rounds same eboot, work/batch1/BATCH1.md s6: g13 63.3 -> 64.8 %, g9 50.8 -> 51.6 %, license board 49.9 -> 50.4 %; 2026-11-15, bits 0-1: native fn_003a8fb0 / fn_00260a70; device r2-r3 g13 65.2 -> 65.3 %, g9 51.1 -> 52.1 %; 6 shots identical; needs ff12_ngrid_gen.c in the patch dir) */
#define FF12_DEF_UINAT       887   /* --uinat (2026-12-13: 375 -> 887, lane BOARD800 bit 9: fn_0032b7d0 (the @800 single sprites) native - exact: host check 0 BAD (bd / Garuda / g13 / g14, rotated incl.), host frames + VU1-poison identical, device --seamcen 0 shots 26/26 identical bd / Garuda / MQ / g13 / g14; g14 board burst plain 63.3 -> 65.0 (4+4), play 72.8 -> 74.1 (non-drifted runs), session board f54k-65k 81.3 -> 81.4 (GS wall), Garuda / g13 / crowd flat; work/batch27/BOARD800.md; 2026-12-10: 119 -> 375, lane BOARD bit 8: the leaves called straight from guest code native - the license board grid; device g14 board burst f12400-12700 54.2 -> 63.4 (4+4 ABBA, fast mode), f12300-12800 +6.3, crowd/bd/ts flat; shots identical g14 f12500/12600, bd f1800/2550, ts f2000; work/batch25/board/BOARD.md; 2026-11-17: 87 -> 119, batch 1; device 3 interleaved rounds same eboot, work/batch1/BATCH1.md s6: g13 63.3 -> 64.8 %, g9 50.8 -> 51.6 %, license board 49.9 -> 50.4 %; 2026-11-15, 87: 2D sprite lists, scissors, gauges native; CNT-only UI chunks as records;
                                     device 3 rounds g13 f7500-10500 61.4 -> 63.3 %, g9 f9000-13000 49.5 -> 50.6 %; 8 shots identical; needs trans_v5ks_uinat) */
#define FF12_DEF_UINAT2      383   /* --uinat2 (2026-11-23: 127 -> 383 with S4b uploads by reference (uinat5: shots identical, g13 +0.17 3/3, g9 +0.48 2/2); 63 -> 127 with S3 composite batch, uinat4: shots identical, g13 +0.56 3/3, g9 +0.23; stage 1, uinat3: exact: device shots identical g13/g9/g12 x4/tester/board; g13 +1.31 pt 3/3 (+0.95 after rebase), g9 +0.38 3/3, g12 +0.17, g5d neutral 3 pairs) */
#define FF12_DEF_TGWALK0     1     /* --tgwalk0 (batch 1 A1, 2026-11-17: tex_get without its debug page walk; device 3 interleaved rounds same eboot, work/batch1/BATCH1.md s6: g13 63.3 -> 64.8 %, g9 50.8 -> 51.6 %, license board 49.9 -> 50.4 %; 6 game frames identical off vs on; every lane host-exact) */
#define FF12_DEF_TGMEMO      1     /* --tgmemo (batch 1 A2, 2026-11-17: tex_get last-hits memo; same batch evidence) */
#define FF12_DEF_TGVER       3     /* --tgver (batch 7 lane MT, 2026-11-20: tgmemo entries validated by page versions; exact (check mode 0 mismatches, zone check); device 3 interleaved rounds on nightly 1120-1724, rtprof: g13 67.0 -> 67.1 %, g9 54.0 -> 54.2 %, board 56.2 -> 57.4 %, on ahead in 9 of 9 pairs) */
#define FF12_DEF_DMAIMGRES   1     /* --dmaimgres (batch 8 G2, 2026-11-21: unread DIRECT records rescued at the vblank deadline instead of waiting; exact (MISMATCHES 0, shots identical)) with --dmaimgresvif 10 (GT2: only while VIF1 is >= 10 % idle). Device: g9 56.1 -> 57.1 % (3/3), g13 +0.1..0.3, g5d not worse (81.6 -> 81.8 mean of 5 pairs) */
#define FF12_DEF_DMAIMGRESVIF 10
#define FF12_DEF_HUDRV        1     /* --hudrv (2026-11-22: HUD bilinear-into-rectangle joins; device 3 interleaved pairs g9 53.78 -> 53.94 % (3/3), g13 neutral; shots --seamcen 0 byte-identical g13 f9000, g9 f11000, tester f3900 / f4900) */
#define FF12_DEF_CREDIT       1     /* --credit (2026-11-22: intro credit, user asked for it in the Vita build; visual QA on the device pending) */
#define FF12_DEF_ENVTRI       1     /* --envtri (2026-11-24: trilinear on --envmip chains; fixes the mip seam the user saw in Barheim corridors; device cost 0) */
#define FF12_DEF_NC           7     /* --nc (2026-11-24: lane NC env-cull prefetches; exact; g13 +0.32 3/3, g9 +0.46 2/2) */
#define FF12_DEF_CHDIRECT     12    /* --chdirect (2026-11-24: lane CH2 char record join + page marks; exact; g13 +0.41 3/3, GS -0.40 ms/vb) */
#define FF12_DEF_G9           14    /* --g9 (2026-11-25: lane G9 nfcatch/nfam VFP fast leaves + prefetch; exact vs --nfcatch 2; g9 +0.47 3/3, g13 neutral) */
#define FF12_DEF_UI6          7     /* --ui6 (2026-11-26: lane UI6 U1-U3; exact; g13 +0.10 3/3, g9 +0.09 2/2) */
#define FF12_DEF_P1CBULK      5     /* --p1cbulk (batch 11 PK, 2026-11-22: P1C key kept across kicks + one ring item for consecutive packets; exact (check mode 0 mismatches / 4.46 M, shots identical); device g9 60.27 -> 60.64 % (3/3), spell 2 +0.8, g13 flat) */
#define FF12_DEF_RTVFAST     1     /* --rtvfast (batch 1 A4, 2026-11-17: per-target vmax; same batch evidence) */
#define FF12_DEF_STATINT     3600  /* --statint (batch 1 A7, 2026-11-17: periodic stats every 3600 frames not 600; same batch evidence) */
#define FF12_DEF_PENDIX      1     /* --pendix (batch 1 C2, 2026-11-17: pending transfers by page; same batch evidence) */
#define FF12_DEF_CLUTREP     1     /* --clutrep (batch 1 C1, 2026-11-17: repeated CLUT load short path; same batch evidence) */
#define FF12_DEF_GIFJT       1     /* --gifjt (batch 1 C3, 2026-11-17: GIF walk jump table; same batch evidence) */
#define FF12_DEF_VIFJT       1     /* --vifjt (batch 1 R2, 2026-11-17: VIF code dispatch table; same batch evidence) */
#define FF12_DEF_B1D         5     /* --b1d (batch 1 lane D, 2026-11-17: bit 0 MFIFO room check native, bit 2 memcpy/memset hooks; same batch evidence) */
#define FF12_DEF_UPALL       31    /* --upall (batch 1 D9, 2026-11-17: REF chunks of fx/char/env/other/shadow as VIF1 records; same batch evidence) */
#define FF12_DEF_BENTRY      3     /* --bentry (batch 2 B2, 2026-11-17: draw_any_ entry memos; work/batch2: device 3 interleaved rounds same eboot: g13 64.4 -> 65.0 %, g9 51.5 -> 52.0 % (GS 30.8 -> 29.8 ms/vblank), license board 50.5 -> 51.6 %; host-exact per lane) */
#define FF12_DEF_BPROG       1     /* --bprog (batch 2 B4, 2026-11-17: rclip_ok without software divisions; same batch evidence) */
#define FF12_DEF_BUNI        7     /* --buni (batch 2 B3, 2026-11-17: default uniform blocks reused; same batch evidence) */
#define FF12_DEF_KICKMEMO    1     /* --kickmemo (batch 2 C4, 2026-11-17: gpu_draw_ key memo; same batch evidence) */
#define FF12_DEF_KEYVER      1     /* --keyver (batch 2 F7, 2026-11-17: key version bumped on a changed value only; same batch evidence) */
#define FF12_DEF_ENVBATCH_V  1     /* --envbatch (batch 2, 2026-11-17: 0 -> 1 on the Vita; same batch evidence) */
#define FF12_DEF_USK1CHK    1     /* --usk1chk (batch 3 F2, 2026-11-18: usk_finish takes the TRXDIR check's result when nothing it reads changed; device 3 interleaved rounds (work/batch3/rounds.txt, eboot batch3 786105e): g13 64.3 -> 66.8 %, g9 51.4 -> 53.1 %, menu board 48.9 -> 59.0 %; device shots g13 / g9 / g12 byte-identical to batch 2; host-exact: all ready switches on vs off, frames and RAMHASH g13 / g9 / g12 / board, qc 26/26) */
#define FF12_DEF_SIGHASH    3     /* --sighash (batch 3 F3: sig_ver by pinned TmBuf pointer (bit 0) or producer hash (bit 1, the --upskip assumption); same batch evidence) */
#define FF12_DEF_PENDSLAB   1     /* --pendslab (batch 3 F4: pending transfers and capture buffers from free lists; same batch evidence) */
#define FF12_DEF_TMPART     1     /* --tmpart (batch 3 F6b: an IMAGE run longer than its transfer passes the part by reference; same batch evidence) */
#define FF12_DEF_USKQM      1     /* --uskqm (batch 3 G1: upskip queued-batch page mask cached by frame / zbuf / scissor; same batch evidence) */
#define FF12_DEF_MEMRDPG    1     /* --memrdpg (batch 3 G2: mem_read_ by page; same batch evidence) */
#define FF12_DEF_TRISKEY    1     /* --triskey (batch 3 G5: tris_* key steps; same batch evidence) */
#define FF12_DEF_HUDFAM3    1     /* --hudfam3 (batch 3 H1: the UI stage's HUD expander kicks by program unit; needs --uifam3; same batch evidence) */
#define FF12_DEF_UINRING    1     /* --uinring (batch 3 H4: UI records written in place in ring 1; same batch evidence) */
#define FF12_DEF_NFCATCH    2     /* --nfcatch (batch 3 J0: fn_00370bc8's routed callers with nfam's fast leaves; 2 is NOT exact by construction (the fast leaves), host frames / RAMHASH identical; same batch evidence) */
#define FF12_DEF_ANIMVU     1     /* --animvu (batch 3 J1: ncull VCALLMS 0x117 native; same batch evidence) */
#define FF12_DEF_ANLEAN     1     /* --anlean (batch 27 ECULL: the 0x117 product from guest RAM, raw floats when no input has exponent 255 / is denormal; exact: host check 1.93 M calls 0 differences, qc 22/22 0.000, RAMHASH + frames identical; device plain MQ 79.27 / 88.35 -> 79.63 / 89.33 %, 4+4 ABBA, every on-run above every off-run; g9 plain +0.1; play args inside the spread) */
#define FF12_DEF_MORPHPF    2     /* --morphpf (batch 3 J2: morph sample lines prefetched; same batch evidence) */
#define FF12_DEF_OBJPF      1     /* --objpf (batch 3 J3: objupd_native prefetches; same batch evidence) */
#define FF12_DEF_ROTPF      1     /* --rotpf (batch 3 J5: rotating whole-data checks hash with prefetch; same batch evidence) */
#define FF12_DEF_B3J8       3     /* --b3j8 (batch 3 J8: bit 0 nchar flag arrays by index list, bit 1 ff12_vu0_note stats scan off; same batch evidence) */
#define FF12_DEF_BBFAST     1     /* --bbfast (batch 3 K1: billboard products without the dead result clamps; same batch evidence) */
#define FF12_DEF_HISTOFF    1     /* --histoff (batch 4 M1, 2026-11-19: debug histograms off unless FF12_GPU_HIST; device 3 interleaved rounds main eboot 1119-0456 vs batch4 eboot 1119-0711 all on (work/batch4/m/rounds.txt): g13 f7500-10500 64.9 -> 65.6 %, g9 f9000-13000 52.7 -> 52.8 %, menu board f2460-2600 54.2 -> 56.1 %, g5 f2000-2400 75.3 -> 75.6 %; device shots g13 / g9 / g12 within main's own run-to-run spread (main vs main 15 px); host qc intro/play/fight/zone 21/21 exact all on) */
#define FF12_DEF_T4PAL16    1     /* --t4pal16 (batch 4 M3: T4 palettes converted for 16 entries; same batch evidence) */
#define FF12_DEF_K4SLOT     1     /* --k4slot (batch 4 M4: kind-4 states built in place, order array; same batch evidence) */
#define FF12_DEF_UNXLAZY    1     /* --unxlazy (batch 4 M5: the C3 offset copies only where used; same batch evidence) */
#define FF12_DEF_TFCENSUS   0     /* --tfcensus (batch 4 M6: 0 = the --texfilt split census (stats) off; same batch evidence) */
#define FF12_DEF_CLUTFAST2  1     /* --clutfast2 (batch 4 M8: clut_load flushes first and patches in place, one gold range call, stored report frame; same batch evidence) */
#define FF12_DEF_K2PLACE    1     /* --k2place (batch 4 Q4: kind-2 batches built in the batch room; same batch evidence) */
#define FF12_DEF_TWTIME     0     /* --twtime (batch 4 Q1: 0 = be_tex_write stats timers off; same batch evidence) */
#define FF12_DEF_VARMEMO    1     /* --varmemo (batch 4 Q2: variant_of draw-only part memoised; same batch evidence) */
#define FF12_DEF_PARTBOX    1     /* --partbox (batch 4 M7: kind-3 part-mesh alpha range / box memo; same batch evidence) */
#define FF12_DEF_B2HDR      1     /* --b2hdr (batch 4 B1: B2 record header = fixed part + its kind's uniforms, no 704-byte memset; same batch evidence) */
#define FF12_DEF_B2PAL      1     /* --b2pal (batch 4 B3: equal neighbour kind-4 palettes shared; same batch evidence) */
#define FF12_DEF_RTKIND     0     /* --rtkind (batch 4 R2: 0 = the rt kind bytes stored only under --rtprof; same batch evidence) */
#define FF12_DEF_GSPF4      1536  /* --gspf4 (batch 4 R4: GS thread prefetch cursor 1536 bytes ahead through a batch; same batch evidence) */
#define FF12_DEF_GRIDFAST   1     /* --gridfast (batch 5 J1, 2026-11-19: fn_003a8fb0 by hand, lane loads / y-only stores; device 3 interleaved rounds main 934f1f4 vs batch5 (2026-11-19): g13 65.5 -> 66.0 %, g9 52.8 -> 53.3 %, menu board 54.3 -> 57.6 %, g5 75.7 -> 75.8 %, g12 73.8 -> 74.2 % (1 pair); --seamcen 0 shots byte-identical (g13/g9/g12 x4/board/tester x2)) */
#define FF12_DEF_COLFAST    1     /* --colfast (batch 5 J2: bit 0 = fn_002605d0 native with fn_00260a70 inlined; bit 1 (J3) parked neutral; same batch evidence) */
#define FF12_DEF_BIGSAME    1     /* --bigsame (batch 5 B1: a whole-texture direct update with unnamed blocks named by its data; same batch evidence) */
#define FF12_DEF_MSVOWN     1     /* --msvown (batch 6 V1: the HUD batches of a multisampled scene built in the cached bv_own; same batch evidence) */
#define FF12_DEF_MSVFAST    2     /* --msvfast (batch 6 V2: ms_vp_comp exact fast path; 1 (reciprocal) parked, not exact; same batch evidence) */
#define FF12_DEF_NGRP       1     /* --ngrp (batch 5 N1: node group + depth slot kept in the item snapshot; device 3 interleaved rounds main 3fde8a1 vs batch6 (2026-11-20): g13 65.8 -> 66.3 %, board 57.0 -> 57.5 %, g9 55.2 -> 55.5 % (plain), g5 75.5 -> 75.6 %, g12 74.3 -> 74.6 % (1 pair); --seamcen 0 shots byte-identical) */
#define FF12_DEF_NISLICE    64    /* --nislice (batch 5 N2: ni_ok rotating slice 64 records; census 0 changes; same batch evidence) */
#endif
#ifndef HLE_VITA                   /* the host keeps the batch 1-6 switches off (host qc refs unchanged) */
#define FF12_DEF_TGWALK0     0
#define FF12_DEF_TGMEMO      0
#define FF12_DEF_TGVER       0
#define FF12_DEF_DMAIMGRES   0
#define FF12_DEF_DMAIMGRESVIF 0
#define FF12_DEF_HUDRV        0
#define FF12_DEF_CREDIT       0
#define FF12_DEF_ENVTRI       0
#define FF12_DEF_NC           0
#define FF12_DEF_CHDIRECT     0
#define FF12_DEF_G9           0
#define FF12_DEF_UI6          0
#define FF12_DEF_RTVFAST     0
#define FF12_DEF_STATINT     600
#define FF12_DEF_PENDIX      0
#define FF12_DEF_CLUTREP     0
#define FF12_DEF_GIFJT       0
#define FF12_DEF_VIFJT       0
#define FF12_DEF_B1D         0
#define FF12_DEF_UPALL       0
#define FF12_DEF_BENTRY      0
#define FF12_DEF_BPROG       0
#define FF12_DEF_BUNI        0
#define FF12_DEF_KICKMEMO    0
#define FF12_DEF_KEYVER      0
#define FF12_DEF_ENVBATCH_V  0
#define FF12_DEF_USK1CHK    0
#define FF12_DEF_SIGHASH    0
#define FF12_DEF_PENDSLAB   0
#define FF12_DEF_TMPART     0
#define FF12_DEF_USKQM      0
#define FF12_DEF_MEMRDPG    0
#define FF12_DEF_TRISKEY    0
#define FF12_DEF_HUDFAM3    0
#define FF12_DEF_UINRING    0
#define FF12_DEF_NFCATCH    0
#define FF12_DEF_ANIMVU     0
#define FF12_DEF_ANLEAN     0
#define FF12_DEF_MORPHPF    0
#define FF12_DEF_OBJPF      0
#define FF12_DEF_ROTPF      0
#define FF12_DEF_B3J8       0
#define FF12_DEF_BBFAST     0
#define FF12_DEF_HISTOFF    0
#define FF12_DEF_T4PAL16    0
#define FF12_DEF_K4SLOT     0
#define FF12_DEF_UNXLAZY    0
#define FF12_DEF_TFCENSUS   1
#define FF12_DEF_K2PLACE    0
#define FF12_DEF_PARTBOX    0
#define FF12_DEF_B2HDR      0
#define FF12_DEF_B2PAL      0
#define FF12_DEF_GRIDFAST   0
#define FF12_DEF_COLFAST    0
#define FF12_DEF_BIGSAME    0
#define FF12_DEF_NGRP       0
#define FF12_DEF_NISLICE    256
#endif
#define FF12_DEF_GSTHREAD     2    /* --gsthread */
#define FF12_DEF_LAZYWT       1    /* --lazywt       FF12_LAZYWT */
#define FF12_DEF_TEXPOOL      1    /* --texpool      FF12_TEXPOOL */
#define FF12_DEF_GSMEM        1    /* --gsmem        FF12_GSMEM */
#define FF12_DEF_CLUTRUN      1    /* --clutrun      FF12_CLUTRUN */
#define FF12_DEF_KEYNORM      1    /* --keynorm      FF12_KEYNORM */
#define FF12_DEF_GXMCACHE     1    /* --gxmcache (sceGxm only) */
#define FF12_DEF_GPUREINT     1    /* --gpureint     FF12_GPUREINT */
#define FF12_DEF_INTAKE       2    /* --intake       FF12_INTAKE */
#define FF12_DEF_INTAKEMB     8    /* --intakemb     FF12_INTAKE_MB (was 16) */
#ifndef HLE_VITA
#define FF12_DEF_NENV         0    /* --nenv (Vita: 1) */
#define FF12_DEF_NCHAR        0    /* --nchar (Vita: 1) */
#define FF12_DEF_NCHARTEX     0    /* --nchartex (Vita: 1) */
#define FF12_DEF_NCHARRING    1    /* --ncharring (Vita: 0) */
#define FF12_DEF_NANIM        0    /* --nanim (Vita: 20545) */
#define FF12_DEF_NHALF        0    /* --nhalf (nhalf 2026-10-30, ported by crowd3: distant NPCs' sampling + bones every other frame; NOT exact, visual; off until the user's QA) */
#define FF12_DEF_NFAM         0    /* --nfam (the per-character family under fn_001af1a8 as exact native C; Vita: 767) */
#define FF12_DEF_NFAST        0    /* --nfast (agent nfast: character logic fast, not exact; bits per part; Vita: 29) */
#define FF12_DEF_C3LAZY       0    /* --c3lazy N (crowd2: character REF sources fully read every N vblanks; proposed Vita 8) */
#define FF12_DEF_NVIS         0    /* --nvis (Vita: 106) */
#define FF12_DEF_NATX         0    /* --natx         (crowdee: generated locals-mode natives of hot EE functions; exact) */
#define FF12_DEF_BCEXT        0    /* --bcext        (field: env cull box codes by the clip forms' extents; exact) */
#define FF12_DEF_NCSP         0    /* --ncsp         (field: --ncull 5 group send safe points as one span, prefetch; exact) */
#endif
#ifdef HLE_VITA                    /* --texgen       FF12_TEXGEN (TEXPROV step 1: --intake compares skipped by write stamps; exact) */
#define FF12_DEF_TEXGEN       1    /* the Vita: 1 (uiupload: the stamps replace the VIF1 byte compare of unchanged uploads;
                                     host --texgen 2 checker: 0 mismatches over golden 5 / menu; device A/B in UIUPLOAD.md) */
#define FF12_DEF_TEXGENVERIFY 0    /* --texgenverify N: every Nth stamped skip compared anyway (a check switch: off on the Vita) */
#define FF12_DEF_DIRECT0      1    /* --direct0 (uiupload: empty-tag DIRECTs dropped on the VIF1 side; exact; g5 hallway 82.7 -> 83.2 %) */
#else
#define FF12_DEF_TEXGEN       0
#define FF12_DEF_TEXGENVERIFY 64
#define FF12_DEF_DIRECT0      0
#endif
#define FF12_DEF_SHUFFLE      2    /* --shuffle      FF12_SHUFFLE */
#define FF12_DEF_ZALWAYS      1    /* --zalways      FF12_ZALWAYS */
#define FF12_DEF_NATIVE6E8    1    /* --native6e8    FF12_NATIVE6E8 */
#define FF12_DEF_GFXBATCH     1    /* --gfxbatch */
#define FF12_DEF_ONEPASS      1    /* --onepass */
#define FF12_DEF_TEXMGR       2    /* --texmgr       FF12_TEXMGR */
#define FF12_DEF_TWOPASS      3    /* --twopass */
#ifndef HLE_VITA
#define FF12_DEF_TWOPASS2     0    /* --twopass2     FF12_TWOPASS2 (faster two-pass orderings, NOT exact: an experiment) */
#endif
#define FF12_DEF_B2           2    /* --b2           FF12_B2 */
#define FF12_DEF_FONTCACHE    2    /* --fontcache    FF12_FONTCACHE */
#ifndef HLE_VITA
#define FF12_DEF_TEXSNAP      0    /* --texsnap      FF12_TEXSNAP (hudgs: font-cache pages kept by their whole pending sequence; exact) */
#endif
#ifndef HLE_VITA
#define FF12_DEF_GLYPHBATCH   1    /* --glyphbatch   FF12_GLYPHBATCH (the Vita: 2) */
#endif
#define FF12_DEF_UPPART       1    /* --uppart       FF12_UPPART */
#define FF12_DEF_SELFCOPY     1    /* --selfcopy (sceGxm) */
#define FF12_DEF_SCSHARE      1    /* --scshare (sceGxm; fight1: 1 the frame's self copy reused while nothing drawn since overlaps what is sampled; 2 haze queue, NOT exact) */
#define FF12_DEF_FOG          1    /* --fog (farclip: GS fogging, PRIM.FGE - render mode 1's per-vertex F, render mode 2's FOG register, FOGCOL; 0 none, as before) */
#define FF12_DEF_K4CLUT       1    /* --k4clut (shadow: an untextured kind-4 batch - caster silhouettes - goes on over CLUT loads that cannot touch it; exact) */
#define FF12_DEF_C3CLIP       1    /* --c3clip (shadow: --c3's projection triangles cut to the mask's square in light space; the GPU rasterises only the footprint) */
#define FF12_DEF_X6KICK       0    /* --x6kick (shadow: 0 the 6e8 GPU form's empty EOP end kick not sent to the GS side; 1 sent as before) */
#define FF12_DEF_X6CULL       1    /* --x6cull (shadow: with --c3 2 a 6e8 call wholly outside the light mask's square is not run) */
#define FF12_DEF_SHUFRUN      1    /* --shufrun (shadow: a light-mask sweep run's copies after the first taken by --c3 2's atlas in one go; exact) */
#ifdef HLE_VITA                    /* --c3half N (shadow: with --c3 2 light masks drawn every Nth presented frame, kept in between; NOT exact) */
#define FF12_DEF_C3HALF       2    /* the Vita: 2 since 2026-11-04 (the user's visual QA: "indistinguishable"; device crash and burn ~74 -> 79.5 %, Remora 77 -> 80.6 %) */
#else
#define FF12_DEF_C3HALF       0    /* the host: off, so qc stays exact */
#endif
#ifdef HLE_VITA                    /* --c3gt N (lane LMASK3; shadow: light masks built by the game thread every Nth shadow call, kept in between; NOT exact; 0/1 off) */
#define FF12_DEF_C3GT         2    /* the Vita: 2 (2026-12-11, device: MQ +2.0 / +2.0, Garuda +1.6, Wroth God +1.4, Daedalus +0.7, Vayne +0.4, g14 +0.3, g13 flat; replaces --c3half 2's GS-side choice) */
#else
#define FF12_DEF_C3GT         0    /* the host: off, so qc stays exact */
#endif
#define FF12_DEF_CSM2OVL      1    /* --csm2ovl      FF12_CSM2OVL */
#define FF12_DEF_SWEEPQ       1    /* --sweepq (shadow2: light-mask sweep copies to the GS side compact, 16 bytes a copy; exact) */
#define FF12_DEF_GSPF         1    /* --gspf (shadow2, the Vita: the GS thread prefetches the next ring record; no output change) */
#define FF12_DEF_SWEEPFAST    4    /* --sweepfast (shadow2: 1 the native sweep loop writes ring and copy packet from its chunk, 3 and quiet copies in batches, 4 and runs to the VIF1 side compact; exact) */
#define FF12_DEF_VIF1FAST     1    /* --vif1fast     FF12_VIF1FAST */
#define FF12_DEF_VIF1FASTMASK 47   /* --vif1fastmask FF12_VIF1FAST_MASK (was V1F_ALL, 63) */
#ifdef HLE_VITA                    /* --n2neon       FF12_N2NEON: the Vita only (the host has no NEON: its model of */
#define FF12_DEF_N2NEON       2    /* mode 2 is not exact against the scalar loops, and the host is the exact reference) */
#else
#define FF12_DEF_N2NEON       0
#endif
#define FF12_DEF_LMASK        1    /* --lmask        FF12_LMASK */
#define FF12_DEF_SHUFSWEEP    1    /* --shufsweep    FF12_SHUFSWEEP */
#define FF12_DEF_CENV         1    /* --cenv         FF12_CENV */
#define FF12_DEF_CENVN        1    /* --cenvn        FF12_CENVN (2026-10-25: native env textures; golden 2 628 -> 608 s) */
#ifndef HLE_VITA
#define FF12_DEF_UPSKIP       1    /* --upskip       FF12_UPSKIP (2026-10-24; the Vita: 2, below) */
#endif
#define FF12_DEF_RTCOVER      1    /* --rtcover      FF12_RTCOVER (2026-10-25: golden 2 693 -> 628 s) */
#define FF12_DEF_POSTN        0    /* --postn        FF12_POSTN (target writes flushed by target, merged; exact) */
#ifndef HLE_VITA
#define FF12_DEF_CLUTATLAS    0    /* --clutatlas    FF12_CLUTATLAS (palettes per vertex in an atlas; exact; the Vita: 2) */
#endif
#ifdef HLE_VITA                    /* --cchar        FF12_CCHAR (C4 M1: characters skinned on the GPU; 2026-10-27 the */
#define FF12_DEF_CCHAR       1    /* Vita: golden 2 f7200 (opening area) -2.5 %; a few hundred px/frame differ, user QA OK; */
#else                             /* the host keeps 0, the exact reference) */
#define FF12_DEF_CCHAR       0
#endif
#ifndef HLE_VITA
#define FF12_DEF_CCHAR3      0    /* --cchar3       FF12_CCHAR3 (C4 M3a: the builder's static REF data stored; the Vita: 1) */
#endif
#define FF12_DEF_CCHAR3B     0    /* --cchar3b      FF12_CCHAR3B (C4 M3b: the builder's chunks compacted at the kick) */
#ifndef HLE_VITA
#define FF12_DEF_VIF1CUT     0    /* --vif1cut      FF12_VIF1CUT (the VIF1 thread's work cut, exact; bits: ff12_cchar3.h) */
#endif
#ifndef HLE_VITA
#define FF12_DEF_FXMEMO      0    /* --fxmemo       FF12_FXMEMO (menufx: dst-independent effect batches drawn once, kept; exact;
                                     the Vita: 1) */
#endif
#define FF12_DEF_UICACHE     0    /* --uicache      FF12_UICACHE (the UI / effects / env IMAGE data stored, ff12_cchar3.h) */
#ifdef HLE_VITA                    /* --rbdefer      FF12_RBDEFER (read-backs for transfers deferred as debts until read; */
#define FF12_DEF_RBDEFER     1    /* exact; 2026-10-27 device golden 3 f2700 / f7500 -7 %; the host keeps 0) */
#else
#define FF12_DEF_RBDEFER     0
#endif
#ifdef HLE_VITA                    /* --dofrt        FF12_DOFRT (the DOF downsample into a private target; exact by */
#define FF12_DEF_DOFRT       2    /* FF12_DOFRT_CHECK; 2026-10-27 device golden 3 f2700 / f7500 -19 / -18 %, 16 shots; */
                                  /* 2 since 2026-10-31: native bilinear DOF, user: looks way better, speed equal */
#else                             /* identical; the host keeps 0) */
#define FF12_DEF_DOFRT       0
#endif
#ifndef HLE_VITA
#define FF12_DEF_C3L         0    /* --c3l          FF12_C3L (with --c3 2: 1 the 128 x 128 light masks in the atlas too, 2 and the 256 x 256 one; approximate) */
#endif
#define FF12_DEF_CLUTBOX     0    /* --clutbox      FF12_CLUTBOX (a CSM1 CLUT load flushes only a batch that can draw on its pages; exact) */
#ifndef HLE_VITA
#define FF12_DEF_LAZYUP      0    /* --lazyup       FF12_LAZYUP (bits: 1 a transfer flushes the queued batch only on its pages, 2 direct
                                     updates by a layout index; exact) */
#endif
#ifdef HLE_VITA                    /* --texfilt      FF12_TEXFILT (TEX1's bilinear honoured; bits: ff12_gpu.h). 2026-10-31 */
#define FF12_DEF_TEXFILT     1    /* the Vita: 1 (user: characters, UI and text look right with it; bit 2, bilinear on */
#else                             /* UI the game samples nearest, is not the PS2's intent: off); the host keeps 0, the */
#define FF12_DEF_TEXFILT     0    /* point-sampled reference */
#endif
#ifdef HLE_VITA
#define FF12_DEF_TFROWS      2    /* licboard 2026-11-01: Vita default (menu replay license board 25.8 -> 48.4 %) */
#else
#define FF12_DEF_TFROWS      0    /* --tfrows       FF12_TFROWS (licboard: a bilinear CLUT-atlas batch holds up to N rows, 2..4,
                                     the sceGxm back-end's P8 view per row; 0: one row a batch) */
#endif
#ifdef HLE_VITA                    /* --tf4          FF12_TF4 (tf4tap 2026-11-03: the texfilt 4-tap cases by the sampler) */
#define FF12_DEF_TF4         7    /* bits: ff12_tf4.h. Device g5 Remora f14100-15900 58.0 -> 63.6 %, 4-tap draws 11.4k -> ~0 */
#else                             /* host frames byte-identical, qc 26/26 exact with 7 */
#define FF12_DEF_TF4         0
#endif
#define FF12_DEF_DSTENCIL    0    /* --dstencil     FF12_DSTENCIL (the dest-alpha soft shadows on the GPU's stencil buffer; stagefx 2026-11-02:
                                       stays 0 - device golden 2 fight 64.3 % with 0, 63.7 % with 1 (3 runs each, the run's stencil
                                       clears); host frames identical either way) */
#define FF12_DEF_CLUTNAT     0    /* --clutnat      FF12_CLUTNAT (native env batches kept over GS CLUT loads; exact) */
#define FF12_DEF_GAMESPEED   0    /* --gamespeed N[@F] FF12_GAMESPEED (logic steps per render in the field from vblank F;
                                     a measurement switch: replays desync; work/frameskip/FRAMESKIP.md) */
#ifdef HLE_VITA                    /* --menu30 N     FF12_MENU30 (lane MENU30, work/menu30/MENU30.md: in the menu states every
                                      other frame call undrawn, logic as at 60 fps; 1 = only with --rtclock, so plain goldens /
                                      benchmarks are untouched. 2026-12-10 device ABBA fast mode, play args: bd menus 90-95 ->
                                      99 % game, g14 board f12300-12800 73 -> 82 %, burst f12400-12700 59 -> 76 %; plain (2) bd
                                      +4.4 / +8.2, g14 +9.5 / +11.3; host: RAM per call and drawn frames identical) */
#define FF12_DEF_MENU30      1
#else
#define FF12_DEF_MENU30      0
#endif
#ifdef HLE_VITA                    /* --m30gs N      FF12_M30GS (lane M30GS, work/batch28/M30GS.md: --menu30's undrawn calls'
                                      native UI records (UIS sprites, UIP runs, ui_verts runs) take only their GS state - no
                                      vertices, no draw call; bit 1; bit 2 also no palette lookup (owed CLUT loads stay owed);
                                      bit 4 parked on branch m30gs-bit4. Exact: host RAM per call, GS
                                      state per vblank, frames identical (bd, g14, g7 pause); device shots 15/15 identical.
                                      2026-12-13 device ABBA fast mode: user's session board f54000-64800 178.3 -> 173.0 s
                                      (-3.0 %); g14 --menu30 2 burst f12400-12700 76.0 -> 78.2; bd flat (98 %)) */
#define FF12_DEF_M30GS       3
#else
#define FF12_DEF_M30GS       0
#endif
#define FF12_DEF_CATCHUP     0    /* --catchup K    FF12_CATCHUP (up to K logic steps per render by the VBlanks elapsed:
                                     frameskip; with the core's --rtclock 1; work/frameskip/FRAMESKIP.md) */
#define FF12_DEF_SILH        0    /* --silh         FF12_SILH (with --cchar 1: the light masks' caster silhouettes from the arena) */
#ifndef HLE_VITA
#define FF12_DEF_SHUFHLE     0    /* --shufhle      FF12_SHUFHLE (the light masks' shuffle-sweep kicks made natively; exact) */
#endif
#ifndef HLE_VITA
#define FF12_DEF_UINATIVE    0    /* --uinative     FF12_UINATIVE (the UI sprite expander family's packets: CLUT loads
                                     owed and named, tags decoded in one go; exact) */
#endif
#ifndef HLE_VITA
#define FF12_DEF_N2RN        0    /* --n2rn        FF12_N2RN (render mode 2 also for the renormalising skin images; the shader normalises) */
#endif
#ifdef HLE_VITA                    /* --c3           FF12_C3: the Vita only (approximate shadows; the host stays */
#define FF12_DEF_C3           2    /* the exact reference for qc) (2026-10-24) */
#define FF12_DEF_NCULL        5    /* --ncull        (2026-10-26: native env cull, exact; golden 2 windows -6 %; the */
#define FF12_DEF_CLUTFAST     1    /* --clutfast     FF12_CLUTFAST  user's play check; the host keeps the original) */
/* 2026-10-27, the user's OK after device A/Bs (exact: device picture checks / host compares; the host keeps the
   original paths as the exact reference): */
#define FF12_DEF_RCLIP       32    /* --rclip   (scissors on 32-pixel edges by the region clip; golden 3 f7000 -28 %) */
#define FF12_DEF_ENVATE       1    /* --envate  (env alpha tests that cannot fail left out; f7000 -10 %) */
#define FF12_DEF_CUTZ       384    /* --cutz 384 (+256 lane CUTZ2 2026-12-04: the lit env items' never-passing first passes too; exact, g9 shots
                                      identical; g9 effects +0.8 3/3, fight +0.2, Mateus / g14 / g13 flat) --cutz 128 (lane CUTZ 2026-12-04: first passes of env runs whose alpha test can never
                                      pass not drawn; exact, shots identical; Nabudis +4.0 / +5.7, King Bomb +1.8 / +3.3, 3/3) */
#define FF12_DEF_HREP         1    /* --hrep    (REPEAT by the sampler for env batches; f7000 -9 %) */
#define FF12_DEF_CLUTATLAS    2    /* --clutatlas FF12_CLUTATLAS (license board 14.8 -> 41.9 %, with --upskip 2) */
#define FF12_DEF_UPSKIP       2    /* --upskip    FF12_UPSKIP */
#define FF12_DEF_FXMEMO       1    /* --fxmemo    FF12_FXMEMO (menu blur drawn once; menu 17 -> 58 %) */
/* 2026-10-27, the user's OK (golden 2 windows -2.8 % / -1.5 %; device dialog shots clean - --uicache, not these, made
   the dialog flicker): */
#define FF12_DEF_DMAOFF       1    /* --dmaoff  (the cenv sample hash cheaper) */
#define FF12_DEF_CCHAR3       0    /* --cchar3 (2026-11-01 chars: the builder's output goes as --nchar 3 records; this store is not built on the Vita) */
/* 2026-10-27 night, device A/Bs (bridge fight f12915-15515 2 rounds; cutscene / golden 3 windows neutral): */
#define FF12_DEF_GLYPHBATCH   2    /* --glyphbatch (HUD glyph runs one batch; fight -0.8 %, 8 shots identical) */
#define FF12_DEF_LAZYUP       2    /* --lazyup  (direct updates by layout index; fight -6.8 %, 3 rounds; exact) */
#define FF12_DEF_C3L          2    /* --c3l     2026-12-09 user "lmask indistinguishable": the 128 masks too (with --c3pg 1; LMASK2: Garuda +7.7, Daedalus +5.0, MQ intro +4.4, Vayne +1.9; guards flat). Was 3 (the 256 mask only; fight 30.8 -> 33.6 %; shadow edges <= 6 levels) */
#define FF12_DEF_N2RN         1    /* --n2rn    (renormalising skins on mode 2; golden 3 f7500 27.1 -> 29.6 %, f2700 +3 %; user QA OK) */
#define FF12_DEF_UINATIVE     1    /* --uinative (UI expander packets in one go; menu 59.3 -> 64.2 %, license board 40.1 -> 43.4 %; 6 shots identical) */
#define FF12_DEF_TWOPASS2     7    /* --twopass2 (2026-10-28 device: GPU busy -5..-9 %, hall -4 %, opening -2 %; 4 fight shots identical; user watched; fight1 2026-11-03: + bit 4, the strict second pass plain: shots identical, g5 crash-and-burn +2 %) */
#define FF12_DEF_SHUFHLE      2    /* --shufhle (light-mask sweep native; needs core safept; device bridge CS 48.7 -> 50.6 %, exact) */
#define FF12_DEF_CCHAR3B      0    /* --cchar3b (2026-11-01 chars: not built on the Vita - records only; was 1: C4 M3b: character DMA chunks compacted at kick time; exact; device golden 2 3 rounds: opening 50.5 -> 51.0 %, bridge CS 51.7 -> 52.3, fight 41.4 -> 41.7; crowds expected more) */
#define FF12_DEF_TEXSNAP      1    /* --texsnap (font-cache pages kept by their pending sequence; exact; device golden 2 3 rounds: fight 41.6 -> 42.1 %, others neutral) */
#define FF12_DEF_VIF1CUT     31    /* --vif1cut (VIF1-thread cuts, exact; device 3 rounds: g2 opening 43.6 -> 45.7 %, f8600 57.1 -> 58.4, g3 f2700 41.4 -> 44.4, hall 34.8 -> 35.9; zone change 2053 shots identical) */
#define FF12_DEF_BCEXT        1    /* --bcext (env cull box codes by the clip forms' extents, exact; device golden 4 3 rounds: Estersand f4600-7300 46.7 -> 50.7 %, East Gate 50.5 -> 51.5, town crowd 39.7 -> 40.2; golden 2 opening 51.6 -> 52.7, f8600 57.0 -> 59.5, bridge CS 52.4 -> 54.2, fight 42.5 -> 42.7; device checks g4/g2 0 mismatches) */
#define FF12_DEF_NCSP         3    /* --ncsp (with --bcext 1 in the A/B above) */
#define FF12_DEF_NATX         1    /* --natx (device golden 4 3 rounds: crowds 41.4 -> 42.6 / 39.8 -> 41.2 %, field +1 %; golden 2 neutral; device check 1.38 M calls 0 different) */
#define FF12_DEF_NENV         1    /* --nenv (device g4/g2 3 rounds: field 52.2 -> 58.0 %, East Gate +6.9 %, town +6.3 %, g2 bridge CS +9.9 %, fight +5.6 %) */
#define FF12_DEF_NVIS      1866    /* --nvis (crowd4: 1866 = 1024 | 512 | 256 | 64 | 8 | 2, the flat visibility, item-loop shadows, nodes compared when touched; work/crowd4/CROWD4.md. Was 106: native cull, ncull2: golden 4 field +8.5 %, whole +4.4 %, crowds -0.8 / -1.2 %) */
#define FF12_DEF_NCHAR        3    /* --nchar (2026-11-01 chars: 3, the builder's output as draw records, work/chars/CHARS.md; the only form built on the Vita. Was 1: device g4, 3 B runs vs main 4be8a20 baselines: crowds 44.4 -> 50.2 %, 42.8 -> 48.2 %; g2 opening +10 %, fight +6.6 %) */
#define FF12_DEF_NCHARTEX     1    /* --nchartex (with --nchar 1 above) */
#define FF12_DEF_NCHARRING    0    /* --ncharring (with --nchar 1 above) */
#define FF12_DEF_NFAM       767    /* --nfam (with --nfast 29: device golden 4 B vs bases, crowds +9.0 / +9.3 %, field +2 %) */
#define FF12_DEF_NFAST      509    /* 509 since 2026-11-04 (nanim2: native path A, time 0; NOTE: not bit-exact as a whole - bit 0 is the NEON bones, approximate; device fights not slower: g5 f13500-16000 71.4 vs 71.0, g2 f12990-15312 67.0 vs 66.5); 253 since 2026-10-31 (crowd2: +fast pose sampling 32, native blends 64, object update 128); was 29: --nfast (NEON bones, native key decoders, fast family, native libvu0; eeprof f2300 / f7800 62.4 -> 56.8 / 65.6 -> 59.6 ms) */
#define FF12_DEF_C3LAZY       8    /* --c3lazy N (crowd2, work/crowd2/CROWD2.md: 8 with --nfast 253: g4 crowds +3.5 / +4.9 %) */
#define FF12_DEF_NHALF        0    /* --nhalf (crowd3: off until the user's QA) */
#define FF12_DEF_NANIM        20545 /* --nanim (exact native bones + animation; device g4 3 rounds: crowds +1.2 / +1.7 / +2.4 %, field flat) */
#else
#define FF12_DEF_DMAOFF       0
#define FF12_DEF_RCLIP        0
#define FF12_DEF_ENVATE       0
#define FF12_DEF_CUTZ         0
#define FF12_DEF_HREP         0
#define FF12_DEF_C3           0
#define FF12_DEF_NCULL        0
#define FF12_DEF_CLUTFAST     0
#endif
#ifdef HLE_VITA                    /* gsfight 2026-11-01: device g2 fight 52.5 -> 56.4 %, g5 Remora +6 % */
#define FF12_DEF_SHUFREC 1
#else
#define FF12_DEF_SHUFREC      0    /* --shufrec  FF12_SHUFREC (vu1fx: --shufhle 2's quiet sweep copies to the VIF1 side as one DIRECT a run) */
#endif
#ifdef HLE_VITA                    /* gsfight 2026-11-01: device g2 fight 52.5 -> 56.4 %, g5 Remora +6 % */
#define FF12_DEF_B2CPY 1
#else
#define FF12_DEF_B2CPY        0    /* --b2cpy    FF12_B2CPY (gsfight: B2's fast flush while lazy GPU copies are live) */
#endif
#ifdef HLE_VITA                    /* gsfight 2026-11-01: device g2 fight 52.5 -> 56.4 %, g5 Remora +6 % */
#define FF12_DEF_B2SWAP 1
#else
#define FF12_DEF_B2SWAP       0    /* --b2swap   FF12_B2SWAP (gsfight: B2's fast flush across a named env texture change) */
#endif
#define FF12_DEF_E4RINGS      0    /* --e4rings  FF12_E4RINGS (gsfight, effects: E4 soft shadows with at most N rings) */
/* --e4rec N FF12_E4REC (e4rec 2026-11-02, ff12_e4rec.h): the E4 soft shadows from the native program (unit ccf5) to
   the GS side as a record (no GIF packets, no GS-model vertex kicks, no flush per pass); 2 also on the stencil without
   clears; 3 as 2 with two kinds of pass a draw (two-sided stencil); 9 diagnostic: no shadows. 0 off */
#ifdef HLE_VITA                    /* (the Vita: the record only - 0 is taken as the default there. 1 (exact) - 3 differs on the
                                      device (two-sided stencil), 2 / 3 measured no wall gain over 1) */
#define FF12_DEF_E4REC        1
#else
#define FF12_DEF_E4REC        0
#endif
/* --v1rec N (water 2026-11-04; ff12_e4rec.h): the water's translated programs' kicks as E4 records (GS side: no GIF walk);
   bits 1 surface, 2 ripples; exact */
#define FF12_DEF_V1REC        0
/* --e4n N FF12_E4N (lane RIBE4 2026-12-01, ff12_nfx.c; effects rule, not exact): E4 soft shadows with at most N rings in the record build; 0 off */
#ifdef HLE_VITA                    /* (Vita default 2026-12-01: g14 +1.7 pt 3/3, g13 +0.6, device shots indistinguishable, max 41 levels on shadow edges) */
#define FF12_DEF_E4N          2   /* re-enabled 2026-12-02 after lane E4NFIX (per-record state resync): device shots King Bomb x6 / g13 x6 no bar, diff max 7-16 vs --e4n 0; g14 77.0 -> 77.9 */
#else
#define FF12_DEF_E4N          0
#endif
/* --rib N FF12_RIB (lane RIBE4, ff12_nrib.c; effects rule): the fire ribbons' strip program as STRIPT records; 0 off */
#define FF12_DEF_RIB          0
#ifdef HLE_VITA
#define FF12_DEF_WGPU         3   /* --wgpu (2026-11-26, user asked for the Firemane waves back): GPU waves + off-screen cull; looks like the original; g9 fight -0.59 pt vs flat (original -2.76) */
#else
#define FF12_DEF_WGPU         0   /* --wgpu (wgpu 2026-11-26, ff12_nwater.c; not exact, effects rule): 1 the water surface's waves on the GPU (vs_water) */
#endif
#ifdef HLE_VITA
#define FF12_DEF_WG2          7   /* --wg2 Vita default 2026-11-27 (lane W2: g9 fight 67.0 -> 67.7 %, = flat water; exact vs --wgpu 3) */
#else
#define FF12_DEF_WG2          0   /* --wg2 (lane W2 2026-11-26, ff12_nwater.c; exact vs --wgpu 3): the water calls' GS-side cost cut */
#endif
#define FF12_DEF_WDIRECT      0   /* --wdirect (water, ff12_nwater.c; EXPERIMENTAL, host frames wrong: effects after the water missing): the native water surface's strips as render mode 1 native calls */
#ifdef HLE_VITA                    /* user QA 2026-11-10: looks more correct; device g9 fight (with --ncunk 1) 42.6 -> 45.5 % */
#define FF12_DEF_WFLAT        1
#else
#define FF12_DEF_WFLAT        0
#endif
/* (FF12_DEF_WFLAT) --wflat N (wflat 2026-11-06; ff12_nwater.c; NOT exact by design): the water surface flat (no waves) and drawn as blocks of N cells (1 = 8); 0 the program */
#ifdef HLE_VITA                    /* gsfight 2026-11-01: device g2 fight 52.5 -> 56.4 %, g5 Remora +6 % */
#define FF12_DEF_E3SKIP 1
#else
#define FF12_DEF_E3SKIP       0    /* --e3skip   FF12_E3SKIP (gsfight: EFFECTS_CENSUS E3's unread post copies not drawn) */
#endif
#ifdef HLE_VITA                    /* gsfight 2026-11-01: device g2 fight 52.5 -> 56.4 %, g5 Remora +6 % */
#define FF12_DEF_SHUFFAST 1
#else
#define FF12_DEF_SHUFFAST     0    /* --shuffast FF12_SHUFFAST (gsfight: --c3 2's swallowed sweep copies taken before trx_start) */
#endif
#ifdef HLE_VITA                    /* --ncut FF12_NCUT (ncut 2026-10-31: device g5 hallway 65.8 -> 77.1 %, whole +4 %) */
#define FF12_DEF_NCUT         3
#else
#define FF12_DEF_NCUT         0
#endif
#ifdef HLE_VITA                    /* 2026-10-31 device g5: hallway 41.0 -> 65.7 %, Remora 37.9 -> 47.8 %, whole +15 % */
#define FF12_DEF_N2B4         15
#else
#define FF12_DEF_N2B4         0    /* --n2b4     FF12_N2B4 (vu1fx: render mode 2's four-matrix skinning images natively; bits 1 plain, 2 renormalising, 4 culling renormalising) */
#endif
#define FF12_DEF_NFX          19   /* (vu1split 2026-11-05: 512 the water surface off again: its translation is faster, g9 3+3 35.9 vs 35.7 %) --nfx      FF12_NFX (stagefx: the effect VU1 programs natively, by translated unit; bits: ff12_nfx.c. 19 = f8ee1c56's
                                       clipped triangles 1 + E4 2 + 0c40b5e1's sprites 16: the ones faster than the translation on the Vita (device
                                       VIF1PROF); their translations are not linked on the Vita (pack.toml vita_ldflags). 4 8 32 64 128 256 are exact
                                       but slower on the Vita (registers kept in memory a step): a choice, the translation stays */
/* --envsub FF12_ENVSUB (crowd3 2026-11-01): 1 an env (kind 3) record whose key equals the queued batch's joins it as a
   run with its own uniforms (one flush, one draw per run) instead of a flush of its own; 2 also the VIF1 side keeps such
   items in one record (uniform runs after its refs: golden 6 records -70 %); exact (both platforms) */
#define FF12_DEF_ENVSUB       2
/* --nglow FF12_NGLOW (glow1 2026-11-02): env items with flag bit 7 (VU1 entry 0x300, the lit plain loop: Rabanastre's lamp
   glows) drawn natively by --nenv 1 (lit on the game thread, VU-exact) instead of the original env pass; 0 = as before */
#define FF12_DEF_NENVTEX1     1   /* --nenvtex1 (water 2026-11-04): the native env pass sets TEX1 bilinear (ff12_nenv.c) */
#define FF12_DEF_M1LIST       0   /* --m1list (water 2026-11-04, ff12_nenv.c): lit env items' strips to B2 as triangle lists; device g9 2+2: 37.6 off vs 36.9 on -> off */
#ifdef HLE_VITA                    /* device g9 3+3 vs main b7477afd: 44.9 -> 45.1 %, VIF1 busy 79 -> 67 %; shots pixel-identical */
#define FF12_DEF_LITFAST      15  /* --litfast (envrec 2026-11-11, ff12_nenv.c): lit env items: 1 NEON colour, 2 strip runs to B2, 4 4-wide NEON lighting, 8 prefetch */
#else
#define FF12_DEF_LITFAST      0
#endif
#ifdef HLE_VITA                    /* device g9 3+3: f9000-13000 44.7 -> 46.6 %, VIF1 66 -> 59 %; shots pixel-identical; g7/g12 neutral */
#define FF12_DEF_ENVGPU       1   /* --envgpu (envgpu2 2026-11-12, ff12_nenv.c): lit env items drawn from kept GPU meshes, lit in the vertex shader */
#else
#define FF12_DEF_ENVGPU       0
#endif
#define FF12_DEF_ENVGPUMB     4   /* --envgpumb: the lit arena (MB; full: every lit mesh dropped and sent again as drawn) */
#ifdef HLE_VITA                    /* device g9 3+3: 45.3 -> 45.5 % (f9000-13000 44.7 -> 45.1), B ahead in every pair; shots pixel-identical */
#define FF12_DEF_CHARREC      1   /* --charrec (charrec 2026-11-11, ff12_gpu.c): character batches drawn with the last full flushes' kept states */
#else
#define FF12_DEF_CHARREC      0
#endif
#ifdef HLE_VITA                    /* device g9 3+3: f9000-13000 46.4 -> 49.2 %, f13000-17000 44.6 -> 48.0 %; g12 74.7 -> 77.3 %; shots pixel-identical, host check 0 BAD */
#define FF12_DEF_FCNAME       1   /* --fcname (fontx 2026-11-13, ff12_gpu.c): fontcache pages kept by their texpool content name */
#else
#define FF12_DEF_FCNAME       0
#endif
#define FF12_DEF_NGLOW        3   /* bits: 1 the bit-7 glows, 2 (water 2026-11-04) the items lit by a type-5 point light (entry 0x798) */
#define FF12_DEF_NGLOSS       3   /* --ngloss (lane NGLOSS 2026-12-09, ff12_nenv.c): flag-bit-8 env items (the floors' gloss, entries 0x480 / 0x600) native - same depth as the floor under them (bug FLOOR) */
#define FF12_DEF_HYBORD       2   /* --hybord (lane HYBORD 2026-12-09, ff12_nenv.c): bits: 1 (debug, off: no visible change in g16 / floor card / strahl, and it cannot fix GS-path vs native depth on coplanar layers) items left to the original drawn in the pass's list order (the record split around them), 2 T8 / T4 env textures narrower than TEX0 native (g16 / floor card / strahl texture fallbacks) */
/* --charbatch N (charbatch 2026-11-03): the characters' sub-draws drawn from their chunks' indices in the character
   memory (no copies a batch) and, on sceGxm, from uniform blocks of our own (a sub-draw's vertex block written once for
   both alpha-test passes, no reserves); 0 = as before (the A/B switch). Exact */
#define FF12_DEF_CHARBATCH    1
/* --envbatch N (envbatch 2026-11-03): the environment items' (--cenv, render mode 1) sub-draws on sceGxm drawn from uniform blocks of
   our own, as --charbatch does for the characters; 0 = as before (the A/B switch). Exact */
#define FF12_DEF_ENVBATCH     FF12_DEF_ENVBATCH_V   /* (the Vita 1 since batch 2, the host 0: see above) */
/* --loudfb N (loudfb, 2026-11-02; ff12_loudfb.h): fallback counters that move show on the Vita's screen in magenta for
   ~5 s and are logged with their frame (LOUDFB lines); 2 lists every counter that is not 0. Display only (no guest
   state). The Vita: 1 (playtesting); the host: 0 */
#ifdef HLE_VITA
#define FF12_DEF_LOUDFB       1
#else
#define FF12_DEF_LOUDFB       0
#endif

/* --fmv N (fmv, 2026-11-02; vita/ff12_fmv.c, work/fmv/FMV.md): the Vita plays the game's movies from their port-time
   conversion (ux0:data/ps2rc/<pack>/movie/mov_<trailer>.mp4) with sceAvPlayer, picture and sound; 0 the game's black
   picture as before. Display / sound only (no guest state, no virtual time). The host has no player (always black) */
#define FF12_DEF_FMV          1

/* --pinkfb N (pinkfb, 2026-11-02; ff12_loudfb.h): draws that went through a fallback are tinted magenta on screen (a
   bit mask: 1 decided in the GPU layer / back-end, 2 decided upstream - the original ran). 0 everywhere by default: the
   picture and the cost are exactly as without it */
#define FF12_DEF_PINKFB       0
/* --texloop N FF12_TEXLOOP (dissolve 2026-11-03, ff12_gs.c gif_fast_tex): PATH1 packed tags that write TEX0 in their
   loops (a sprite per loop) take the fast path, a TEX0 equal to the last that would load the same CLUT again left out
   (exact): the title / new-game dissolve's smoke sprites become one run a packet instead of a register at a time, a
   draw per triangle and a CLUT load per sprite. 0: the general path (host only; the Vita takes 0 as 1). Device g5
   f2000-2400 (the dissolve): 49.9 -> 81.9 % (3 + 3 runs, same eboot) */
#ifdef HLE_VITA
#define FF12_DEF_TEXLOOP      1
#else
#define FF12_DEF_TEXLOOP      0
#endif
/* --dmaimg N FF12_DMAIMG (bazaar 2026-11-04, ff12_dmaimg.h): REF'd DIRECT payloads (the UI / font / effects textures'
   GS IMAGE uploads) handed to the VIF1 thread by reference instead of copied into ring 1 by the game thread; core
   writers of guest RAM wait for the VIF1 thread, every reference 2 vblanks old has run by the next vblank's start, a
   reference only while the VIF1 thread keeps up. Exact (device --dmaimg 2: 65 k transfers compared, 0 mismatches; host
   checker: no range changed before vblank +2 in g6 / g8 / g2 / menu / replay 2053). The host keeps 0 (its DMA is
   synchronous) */
/* --ncpf N (raba, bazaar 2026-11-04): --nchar 3's record prefetches the next batch section's chunk samples and bone
   matrices (cache hints only: exact). Device g6 3+3 same eboot: bazaar f11200-12800 77.0 -> 77.6 %, f11500-12500
   74.2 -> 74.8, East End 80.5 -> 81.0, every B above every A there; plaza flat */
#ifdef HLE_VITA
#define FF12_DEF_NCPF         1
#else
#define FF12_DEF_NCPF         0
#endif
/* --nrec N (lane NREC 2026-12-12, work/nrec/NREC.md): the character record build (ncobj_emit) as an in-order job on the
   helper thread (ff12_helper.c async side), joined at the char pass's end; --nrecauto builds in line while VIF1 / GS
   >= 80 %. Exact (host --nrec 2 0 mismatches in ~100k jobs, qc; device --nrec 2 0 / 18,242). Device play args, ABBA,
   build 1212-0208 (pack 95b86c2 + core c5ae417): MQ 20.77 / 21.57 -> 22.22 / 23.30 drawn fps (+7 / +8 %), g9 17.44 /
   17.39 -> 17.44 / 18.47, Mateus 19.14 / 23.87 -> 18.71 / 25.33, Garuda guard 24.31 / 23.79 -> 24.83 / 23.96; MQ plain
   78.7 / 87.0 -> 79.4 / 88.6 %. The host keeps 0 (no helper; --nrec 1 there = the VIF1 side's synchronous claim) */
#ifdef HLE_VITA
#define FF12_DEF_NREC         1
#define FF12_DEF_NENVLOOP    15     /* --nenvloop (lane NENVLOOP 2026-12-13, exact: 1 rotation live-slot map, 2 undrawn x8 skip, 4 lit sample prefetch, 8 output-slot prefetch; eeprof MQ begin 0.28 -> 0.08, g9 lit 0.62/0.80 -> 0.20/0.26 ms a drawn frame; Garuda +2.6/+2.5 %, Mateus +0.5/+5.1 %, MQ plain +0.4 pt, MQ / g9 play within the spread; work/batch28/NENVLOOP.md) */
#else
#define FF12_DEF_NREC         0
#define FF12_DEF_NENVLOOP     0
#endif
#ifdef HLE_VITA
#define FF12_DEF_DMAIMG       1
#else
#define FF12_DEF_DMAIMG       0
#endif
/* --gspath N FF12_GSPATH (gspath 2026-11-05, ff12_gs.c gif_pk_triples, ff12_gpu.c ff12_gpu_pk_run): PATH1 PACKED
   tags of ST RGBAQ XYZF2 / XYZ2 triples read straight into the GPU batch's vertices (no GsVertex between), the ring's
   data prefetched. Bits 1 on, 4 + 8 prefetch, 32 straight into the batch memory (16: debug timing). Exact (qc). 0: as
   before */
#ifdef HLE_VITA
#define FF12_DEF_GSPATH       45   /* (gspath 2026-11-06: device g9 fight 3+3 35.4 -> 38.1 %, g2/g7 flat; exact) */
#else
#define FF12_DEF_GSPATH       0
#endif
/* --dfast N FF12_DFAST (MAPSCR, ff12_gs.c gif_fast_direct): a DIRECT PACKED vertex tag in one go (gs_native_tris), as PATH1's gif_fast_any. 0 off */
#define FF12_DEF_DFAST        1   /* (MAPSCR 2026-12-08: device g14 map f2700-3300 3+3 74.3 -> 79.2 %; shots byte-identical; exact) */
/* --ring2 N FF12_RING2 (ring2 2026-11-06, ff12_gs.c gs_p1c_pack / gs_path1_kick_c, vita/ff12_gfxq.c ff12_gsq_path1): PATH1
   vertex-triple tags travel to the GS thread compact (24 bytes + an ADC byte a vertex instead of 48). Bit 1 on. Exact (qc) */
#ifdef HLE_VITA
#define FF12_DEF_RING2        5    /* (batch 4 R1, 2026-11-19: 1 -> 5, ring 2 of 2 MB so the GS reads records from L2; device 3 interleaved rounds main eboot 1119-0456 vs batch4 eboot 1119-0711 all on (work/batch4/m/rounds.txt): g13 f7500-10500 64.9 -> 65.6 %, g9 f9000-13000 52.7 -> 52.8 %, menu board f2460-2600 54.2 -> 56.1 %, g5 f2000-2400 75.3 -> 75.6 %; device shots g13 / g9 / g12 within main's own run-to-run spread (main vs main 15 px); host qc intro/play/fight/zone 21/21 exact all on. ring2 2026-11-06: bit 0, device g9 fight 3+3 37.7 -> 39.3 %, g7 flat; exact) */
#else
#define FF12_DEF_RING2        0
#endif
/* --ncunk N FF12_NCUNK (ncunk 2026-11-06, ff12_cchar.c nc_xpass): 1 the root-flag strip loop (golden 9's Firemane) drawn
   as render mode 2 plus its extra screen-texture pass on the GPU instead of its VIF codes through the translated
   microcode. 0: as before */
#ifdef HLE_VITA                    /* user QA 2026-11-10: looks more correct; device g9 fight 39.3 -> 42.6 % (3+3) */
#define FF12_DEF_NCUNK        1
#else
#define FF12_DEF_NCUNK        0
#endif

#endif

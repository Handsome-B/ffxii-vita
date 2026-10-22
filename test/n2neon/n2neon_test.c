/* n2neon_test.c - host test of --n2neon (src/ff12_native2.c) on synthetic VU1 memory (no game data):
 *   mode 1 (exact) against the scalar loops (m2_skin, m2_vs2_build): the same bits, the same triangles;
 *   mode 2's NEON kernels (nn_skin_neon, nn_vs2_neon: compiled here against test/n2neon/arm_neon.h, a lane-by-lane
 *   stand-in) against the model the host runs for mode 2 (nn_skin_scalar / nn_vs2_scalar under round to nearest):
 *   the same bits - so the shuffles, transposes and lane choices of the NEON code match the model;
 *   mode 2 against the scalar loops: how far round to nearest moves things (ulps, triangles).
 * Build / run: test/n2neon/run.sh (needs a host build dir for the headers). */
#define __ARM_NEON 1
#include "../../src/ff12_native2.c"
#include <fenv.h>

/* the link's other ends (not reached by the test) */
uint64_t hle_frame;
GsRegs gs_regs;
uint64_t gs_stats[16];
int ff12_gs_fwd, ff12_gpu_on, ff12_v1p_act;
const char *ff12_n2prof_arg;
void ff12_to_gif(int path, const uint8_t *p, uint32_t n) { (void)path; (void)p; (void)n; }
void ff12_to_native_vs(uint64_t prim, const void *u, const void *v, int nv) { (void)prim; (void)u; (void)v; (void)nv; }
void ff12_to_native_vs2(uint64_t prim, const void *u, const void *v, int nv, const uint16_t *i, int ni) { (void)prim; (void)u; (void)v; (void)nv; (void)i; (void)ni; }
int ff12_gpu_native_ok(void) { return 0; }
int ff12_gpu_native2_ok(void) { return 0; }
void gs_gif(int path, const uint8_t *p, uint32_t n) { (void)path; (void)p; (void)n; }
void gs_native_tris(uint64_t prim, int ctxt, const GsVertex *v, int n, const uint8_t *adc) { (void)prim; (void)ctxt; (void)v; (void)n; (void)adc; }
void ff12_v1p_switch(int z) { (void)z; }
int ff12_v1p_enter(int z) { (void)z; return -1; }
void ff12_v1p_leave(int p) { (void)p; }
#include <stdarg.h>
void hle_logf(const char *fmt, ...) { va_list a; va_start(a, fmt); vprintf(fmt, a); va_end(a); }

static uint32_t rs = 12345;
static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static float frand(float a, float b) { return a + (b - a) * (float)(rnd() & 0xFFFF) / 65536.0f; }
static void setf(uint8_t *d, u32 qw, int l, float f) { u32 u; memcpy(&u, &f, 4); qa(d, qw)[l] = u; }
static void seti(uint8_t *d, u32 qw, int l, u32 x) { qa(d, qw)[l] = x; }
/* a float, now and then a special one (a clamp's work: infinity, NaN, denormal, -0) */
static int specials = 1;
static u32 fspec(float a, float b)
{
    u32 k = specials ? rnd() % 64 : 64;
    if (k == 0) return 0x7F800000u | (rnd() & 0x80000000u);
    if (k == 1) return 0x7FC00001u;
    if (k == 2) return 1u + (rnd() & 0x7FFFF);
    if (k == 3) return 0x80000000u;
    float f = frand(a, b);
    u32 u;
    memcpy(&u, &f, 4);
    return u;
}

static uint8_t D0[16384] __attribute__((aligned(16))), D1[16384] __attribute__((aligned(16))),
    D2[16384] __attribute__((aligned(16)));
static int fails;
static uint64_t ulp_words, ulp_max, tri_diff, tri_total, strips_diff, out_diff;

static void skin_case(int bones)
{
    memset(D0, 0, sizeof D0);
    u32 n = 1 + rnd() % 70, in = 100, out = 400, mb = 600, cnt = 1 + rnd() % 40;
    seti(D0, 76, 0, n); seti(D0, 75, 0, in); seti(D0, 77, 0, out); seti(D0, 77, 2, mb); seti(D0, 77, 3, cnt);
    setf(D0, 1, 0, rnd() & 1 ? 1.0f : -1.0f);
    for (u32 k = 0; k < 400; k++) for (int l = 0; l < 4; l++) qa(D0, mb + k)[l] = fspec(-2.0f, 2.0f);
    for (int j = -3; j < (int)n; j++) {
        u32 b = in + 4 * (u32)(j + 0);
        for (int l = 0; l < 4; l++) qa(D0, b)[l] = fspec(-500.0f, 500.0f);
        for (int l = 0; l < 4; l++) qa(D0, b + 1)[l] = (u32)(int32_t)(int16_t)rnd();
        for (int l = 0; l < 4; l++)                /* (an extra vertex: now and then an offset outside the palette) */
            qa(D0, b + 2)[l] = (rnd() & 0xFFFF0000u) | (j < 0 && rnd() % 2 ? 161 + rnd() % 200 : 4 * (rnd() % cnt));
        for (int l = 0; l < 4; l++) qa(D0, b + 3)[l] = fspec(0.0f, 1.0f);
    }
    for (u32 q = out - 8; q < out + 2 * n + 8; q++) for (int l = 0; l < 4; l++) qa(D0, q)[l] = rnd();   /* (w lanes kept) */
    int jmin;
    if (!nn_skin_ok(D0, bones, &jmin)) { printf("skin case refused (bones %d n %u)\n", bones, n); fails++; return; }
    /* mode 1 against the scalar loop */
    memcpy(D1, D0, sizeof D0); memcpy(D2, D0, sizeof D0);
    nn_cur = 1;
    nn_skin_run(D1, bones, jmin, 0);
    m2_skin(D2, bones);
    if (memcmp(D1, D2, sizeof D1)) { printf("skin mode 1 differs from the scalar loop (bones %d n %u)\n", bones, n); fails++; }
    /* mode 2: NEON (round to nearest around it, as the device) against its model */
    memcpy(D1, D0, sizeof D0); memcpy(D2, D0, sizeof D0);
    nn_cur = 2;
    { unsigned c = nn_rn_on(); nn_skin_run(D1, bones, jmin, 0); nn_rn_off(c); }
    nn_skin_run(D2, bones, jmin, 1);
    if (memcmp(D1, D2, sizeof D1)) {
        int shown = 0;
        for (int i = 0; i < 4096; i++) if (((u32 *)D1)[i] != ((u32 *)D2)[i] && shown++ < 4)
            printf("  skin NEON %08x model %08x at qw %d lane %d\n", ((u32 *)D1)[i], ((u32 *)D2)[i], i / 4, i % 4);
        printf("skin mode 2 NEON differs from its model (bones %d n %u)\n", bones, n); fails++;
    }
    /* mode 2 against the scalar loop: the distance (ordinary values only) */
    if (specials) return;
    memcpy(D2, D0, sizeof D0);
    m2_skin(D2, bones);
    for (int i = 0; i < 4096; i++) {
        u32 a = ((u32 *)D1)[i], b = ((u32 *)D2)[i];
        if (a != b) { ulp_words++; uint64_t u = nn_ulp(a, b); if (u > ulp_max) ulp_max = u; }
    }
}

/* a strip: skinned-like positions at pb + 2j, the index table, colours, UVs, the transform (a projection), the box */
static void strip_case(int cull)
{
    memset(D0, 0, sizeof D0);
    u32 nv = 8 + rnd() % 60, n = 3 + rnd() % 120, pb = 300, ib = 520, cb = 700, ub = 800;
    seti(D0, 76, 3, n); seti(D0, 75, 3, ib); seti(D0, 77, 0, pb); seti(D0, 75, 1, cb); seti(D0, 75, 2, ub);
    seti(D0, 0, 1, cull ? 0x80 : 0);
    setf(D0, 0, 3, frand(-0.5f, 0.5f));                        /* depth offset */
    float sx = frand(200.0f, 400.0f), sy = frand(200.0f, 400.0f);
    float M[4][4] = {{sx, 0, 0, 0}, {0, sy, 0, 0}, {frand(1900, 2100), frand(1900, 2100), frand(100, 1000), 1.0f}, {0, 0, frand(-5, 5), 0}};
    M[0][1] = frand(-20, 20); M[1][0] = frand(-20, 20); M[0][3] = frand(-0.05f, 0.05f); M[1][3] = frand(-0.05f, 0.05f);
    for (int i = 0; i < 4; i++) for (int l = 0; l < 4; l++) setf(D0, 57 + (u32)i, l, M[i][l]);
    setf(D0, 28, 0, 4096.0f); setf(D0, 28, 1, 4096.0f); setf(D0, 28, 2, frand(500.0f, 70000.0f));
    seti(D0, 33, 3, 0x8000);
    for (u32 j = 0; j < nv; j++) {
        u32 k = rnd() % 16;
        float z = k == 0 ? -M[3][3] / M[2][3] : frand(-3.0f, 30.0f);   /* (now and then w = 0 exactly) */
        setf(D0, pb + 2 * j, 0, frand(-12.0f, 12.0f) * (k == 1 ? 1e30f : 1.0f));
        setf(D0, pb + 2 * j, 1, frand(-12.0f, 12.0f));
        setf(D0, pb + 2 * j, 2, k == 0 ? 0.0f : z);
        if (k == 0) { setf(D0, pb + 2 * j, 0, 0.0f); setf(D0, pb + 2 * j, 1, 0.0f); }
        for (int l = 0; l < 4; l++) qa(D0, pb + 2 * j + 1)[l] = fspec(-1.0f, 1.0f);
    }
    for (u32 c = 0; c < 64; c++) for (int l = 0; l < 4; l++) { qa(D0, cb + c)[l] = fspec(0.0f, 1.0f); qa(D0, ub + c)[l] = fspec(0.0f, 4.0f); }
    for (u32 v = 0; v < n + 8; v++) {
        seti(D0, ib + v, 0, 2 * (rnd() % nv)); seti(D0, ib + v, 1, rnd() % 64); seti(D0, ib + v, 2, rnd() % 64);
        seti(D0, ib + v, 3, rnd() % 8 == 0 ? 0x8000 : 0);
    }
    Lit lc;
    lit_init(D0, &lc);
    u32 sense = ilw(D0, 0, 1);
    static VtxN2 v1[NN_N], v2[NN_N];
    static uint16_t x1[3 * DV_MAX], x2[3 * DV_MAX];
    uint64_t c1[2] = {0, 0}, c2[2] = {0, 0};
    /* mode 1 against the scalar loop */
    nn_cur = 1; nn_chk = 0;
    int a = nn_vs2_build(D0, &lc, cull, sense, v1, x1, c1);
    int b = m2_vs2_build(D0, &lc, cull, sense, v2, x2, c2);
    if (a != b || memcmp(x1, x2, 2 * (size_t)a) || memcmp(v1, v2, sizeof(VtxN2) * n) || c1[0] != c2[0] || c1[1] != c2[1]) {
        printf("strip mode 1 differs from the scalar loop (cull %d n %u: %d / %d indices)\n", cull, n, a, b); fails++;
    }
    /* mode 2: NEON against its model (phase 1's arrays, the vertices) */
    nn_cur = 2;
    { unsigned c = nn_rn_on(); nn_vs2_neon(D0, &lc, v1); nn_rn_off(c); }
    static uint32_t ci[NN_N], cg[NN_N], cs[NN_N];
    static float cq[NN_N][2];
    memcpy(ci, nn_inm, 4 * n); memcpy(cg, nn_wgt, 4 * n); memcpy(cs, nn_wsl, 4 * n); memcpy(cq, nn_sxy, 8 * n);
    nn_vs2_vertices(D0, &lc, v2, 1);
    int bad = memcmp(v1, v2, sizeof(VtxN2) * n) != 0;
    for (u32 v = 0; v < n; v++)
        if (((ci[v] ^ nn_inm[v]) >> 31) || cg[v] != nn_wgt[v] || cs[v] != nn_wsl[v] ||
            (!cs[v] && (fb(cq[v][0]) != fb(nn_sxy[v][0]) || fb(cq[v][1]) != fb(nn_sxy[v][1])))) {
            if (bad < 4) printf("  strip v %u: NEON in %x w>0 %x slow %x sxy %08x %08x | model %x %x %x %08x %08x\n", v, ci[v] >> 31,
                                cg[v], cs[v], fb(cq[v][0]), fb(cq[v][1]), nn_inm[v] >> 31, nn_wgt[v], nn_wsl[v],
                                fb(nn_sxy[v][0]), fb(nn_sxy[v][1]));
            bad++;
        }
    if (bad) { printf("strip mode 2 NEON differs from its model (cull %d n %u)\n", cull, n); fails++; }
    /* mode 2 against the scalar loop: triangles */
    { unsigned c = nn_rn_on(); nn_vs2_neon(D0, &lc, v1); nn_rn_off(c); }
    if (specials) return;
    uint64_t c3[2] = {0, 0};
    a = nn_vs2_tris(D0, &lc, cull, sense, x1, c3);
    tri_total += (uint64_t)b / 3;
    if (a != b || memcmp(x1, x2, 2 * (size_t)a)) { strips_diff++; tri_diff += (uint64_t)(a > b ? a - b : b - a) / 3; }
}

int main(int argc, char **argv)
{
    int cases = argc > 1 ? atoi(argv[1]) : 2000;
    fesetround(FE_TOWARDZERO);
    _mm_setcsr(_mm_getcsr() | 0x8040);             /* the host's R5900 model: toward zero, flush-to-zero */
    for (int i = 0; i < 2 * cases; i++) {             /* (the second half without special values: the distances) */
        specials = i < cases;
        skin_case(1 + i % 3);
        strip_case(i % 5 == 0);
    }
    printf("n2neon_test: %d cases each: %d failures; mode 2 vs the scalar skinning: %llu words differ, max %llu ulp; "
           "strips with other triangles %llu of %d (%llu of %llu triangles)\n", cases, fails,
           (unsigned long long)ulp_words, (unsigned long long)ulp_max, (unsigned long long)strips_diff, cases,
           (unsigned long long)tri_diff, (unsigned long long)tri_total);
    return fails != 0;
}

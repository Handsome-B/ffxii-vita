/* ff12_gpu_gl.c - the OpenGL ES 2 back-end of the GPU path (ff12_gpu_be.h) on the host (EGL + Mesa); the Vita has
 * src/vita/ff12_gpu_gxm.c. The Cg shader path (HLE_VITA) is the earlier vitaGL back-end's, kept for reference. A render target is a texture + framebuffer
 * object, GS (x, y) at texel (x, y); a depth buffer is a renderbuffer, attached when a draw uses it. */
#ifndef HLE_VITA
#include <stdlib.h>
#include <string.h>
#ifdef HLE_VITA
#include <vitaGL.h>
#else
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <EGL/egl.h>
#endif
#include "hle.h"
#include "hle_prof.h"
#include "ff12_gpu.h"
#include "ff12_gpu_be.h"
#include "ff12_gpu_shaders.h"
#include "ff12_tf4.h"
static int st_on = -1;                             /* --dstencil: depth buffers have a stencil (be_stencil_ok) */

struct BeTex { GLuint tex; int w, h, fmt; void *sim; int scls; uint64_t suse;
               uint32_t wgen, pgen; uint64_t chash, phash; uint8_t *dc; };   /* (--dronce census, ff12_dronce.h; dc: a
                                                      copy of its texels, as the sceGxm back-end's main-memory copy) */

/* debug (host, flick): FF12_HEAPSIM=<twoend> - the Vita's textures heap (ff12_buddy.h, 40 MB) run on this back-end's
   texture calls: be_tex_new / be_tex_free as the sceGxm back-end's, a write into a texture a draw used in the last 2
   vblanks given new memory (the old freed 2 vblanks later: the GPU's lag). Logged every 300 vblanks: used, the largest
   free block, the requests it had no room for (HEAPSIM lines) */
#include "ff12_buddy.h"
static int hs_on = -1;
static Heap hs_heap = {"sim"};
static uint64_t hs_fail, hs_fail_big, hs_new, hs_orph;
static size_t hs_min_largest = (size_t)-1;
typedef struct { void *p; int c; uint64_t f; } HsLater;
static HsLater *hs_later;
static int hs_nl, hs_cl;
static int hs_init(void)
{
    if (hs_on >= 0) return hs_on;
    const char *e = getenv("FF12_HEAPSIM");
    hs_on = e != NULL;
    if (hs_on) {
        hs_heap.base = (uint8_t *)(uintptr_t)0x10000000u;
        hs_heap.size = 40u << 20;
        hs_heap.twoend = atoi(e) > 0;
        LOG("HEAPSIM: on, 40 MB, twoend %d\n", hs_heap.twoend);
    }
    return hs_on;
}
static void hs_reclaim(void)
{
    int w = 0;
    for (int i = 0; i < hs_nl; i++)
        if (hle_frame >= hs_later[i].f + 2) heap_put(&hs_heap, hs_later[i].p, hs_later[i].c);
        else hs_later[w++] = hs_later[i];
    hs_nl = w;
}
static void hs_free(void *p, int c, uint64_t use)
{
    if (!p) return;
    if (use + 2 <= hle_frame) { heap_put(&hs_heap, p, c); return; }
    if (hs_nl == hs_cl) { hs_cl = hs_cl ? hs_cl * 2 : 256; hs_later = realloc(hs_later, (size_t)hs_cl * sizeof *hs_later); }
    hs_later[hs_nl++] = (HsLater){p, c, hle_frame};
}
static void *hs_take(size_t sz, int *c)
{
    hs_reclaim();
    void *p = heap_take(&hs_heap, sz, c);
    if (!p && hs_nl) {                             /* (the Vita: finish, then everything freed) */
        for (int i = 0; i < hs_nl; i++) heap_put(&hs_heap, hs_later[i].p, hs_later[i].c);
        hs_nl = 0;
        p = heap_take(&hs_heap, sz, c);
    }
    if (!p) {
        hs_fail++;
        if (sz >= (1u << 20)) hs_fail_big++;
        static uint64_t said_f = ~0ull;
        if (hle_frame != said_f) {
            said_f = hle_frame;
            LOG("HEAPSIM f%llu: no room for %u KB (%u KB used, largest free %u KB)\n", (unsigned long long)hle_frame,
                (unsigned)(sz >> 10), (unsigned)(hs_heap.used >> 10), (unsigned)(heap_largest(&hs_heap) >> 10));
        }
    }
    return p;
}
static void hs_tick(void)
{
    static uint64_t last;
    size_t lg = heap_largest(&hs_heap);
    if (lg < hs_min_largest) hs_min_largest = lg;
    if (hle_frame < last + 300) return;
    last = hle_frame;
    LOG("HEAPSIM f%llu: %u KB used, largest free %u KB (lowest so far %u KB); textures %llu, given new memory %llu, "
        "no room %llu (1 MB+ %llu)\n", (unsigned long long)hle_frame, (unsigned)(hs_heap.used >> 10),
        (unsigned)(lg >> 10), (unsigned)(hs_min_largest >> 10), (unsigned long long)hs_new, (unsigned long long)hs_orph,
        (unsigned long long)hs_fail, (unsigned long long)hs_fail_big);
}
struct BeRt { GLuint tex, fbo; int w, h; uint32_t do_wg; };
struct BeZb { GLuint rb; };
static int cz_n, cz_in, cz_pr;                     /* --cutz (lane CUTZ): held cut-outs, flushing, census probe channel */
static void cz_flush(int why);
static void cz_frame(void);
static void cz_bind(BeRt *r, BeZb *z);
static void cz_stats(void);
static GLuint cz_prog;                             /* (--cutz census: the probe program and its locations) */
static GLint cz_loc[18], cz_um[4], cz_uo[4];
static uint64_t cz_dbg[4], cz_nev;
/* FF12_ATQCEN=f0:f1 (host census, lane CUTZ2): every alpha-tested draw's FIRST pass under an occlusion query (boolean):
   runs whose first pass wrote nothing (no fragment passed depth and alpha) - what a perfect "cannot pass" proof could
   leave out - by kind (char, render mode 2, native non-env, GS, env) x blend x depth write x pass2; weighted by triangles */
static int aq_on = -1;
static long long aq_f0, aq_f1;
static GLuint aq_q;
static PFNGLGENQUERIESEXTPROC aq_gen;
static PFNGLBEGINQUERYEXTPROC aq_begin_;
static PFNGLENDQUERYEXTPROC aq_end_;
static PFNGLGETQUERYOBJECTUIVEXTPROC aq_get;
static uint64_t aq_n[96][7];                       /* class: draws, runs, runs nothing, triangles, triangles nothing, runs nothing
                                                      even with the depth test off (the alpha test alone), their triangles */
static int aq_cls = -1, aq_any;
static int aq_start(const BeDraw *d, int kind)
{
    if (aq_on < 0) {
        const char *e = getenv("FF12_ATQCEN");
        aq_on = 0;
        if (e && sscanf(e, "%lld:%lld", &aq_f0, &aq_f1) == 2) {
            aq_gen = (PFNGLGENQUERIESEXTPROC)eglGetProcAddress("glGenQueriesEXT");
            aq_begin_ = (PFNGLBEGINQUERYEXTPROC)eglGetProcAddress("glBeginQueryEXT");
            aq_end_ = (PFNGLENDQUERYEXTPROC)eglGetProcAddress("glEndQueryEXT");
            aq_get = (PFNGLGETQUERYOBJECTUIVEXTPROC)eglGetProcAddress("glGetQueryObjectuivEXT");
            if (aq_gen && aq_begin_ && aq_end_ && aq_get) { aq_gen(1, &aq_q); aq_on = 1; }
            LOG("ATQCEN: occlusion queries %s\n", aq_on ? "ready" : "NOT available");
        }
    }
    if (aq_on <= 0 || cz_pr || d->atest[0] <= 0.5f || (long long)hle_frame < aq_f0 || (long long)hle_frame > aq_f1) return 0;
    aq_cls = kind * 16 + (d->blend ? 8 : 0) + (d->zwrite ? 4 : 0) + (d->pass2 & 3);
    aq_n[aq_cls][0]++;
    return 1;
}
static void aq_run_begin(void) { if (aq_cls >= 0) aq_begin_(GL_ANY_SAMPLES_PASSED_EXT, aq_q); }
static void aq_run_end(int tris)
{
    if (aq_cls < 0) return;
    aq_end_(GL_ANY_SAMPLES_PASSED_EXT);
    GLuint r = 1;
    aq_get(aq_q, GL_QUERY_RESULT_EXT, &r);
    aq_n[aq_cls][1]++; aq_n[aq_cls][3] += (uint64_t)tris;
    if (!r) { aq_n[aq_cls][2]++; aq_n[aq_cls][4] += (uint64_t)tris; }
    aq_any = !r;                                   /* (the caller redraws it with the depth test off: aq_alpha_*) */
}
static GLint aq_df; static GLboolean aq_dm, aq_dt, aq_cm[4];
static int aq_alpha_begin(void)                    /* 1: redraw the run now (depth test off, nothing written) */
{
    if (aq_cls < 0 || !aq_any) return 0;
    glGetIntegerv(GL_DEPTH_FUNC, &aq_df); glGetBooleanv(GL_DEPTH_WRITEMASK, &aq_dm); aq_dt = glIsEnabled(GL_DEPTH_TEST);
    glGetBooleanv(GL_COLOR_WRITEMASK, aq_cm);
    glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    aq_begin_(GL_ANY_SAMPLES_PASSED_EXT, aq_q);
    return 1;
}
static void aq_alpha_end(int tris)
{
    aq_end_(GL_ANY_SAMPLES_PASSED_EXT);
    GLuint r = 1;
    aq_get(aq_q, GL_QUERY_RESULT_EXT, &r);
    if (!r) { aq_n[aq_cls][5]++; aq_n[aq_cls][6] += (uint64_t)tris; }
    if (aq_dt) glEnable(GL_DEPTH_TEST);
    glDepthFunc((GLenum)aq_df); glDepthMask(aq_dm); glColorMask(aq_cm[0], aq_cm[1], aq_cm[2], aq_cm[3]);
    aq_any = 0;
}
static void aq_report(void)
{
    static const char *kn[6] = {"char", "mode2", "lit", "GS", "env", "native"};
    for (int c = 0; c < 96; c++) if (aq_n[c][0])
        LOG("ATQCEN f%lld-%lld %-6s blend %d zwrite %d pass2 %d: draws %llu runs %llu, first pass wrote nothing %llu (%.1f %%); triangles %llu, nothing %llu (%.1f %%); "
            "alpha alone never passes: runs %llu, triangles %llu (%.1f %%)\n",
            aq_f0, aq_f1, kn[c / 16], (c >> 3) & 1, (c >> 2) & 1, c & 3, (unsigned long long)aq_n[c][0], (unsigned long long)aq_n[c][1],
            (unsigned long long)aq_n[c][2], aq_n[c][1] ? 100.0 * aq_n[c][2] / aq_n[c][1] : 0.0, (unsigned long long)aq_n[c][3],
            (unsigned long long)aq_n[c][4], aq_n[c][3] ? 100.0 * aq_n[c][4] / aq_n[c][3] : 0.0, (unsigned long long)aq_n[c][5],
            (unsigned long long)aq_n[c][6], aq_n[c][3] ? 100.0 * aq_n[c][6] / aq_n[c][3] : 0.0);
}

/* --dronce (lane MENU3): the host runs ff12_dronce.h as a census only (DO_SIM: nothing held, copied or replayed;
   each hold's would-be end, copies and strips counted in the "GPU --dronce" stats line, --droncelog / DRSEQ lines) */
#include <time.h>
#ifndef ALIGN
#define ALIGN(x, a) (((x) + ((a) - 1)) & ~(size_t)((a) - 1))
#endif
static uint32_t tex_gen_ctr;
static int do_act, do_gl_plain, do_gl_in;
static int do_cool;                                /* (--dronce: displays left of a back-off; ff12_dronce.h) */
enum { DOW_DIFF, DOW_NOGS, DOW_A, DOW_RD, DOW_WR, DOW_FREE, DOW_DISP, DOW_TEX, DOW_SMP, DOW_OFF, DOW_Z, DOW_N };
static uint64_t do_hash(const void *p, size_t n)
{
    const uint8_t *b = p;
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h ^= w; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 32;
    }
    for (; i < n; i++) { h ^= b[i]; h *= 0x100000001B3ull; }
    h ^= h >> 29; h *= 0xC4CEB9FE1A85EC53ull; h ^= h >> 32;
    return h | 1;
}
static uint64_t do_now_us(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u; }
#define DO_NOW() do_now_us()
#define DO_PLAIN() (do_gl_plain)
#define DO_FLUSHQ() do { } while (0)
#define DO_WANT() 1
#define DO_TPAL(t) ((void)(t), (void *)0)
#include "ff12_dronce.h"

#ifdef HLE_VITA
#define VS_TYPE GL_CG_VERTEX_SHADER_EXT
#define FS_TYPE GL_CG_FRAGMENT_SHADER_EXT
#else
#define VS_TYPE GL_VERTEX_SHADER
#define FS_TYPE GL_FRAGMENT_SHADER
#endif
static GLuint prog;
static GLint u_scale, u_tsize, u_toff, u_mode, u_clamp, u_atest, u_afix, u_tex, u_pal, u_palon, u_pidx, u_prt, u_prtsz,
    u_date, u_dtex, u_filt, u_fogc, u_fogon;
/* the native render modes' program (the same fragment shader): its uniform locations, swapped in by use_prog */
static GLuint prog_g, prog_n, prog_n2, prog_r;   /* (prog_r: --glyphbatch, the clamp rectangle per vertex) */
static GLuint prog_a;                              /* --clutatlas: the palette atlas row per vertex */
static GLuint prog_ra;                             /* --glyphbatch 2: both (the row in the rectangle's high bits) */
static GLuint prog_c;                              /* --cchar: render mode 2's shader with the skinning in front */
static GLuint prog_d;                              /* --dofrt 2: the depth of field's shader (BeDraw.dof) */
static GLint ug_fogw;                              /* (--fog 3: prog_g's u_fogw) */
static GLint ud_scale, ud_tex, ud_tsize, ud_toff, ud_mode, ud_dof, ud_dmode;
static GLint loc[9][18], un_m[4], un_cs, un_par, un_xf, un_fog, u2_m[4], u2_l[6], u2_k[7], u2_par, u2_xf;
static GLuint prog_nl;                             /* --envgpu: the lit env vertex shader's program */
static GLuint prog_w;                              /* --wgpu: the water surface's vertex shader's program */
static GLint uw_m[4], uw_xf, uw_wc, uw_w[5];
static const BeWater *dwat;                        /* draw_any's water batch (with u): its uniforms */
static GLint ul_m[4], ul_cs, ul_par, ul_xf, ul_fog, ul_n[3], ul_l[4], ul_lp;
static GLint uc_m[4], uc_l[6], uc_k[7], uc_par, uc_xf, uc_skin, uc_pal, uc_env, uc_clip;
static void use_prog(int native)
{
    GLint *l = loc[native];
    prog = native == 8 ? prog_w : native == 7 ? prog_nl : native == 6 ? prog_ra : native == 5 ? prog_c : native == 4 ? prog_a : native == 3 ? prog_r : native == 2 ? prog_n2 : native ? prog_n : prog_g;
    u_scale = l[0]; u_tsize = l[1]; u_toff = l[2]; u_mode = l[3]; u_clamp = l[4]; u_atest = l[5]; u_afix = l[6];
    u_tex = l[7]; u_pal = l[8]; u_palon = l[9]; u_pidx = l[10]; u_prt = l[11]; u_prtsz = l[12];
    u_date = l[13]; u_dtex = l[14]; u_filt = l[15]; u_fogc = l[16]; u_fogon = l[17];
}
static void get_locs(GLuint p, GLint *l)
{
    static const char *const nm[18] = {"u_scale", "u_tsize", "u_toff", "u_mode", "u_clamp", "u_atest", "u_afix", "u_tex",
                                       "u_pal", "u_palon", "u_pidx", "u_prt", "u_prtsz", "u_date", "u_dtex", "u_filt",
                                       "u_fogc", "u_fogon"};
    for (int i = 0; i < 18; i++) l[i] = glGetUniformLocation(p, nm[i]);
}
enum { a_pos, a_col, a_stq, a_w };

static GLuint compile(GLenum type, const char *src)
{
    const char *what = type == VS_TYPE ? "vertex" : "fragment";
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = "";
        glGetShaderInfoLog(s, sizeof log, NULL, log);
        LOG("GPU: %s shader compile failed: %s\n", what, log);
        hle_plat_log_flush();
        return 0;
    }
    return s;
}

static void tex_params(void)
{
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

int be_fogw_ok(void) { return ug_fogw >= 0; }   /* (--fog 3: ff12_gpu_be.h) */
const char *be_name(void)
{
    static char n[128];
    snprintf(n, sizeof n, "OpenGL ES: %s, %s", (const char *)glGetString(GL_RENDERER), (const char *)glGetString(GL_VERSION));
    return n;
}

int be_init(void)
{
    if (!ff12_gpu_context()) return 0;
#ifdef HLE_VITA
    const char *vsrc = vs_cg, *fsrc = fs_cg;
#else
    const char *vsrc = vs_src, *fsrc = fs_src;
#endif
    LOG("GPU: compiling the GS shaders\n");
    hle_plat_log_flush();                          /* a crash in the shader compiler must not lose the log */
    GLuint vs = compile(VS_TYPE, vsrc), fs = compile(FS_TYPE, fsrc);
    if (!vs || !fs) {                              /* is it the compiler or the source? a trivial pair says */
#ifdef HLE_VITA
        static const char *tv = "void main(float3 p, float4 out o : POSITION) { o = float4(p, 1.0); }\n";
        static const char *tf = "float4 main() : COLOR { return float4(1.0, 0.0, 0.0, 1.0); }\n";
#else
        static const char *tv = "attribute vec3 p; void main() { gl_Position = vec4(p, 1.0); }\n";
        static const char *tf = "void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n";
#endif
        GLuint a = compile(VS_TYPE, tv), b = compile(FS_TYPE, tf);
        LOG("GPU: a trivial shader pair compiles: vertex %s, fragment %s - the GS shaders stay off (software drawing)\n",
            a ? "yes" : "NO", b ? "yes" : "NO");
        hle_plat_log_flush();
        return 0;
    }
    LOG("GPU: linking\n");
    hle_plat_log_flush();
    prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glBindAttribLocation(prog, a_pos, "a_pos");
    glBindAttribLocation(prog, a_col, "a_col");
    glBindAttribLocation(prog, a_stq, "a_stq");
    glBindAttribLocation(prog, a_w, "a_w");
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] = "";
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
        LOG("GPU: shader link failed: %s\n", log);
        hle_plat_log_flush();
        return 0;
    }
    prog_g = prog;
    get_locs(prog_g, loc[0]);
    ug_fogw = glGetUniformLocation(prog_g, "u_fogw");
    {   /* the native render modes' vertex shader with the same fragment shader (optional) */
        GLuint vn = compile(VS_TYPE, vs_native_src);
        if (vn) {
            prog_n = glCreateProgram();
            glAttachShader(prog_n, vn);
            glAttachShader(prog_n, fs);
            glBindAttribLocation(prog_n, 0, "a_pos");
            glBindAttribLocation(prog_n, 1, "a_col");
            glBindAttribLocation(prog_n, 2, "a_st");
            glLinkProgram(prog_n);
            GLint okn = 0;
            glGetProgramiv(prog_n, GL_LINK_STATUS, &okn);
            if (!okn) prog_n = 0;
            else {
                get_locs(prog_n, loc[1]);
                const char *mn[4] = {"u_m0", "u_m1", "u_m2", "u_m3"};
                for (int i = 0; i < 4; i++) un_m[i] = glGetUniformLocation(prog_n, mn[i]);
                un_cs = glGetUniformLocation(prog_n, "u_cs");
                un_par = glGetUniformLocation(prog_n, "u_par");
                un_xf = glGetUniformLocation(prog_n, "u_xf");
                un_fog = glGetUniformLocation(prog_n, "u_fog");
            }
            GLuint fz = prog_n ? compile(GL_FRAGMENT_SHADER, "precision mediump float;\nvoid main() { gl_FragColor = vec4(1.5 / 255.0); }\n") : 0;
            if (fz) {                              /* (--cutz census: the native vertex shader, +1/255 out) */
                cz_prog = glCreateProgram();
                glAttachShader(cz_prog, vn);
                glAttachShader(cz_prog, fz);
                glBindAttribLocation(cz_prog, 0, "a_pos");
                glBindAttribLocation(cz_prog, 1, "a_col");
                glBindAttribLocation(cz_prog, 2, "a_st");
                glLinkProgram(cz_prog);
                GLint okz = 0;
                glGetProgramiv(cz_prog, GL_LINK_STATUS, &okz);
                if (!okz) cz_prog = 0;
                else {
                    get_locs(cz_prog, cz_loc);
                    const char *mn[4] = {"u_m0", "u_m1", "u_m2", "u_m3"};
                    for (int i = 0; i < 4; i++) cz_um[i] = glGetUniformLocation(cz_prog, mn[i]);
                    cz_uo[0] = glGetUniformLocation(cz_prog, "u_cs");
                    cz_uo[1] = glGetUniformLocation(cz_prog, "u_par");
                    cz_uo[2] = glGetUniformLocation(cz_prog, "u_xf");
                    cz_uo[3] = glGetUniformLocation(cz_prog, "u_fog");
                }
            }
        }
        LOG("GPU: native vertex shader %s\n", prog_n ? "ready" : "NOT available");
        { const char *ex = (const char *)glGetString(GL_EXTENSIONS); LOG("GPU GL: occlusion query boolean %s (renderer %s)\n", ex && strstr(ex, "GL_EXT_occlusion_query_boolean") ? "yes" : "no", (const char *)glGetString(GL_RENDERER)); }
    }
    {   /* --envgpu: the lit env vertex shader with the same fragment shader (optional) */
        GLuint vl = prog_n ? compile(VS_TYPE, vs_nlit_src) : 0;
        if (vl) {
            prog_nl = glCreateProgram();
            glAttachShader(prog_nl, vl);
            glAttachShader(prog_nl, fs);
            glBindAttribLocation(prog_nl, 0, "a_pos");
            glBindAttribLocation(prog_nl, 1, "a_nrm");
            glBindAttribLocation(prog_nl, 2, "a_col");
            glBindAttribLocation(prog_nl, 3, "a_st");
            glLinkProgram(prog_nl);
            GLint okl = 0;
            glGetProgramiv(prog_nl, GL_LINK_STATUS, &okl);
            if (!okl) prog_nl = 0;
            else {
                get_locs(prog_nl, loc[7]);
                char nm[8];
                for (int i = 0; i < 4; i++) { snprintf(nm, sizeof nm, "u_m%d", i); ul_m[i] = glGetUniformLocation(prog_nl, nm); }
                for (int i = 0; i < 3; i++) { snprintf(nm, sizeof nm, "u_n%d", i); ul_n[i] = glGetUniformLocation(prog_nl, nm); }
                for (int i = 0; i < 4; i++) { snprintf(nm, sizeof nm, "u_l%d", i); ul_l[i] = glGetUniformLocation(prog_nl, nm); }
                ul_cs = glGetUniformLocation(prog_nl, "u_cs");
                ul_par = glGetUniformLocation(prog_nl, "u_par");
                ul_xf = glGetUniformLocation(prog_nl, "u_xf");
                ul_fog = glGetUniformLocation(prog_nl, "u_fog");
                ul_lp = glGetUniformLocation(prog_nl, "u_lp");
            }
        }
        LOG("GPU: lit env vertex shader (--envgpu) %s\n", prog_nl ? "ready" : "NOT available");
    }
    {   /* --wgpu: the water surface's vertex shader with the same fragment shader (optional) */
        GLuint vw = prog_n && ff12_wgpu_want() ? compile(VS_TYPE, vs_water_src) : 0;
        if (vw) {
            prog_w = glCreateProgram();
            glAttachShader(prog_w, vw);
            glAttachShader(prog_w, fs);
            glBindAttribLocation(prog_w, 0, "a_pos");
            glBindAttribLocation(prog_w, 1, "a_col");
            glBindAttribLocation(prog_w, 2, "a_st");
            glLinkProgram(prog_w);
            GLint okw = 0;
            glGetProgramiv(prog_w, GL_LINK_STATUS, &okw);
            if (!okw) prog_w = 0;
            else {
                get_locs(prog_w, loc[8]);
                char nm[8];
                for (int i = 0; i < 4; i++) { snprintf(nm, sizeof nm, "u_m%d", i); uw_m[i] = glGetUniformLocation(prog_w, nm); }
                for (int i = 0; i < 5; i++) { snprintf(nm, sizeof nm, "u_w%d", i); uw_w[i] = glGetUniformLocation(prog_w, nm); }
                uw_xf = glGetUniformLocation(prog_w, "u_xf");
                uw_wc = glGetUniformLocation(prog_w, "u_wc");
            }
            LOG("GPU: water surface vertex shader (--wgpu) %s\n", prog_w ? "ready" : "NOT available");
        }
    }
    {   /* render mode 2's vertex shader with the same fragment shader (optional) */
        GLuint vn = compile(VS_TYPE, vs_native2_src);
        if (vn) {
            prog_n2 = glCreateProgram();
            glAttachShader(prog_n2, vn);
            glAttachShader(prog_n2, fs);
            glBindAttribLocation(prog_n2, 0, "a_pos");
            glBindAttribLocation(prog_n2, 1, "a_col");
            glBindAttribLocation(prog_n2, 2, "a_st");
            glBindAttribLocation(prog_n2, 3, "a_nrm");
            glLinkProgram(prog_n2);
            GLint okn = 0;
            glGetProgramiv(prog_n2, GL_LINK_STATUS, &okn);
            if (!okn) prog_n2 = 0;
            else {
                char nm[8];
                get_locs(prog_n2, loc[2]);
                for (int i = 0; i < 4; i++) { snprintf(nm, sizeof nm, "u_m%d", i); u2_m[i] = glGetUniformLocation(prog_n2, nm); }
                for (int i = 0; i < 6; i++) { snprintf(nm, sizeof nm, "u_l%d", i); u2_l[i] = glGetUniformLocation(prog_n2, nm); }
                for (int i = 0; i < 7; i++) { snprintf(nm, sizeof nm, "u_k%d", i); u2_k[i] = glGetUniformLocation(prog_n2, nm); }
                u2_par = glGetUniformLocation(prog_n2, "u_par");
                u2_xf = glGetUniformLocation(prog_n2, "u_xf");
            }
        }
        LOG("GPU: render mode 2 vertex shader %s\n", prog_n2 ? "ready" : "NOT available");
    }
    {   /* --cchar: the character vertex shader (render mode 2's with the skinning) with the same fragment shader, and
           render mode 2's drop rule (BeCharSub.clip: OpenGL ES 2 has no user clip plane - v_clip below 0 discarded) */
        static char fsc[16384];
        GLuint vc = compile(VS_TYPE, vs_char_src), fc = 0;
        if (rv_sub(fsc, sizeof fsc, fsrc, "void main() {\n", "varying highp float v_clip;\nvoid main() {\n  if (v_clip < 0.0) discard;\n"))
            fc = compile(FS_TYPE, fsc);
        if (vc && fc) {
            prog_c = glCreateProgram();
            glAttachShader(prog_c, vc);
            glAttachShader(prog_c, fc);
            static const char *const an[6] = {"a_pos", "a_col", "a_st", "a_nrm", "a_bi", "a_w"};
            for (int i = 0; i < 6; i++) glBindAttribLocation(prog_c, (GLuint)i, an[i]);
            glLinkProgram(prog_c);
            GLint okc = 0;
            glGetProgramiv(prog_c, GL_LINK_STATUS, &okc);
            if (!okc) {
                char log[1024] = "";
                glGetProgramInfoLog(prog_c, sizeof log, NULL, log);
                LOG("GPU: character shader link failed: %s\n", log);
                prog_c = 0;
            } else {
                char nm[8];
                get_locs(prog_c, loc[5]);
                for (int i = 0; i < 4; i++) { snprintf(nm, sizeof nm, "u_m%d", i); uc_m[i] = glGetUniformLocation(prog_c, nm); }
                for (int i = 0; i < 6; i++) { snprintf(nm, sizeof nm, "u_l%d", i); uc_l[i] = glGetUniformLocation(prog_c, nm); }
                for (int i = 0; i < 7; i++) { snprintf(nm, sizeof nm, "u_k%d", i); uc_k[i] = glGetUniformLocation(prog_c, nm); }
                uc_par = glGetUniformLocation(prog_c, "u_par");
                uc_xf = glGetUniformLocation(prog_c, "u_xf");
                uc_skin = glGetUniformLocation(prog_c, "u_skin");
                uc_pal = glGetUniformLocation(prog_c, "u_bpal");
                uc_env = glGetUniformLocation(prog_c, "u_env");
                uc_clip = glGetUniformLocation(prog_c, "u_clip");
                if (uc_skin < 0 || uc_pal < 0 || uc_env < 0 || uc_clip < 0) prog_c = 0;
            }
        }
        LOG("GPU: character vertex shader (--cchar) %s\n", prog_c ? "ready" : "NOT available");
    }
    {   /* --glyphbatch: the GS shaders with the clamp rectangle per vertex (optional; only when asked for) */
        extern int ff12_gpu_gb_asked(void);
        static char fr[8192], t[8192];
        if (ff12_gpu_gb_asked() && rv_sub(t, sizeof t, fsrc, "uniform vec4 u_clamp;\n", "varying vec4 v_rc;\n") &&
            rv_sub(fr, sizeof fr, t, "void main() {\n", "void main() {\n" RV_LOCAL_GL)) {
            GLuint vr = compile(VS_TYPE, vs_rv_src), fsr = compile(FS_TYPE, fr);
            if (vr && fsr) {
                prog_r = glCreateProgram();
                glAttachShader(prog_r, vr);
                glAttachShader(prog_r, fsr);
                glBindAttribLocation(prog_r, 0, "a_pos");
                glBindAttribLocation(prog_r, 1, "a_col");
                glBindAttribLocation(prog_r, 2, "a_st");
                glBindAttribLocation(prog_r, 3, "a_rc");
                glLinkProgram(prog_r);
                GLint okr = 0;
                glGetProgramiv(prog_r, GL_LINK_STATUS, &okr);
                if (!okr) prog_r = 0;
                else get_locs(prog_r, loc[3]);
            }
            LOG("GPU: per-vertex clamp shaders (--glyphbatch) %s\n", prog_r ? "ready" : "NOT available");
        }
    }
    {   /* --clutatlas: the GS shaders with the palette atlas row per vertex (optional; only when asked for) */
        extern int ff12_gpu_ca_asked(void);
        static char fa[8192], t[8192];
        if (ff12_gpu_ca_asked()) {
            if (rv_sub(t, sizeof t, fsrc, CA_VAR_GL_FROM, CA_VAR_GL) && rv_sub(fa, sizeof fa, t, CA_PAL_FROM, CA_PAL_GL)) {
                GLuint va = compile(VS_TYPE, vs_atl_src), fsa = compile(FS_TYPE, fa);
                if (va && fsa) {
                    prog_a = glCreateProgram();
                    glAttachShader(prog_a, va);
                    glAttachShader(prog_a, fsa);
                    glBindAttribLocation(prog_a, a_pos, "a_pos");
                    glBindAttribLocation(prog_a, a_col, "a_col");
                    glBindAttribLocation(prog_a, a_stq, "a_stq");
                    glBindAttribLocation(prog_a, a_w, "a_w");
                    glLinkProgram(prog_a);
                    GLint oka = 0;
                    glGetProgramiv(prog_a, GL_LINK_STATUS, &oka);
                    if (!oka) prog_a = 0;
                    else get_locs(prog_a, loc[4]);
                }
            }
            LOG("GPU: palette atlas shaders (--clutatlas) %s\n", prog_a ? "ready" : "NOT available");
        }
    }
    {   /* --glyphbatch 2: the per-vertex clamp with the palette atlas row (both made-overs of the GS fragment shader) */
        extern int ff12_gpu_gb_asked(void), ff12_gpu_ca_asked(void), ff12_gpu_glyphbatch;
        static char f1[8192], f2[8192], f3[8192], f4[8192];
        if (prog_r && prog_a && ff12_gpu_gb_asked() && ff12_gpu_glyphbatch >= 2 && ff12_gpu_ca_asked() &&
            rv_sub(f1, sizeof f1, fsrc, "uniform vec4 u_clamp;\n", "varying vec4 v_rc;\n") &&
            rv_sub(f2, sizeof f2, f1, "void main() {\n", "void main() {\n" RV_LOCAL_GL) &&
            rv_sub(f3, sizeof f3, f2, CA_VAR_GL_FROM, CA_VAR_GL) && rv_sub(f4, sizeof f4, f3, CA_PAL_FROM, CA_PAL_GL)) {
            GLuint vr = compile(VS_TYPE, vs_rvatl_src), fsr = compile(FS_TYPE, f4);
            if (vr && fsr) {
                prog_ra = glCreateProgram();
                glAttachShader(prog_ra, vr);
                glAttachShader(prog_ra, fsr);
                glBindAttribLocation(prog_ra, 0, "a_pos");
                glBindAttribLocation(prog_ra, 1, "a_col");
                glBindAttribLocation(prog_ra, 2, "a_st");
                glBindAttribLocation(prog_ra, 3, "a_rc");
                glLinkProgram(prog_ra);
                GLint okr = 0;
                glGetProgramiv(prog_ra, GL_LINK_STATUS, &okr);
                if (!okr) prog_ra = 0;
                else get_locs(prog_ra, loc[6]);
            }
            LOG("GPU: per-vertex clamp + palette atlas shaders (--glyphbatch 2) %s\n", prog_ra ? "ready" : "NOT available");
        }
    }
    {   /* --dofrt 2: the depth of field's fragment shader with the GS vertex shader (optional; compiled when asked for) */
        extern int ff12_gpu_dofrt_on(void);
        extern int ff12_dofrt;
        GLuint vd = ff12_gpu_dofrt_on() && ff12_dofrt == 2 ? compile(VS_TYPE, vsrc) : 0;
        GLuint fd = vd ? compile(FS_TYPE, fs_dof_src) : 0;
        if (vd && fd) {
            prog_d = glCreateProgram();
            glAttachShader(prog_d, vd);
            glAttachShader(prog_d, fd);
            glBindAttribLocation(prog_d, a_pos, "a_pos");
            glBindAttribLocation(prog_d, a_col, "a_col");
            glBindAttribLocation(prog_d, a_stq, "a_stq");
            glBindAttribLocation(prog_d, a_w, "a_w");
            glLinkProgram(prog_d);
            GLint okd = 0;
            glGetProgramiv(prog_d, GL_LINK_STATUS, &okd);
            if (!okd) prog_d = 0;
            else {
                ud_scale = glGetUniformLocation(prog_d, "u_scale"); ud_tex = glGetUniformLocation(prog_d, "u_tex");
                ud_tsize = glGetUniformLocation(prog_d, "u_tsize"); ud_toff = glGetUniformLocation(prog_d, "u_toff");
                ud_mode = glGetUniformLocation(prog_d, "u_mode"); ud_dof = glGetUniformLocation(prog_d, "u_dof");
                ud_dmode = glGetUniformLocation(prog_d, "u_dmode");
            }
        }
        if (vd) LOG("GPU: depth of field shader (--dofrt 2) %s\n", prog_d ? "ready" : "NOT available");
    }
    u_scale = glGetUniformLocation(prog, "u_scale");
    u_tsize = glGetUniformLocation(prog, "u_tsize");
    u_toff = glGetUniformLocation(prog, "u_toff");
    u_mode = glGetUniformLocation(prog, "u_mode");
    u_clamp = glGetUniformLocation(prog, "u_clamp");
    u_atest = glGetUniformLocation(prog, "u_atest");
    u_afix = glGetUniformLocation(prog, "u_afix");
    u_tex = glGetUniformLocation(prog, "u_tex");
    u_pal = glGetUniformLocation(prog, "u_pal");
    u_palon = glGetUniformLocation(prog, "u_palon");
    u_pidx = glGetUniformLocation(prog, "u_pidx");
    u_prt = glGetUniformLocation(prog, "u_prt");
    u_prtsz = glGetUniformLocation(prog, "u_prtsz");
    u_date = glGetUniformLocation(prog, "u_date");
    u_dtex = glGetUniformLocation(prog, "u_dtex");
    u_filt = glGetUniformLocation(prog, "u_filt");
    u_fogc = glGetUniformLocation(prog, "u_fogc");
    u_fogon = glGetUniformLocation(prog, "u_fogon");
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    return 1;
}

/* ------------------------------------------------------------------ textures */
BeTex *be_tex_new(int w, int h, int fmt, const void *px)
{
    BeTex *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->w = w; t->h = h; t->fmt = fmt;
    glGenTextures(1, &t->tex);
    glBindTexture(GL_TEXTURE_2D, t->tex);
    tex_params();
    GLenum f = fmt == BE_L8 ? GL_LUMINANCE : GL_RGBA;
    glTexImage2D(GL_TEXTURE_2D, 0, f, w, h, 0, f, GL_UNSIGNED_BYTE, px);
    if (DO_LOGW) LOG("DRONCE f%llu: texture new %dx%d fmt %d px %d from %p\n", (unsigned long long)hle_frame, w, h, fmt, px != NULL,
                     __builtin_return_address(0));
    if (ff12_dronce) {                             /* (--dronce census: identity, a copy of the texels, their hash) */
        const size_t tb = (size_t)w * h * (fmt == BE_RGBA8 ? 4 : 1);
        t->wgen = ++tex_gen_ctr;
        t->dc = calloc(1, tb);
        if (t->dc && px) memcpy(t->dc, px, tb);
        if (do_act && t->dc && tb <= (1u << 20)) t->chash = do_hash(t->dc, tb);
    }
    if (hs_init()) { t->sim = hs_take(BUDDY_ALIGN((size_t)w, 8) * h * (fmt == BE_RGBA8 ? 4 : 1), &t->scls); hs_new++; }
    return t;
}

BeTex *be_tex_new_mip(int w, int h, int fmt, int levels, const void *const *lv)
{
    (void)levels;
    return be_tex_new(w, h, fmt, lv[0]);           /* (the host draws level 0: --envmip is the sceGxm back-end's) */
}

void be_tex_write(BeTex *t, int x, int y, int w, int h, const void *px)
{
    if (cz_n) cz_flush(2);                         /* (--cutz) */
    if (ff12_dronce && t->dc) {                    /* (--dronce census: a write of the same texels changes nothing - the
                                                      sceGxm back-end's --twsame; else the copy follows, its hash anew) */
        const int bpp = t->fmt == BE_RGBA8 ? 4 : 1;
        int same = 1;
        for (int r = 0; r < h && same; r++)
            same = !memcmp(t->dc + ((size_t)(y + r) * t->w + x) * bpp, (const uint8_t *)px + (size_t)r * w * bpp, (size_t)w * bpp);
        if (same) return;
        if (do_act) do_tex_ev(t);
        for (int r = 0; r < h; r++)
            memcpy(t->dc + ((size_t)(y + r) * t->w + x) * bpp, (const uint8_t *)px + (size_t)r * w * bpp, (size_t)w * bpp);
        const size_t tb = (size_t)t->w * t->h * bpp;
        t->chash = do_act && tb <= (1u << 20) ? do_hash(t->dc, tb) : 0;
    } else if (do_act) { do_tex_ev(t); t->chash = 0; }
    t->wgen = ++tex_gen_ctr;
    if (hs_on > 0 && t->sim && t->suse + 2 > hle_frame && t->suse) {   /* (a draw may still read it: new memory) */
        int c;
        void *n = hs_take(BUDDY_ALIGN((size_t)t->w, 8) * t->h * (t->fmt == BE_RGBA8 ? 4 : 1), &c);
        if (n) { hs_free(t->sim, t->scls, t->suse); t->sim = n; t->scls = c; t->suse = 0; hs_orph++; }
    }
    glBindTexture(GL_TEXTURE_2D, t->tex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, t->fmt == BE_L8 ? GL_LUMINANCE : GL_RGBA, GL_UNSIGNED_BYTE, px);
}

int be_tex_ok(const BeTex *t) { return t != NULL; }
void be_tex_free(BeTex *t)
{
    if (!t) return;
    if (cz_n) cz_flush(2);                         /* (--cutz) */
    if (do_act && !do_tex_free(t)) do_tex_ev(t);   /* (--dronce census) */
    free(t->dc);
    if (hs_on > 0) hs_free(t->sim, t->scls, t->suse);
    glDeleteTextures(1, &t->tex);
    free(t);
}

/* ------------------------------------------------------------------ render targets */
BeRt *be_rt_new(int w, int h)
{
    /* host test (CRASH1214): FF12_RTMAXW=<w>: a target wider than w is not made (NULL), as the sceGxm back-end's
       be_rt_new fails when its 24 MB target heap is full - the failure path, testable on the PC */
    static int maxw = -1;
    if (maxw < 0) { const char *e = getenv("FF12_RTMAXW"); maxw = e ? atoi(e) : 0; }
    if (maxw > 0 && w > maxw) { LOG("GPU: render target %dx%d not made (FF12_RTMAXW %d)\n", w, h, maxw); return NULL; }
    BeRt *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    r->w = w; r->h = h;
    glGenTextures(1, &r->tex);
    glBindTexture(GL_TEXTURE_2D, r->tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    tex_params();
    glGenFramebuffers(1, &r->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, r->tex, 0);
    return r;
}

static uint32_t sc_epoch = 1;                      /* (--scshare: displays so far, as the sceGxm back-end) */
static const BeRt *sc_of;
static uint32_t sc_ep;
static float sc_dirty[4] = {1e9f, 1e9f, -1e9f, -1e9f};   /* (--scshare: drawn into sc_of since its copy) */
void be_rt_free(BeRt *r)
{
    if (cz_n) cz_flush(3);                         /* (--cutz) */
    if (sc_of == r) sc_of = NULL;
    if (!r) return;
    if (do_act) do_rt_ev(r, DOW_FREE);
    glDeleteFramebuffers(1, &r->fbo);
    glDeleteTextures(1, &r->tex);
    free(r);
}

uintptr_t be_rt_handle(BeRt *r)
{
    if (cz_n) cz_flush(1);                         /* (--cutz: before the display) */
    cz_frame();
    if (do_act) do_rt_ev(r, DOW_DISP);
    if (++sc_epoch == 0) sc_epoch = 1;
    if (ff12_dronce) do_frame();
    return r->tex;
}

static void set_attribs(const Vtx *v)
{
    glEnableVertexAttribArray(a_pos);
    glEnableVertexAttribArray(a_col);
    glEnableVertexAttribArray(a_stq);
    glEnableVertexAttribArray(a_w);
    glVertexAttribPointer(a_pos, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), &v[0].x);
    glVertexAttribPointer(a_col, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Vtx), &v[0].c[0]);
    glVertexAttribPointer(a_stq, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), &v[0].s);
    glVertexAttribPointer(a_w, 1, GL_FLOAT, GL_FALSE, sizeof(Vtx), &v[0].w);
}

/* --rtsync 0: a rectangle drawn into the target through a scratch texture. vitaGL may give a texture new storage when
   it is written while a framebuffer uses it (glTexSubImage2D is copy-on-write), so the target's texture is only drawn
   into (writing it directly made two frame buffers drift apart on the Vita: the flickering copyright line) */
static GLuint blit_tex;
static int blit_w, blit_h;
static void rt_blit(BeRt *r, int x0, int y0, int w, int h, const uint32_t *px)
{
    if (!blit_tex) {
        glGenTextures(1, &blit_tex);
        glBindTexture(GL_TEXTURE_2D, blit_tex);
        tex_params();
    }
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, blit_tex);
    if (w != blit_w || h != blit_h) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
        blit_w = w; blit_h = h;
    } else glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0);
    if (st_on > 0) { glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, 0); glDisable(GL_STENCIL_TEST); }
    glViewport(0, 0, r->w, r->h);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_FALSE);
    glUseProgram(prog);
    glUniform2f(u_scale, 2.0f / (float)r->w, 2.0f / (float)r->h);
    glUniform1i(u_tex, 0);
    glUniform4f(u_tsize, (float)w, (float)h, (float)w, (float)h);
    glUniform4f(u_toff, 0, 0, 128.0f, 1.0f);       /* the alpha is in the / 128 domain already */
    glUniform4f(u_mode, 1.0f, 1.0f, 1.0f, 5.0f);   /* DECAL with alpha, texel coordinates, clamp */
    glUniform4f(u_atest, 0, 0, 0, 0);
    glUniform1f(u_afix, -1.0f);
    glUniform1f(u_palon, 0.0f);
    glUniform4f(u_date, 0, 0, 0, 0);
    glUniform1f(u_filt, 0.0f);
    glUniform1f(u_fogon, 0.0f);
    if (prog == prog_g) glUniform1f(ug_fogw, 0.0f);
    float X0 = (float)x0, Y0 = (float)y0, X1 = (float)(x0 + w), Y1 = (float)(y0 + h), W = (float)w, H = (float)h;
    Vtx q[6] = {{X0, Y0, 0, {255, 255, 255, 128}, 0, 0, 1, 1.0f}, {X1, Y0, 0, {255, 255, 255, 128}, W, 0, 1, 1.0f},
                {X0, Y1, 0, {255, 255, 255, 128}, 0, H, 1, 1.0f}, {X1, Y0, 0, {255, 255, 255, 128}, W, 0, 1, 1.0f},
                {X1, Y1, 0, {255, 255, 255, 128}, W, H, 1, 1.0f}, {X0, Y1, 0, {255, 255, 255, 128}, 0, H, 1, 1.0f}};
    set_attribs(q);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

static int wr_direct;                              /* methods 1 / 2: the texture written, then attached again */
void be_rt_write_begin(BeRt *r) { (void)r; wr_direct = 0; if (cz_n) cz_flush(3); }

void be_rt_write(BeRt *r, int x, int y, int w, int h, const uint32_t *px)
{
    if (!r) return;                                /* (CRASH1214: as the GXM back-end) */
    if (do_act) do_rt_ev(r, DOW_WR);
    if (cz_n) cz_flush(3);                         /* (--cutz) */
    if (sc_of == r) { sc_dirty[0] = sc_dirty[1] = 0.0f; sc_dirty[2] = (float)r->w; sc_dirty[3] = (float)r->h; }   /* (--scshare) */
    if (ff12_gpu_rtsync == 0) { rt_blit(r, x, y, w, h, px); return; }
    if (!wr_direct) {
        if (ff12_gpu_rtsync == 1) glFinish();      /* the GPU's drawing into it is complete */
        glBindTexture(GL_TEXTURE_2D, r->tex);
        wr_direct = 1;
    }
    glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px);
}

void be_rt_write_end(BeRt *r)
{
    if (!wr_direct) return;
    wr_direct = 0;                                 /* vitaGL may have given the texture new storage */
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, r->tex, 0);
}

int be_rt_busy(BeRt *r) { (void)r; return 0; }
/* --qkgs 2 (lane QKGS; see the sceGxm back-end): GL has no epochs - the read itself waits */
uint32_t be_rt_submit(BeRt *r) { return r ? 1u : 0u; }
void be_rt_read(BeRt *r, int x, int y, int w, int h, uint32_t *px);
int be_rt_read_ep(BeRt *r, uint32_t ep, int x, int y, int w, int h, uint32_t *px, int wait_us)
{
    (void)ep; (void)wait_us;
    if (!r) return 0;
    be_rt_read(r, x, y, w, h, px);
    return 1;
}

void be_rt_read(BeRt *r, int x, int y, int w, int h, uint32_t *px)
{
    if (do_act) do_rt_ev(r, DOW_RD);
    if (cz_n) cz_flush(3);                         /* (--cutz) */
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glReadPixels(x, y, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px);
}

/* --dstencil: depth buffers with a stencil (24-bit depth as before, 8-bit stencil), attached as both (st_on above) */
int be_stencil_ok(void)
{
#if defined(GL_DEPTH24_STENCIL8_OES) || defined(GL_DEPTH24_STENCIL8)
    if (st_on < 0) { extern int ff12_e4rec_on(void); st_on = ff12_gpu_dstencil_on() || ff12_e4rec_on() == 2 || ff12_e4rec_on() == 3; }   /* (--e4rec 2) */
    return st_on;
#else
    return 0;
#endif
}
BeZb *be_zb_new(int w, int h)
{
    BeZb *z = calloc(1, sizeof *z);
    if (!z) return NULL;
    glGenRenderbuffers(1, &z->rb);
    glBindRenderbuffer(GL_RENDERBUFFER, z->rb);
#if defined(GL_DEPTH24_STENCIL8_OES)
    if (be_stencil_ok()) { glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8_OES, w, h); return z; }
#elif defined(GL_DEPTH24_STENCIL8)
    if (be_stencil_ok()) { glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h); return z; }
#endif
#if defined(GL_DEPTH_COMPONENT24_OES)
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24_OES, w, h);
#elif defined(GL_DEPTH_COMPONENT24)
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
#else
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, w, h);
#endif
    return z;
}

/* ------------------------------------------------------------------ drawing */
static GLenum bf(int f)
{
    switch (f) {
    case BF_ZERO: return GL_ZERO;
    case BF_ONE: return GL_ONE;
    case BF_SRC_ALPHA: return GL_SRC_ALPHA;
    case BF_INV_SRC_ALPHA: return GL_ONE_MINUS_SRC_ALPHA;
    case BF_DST_ALPHA: return GL_DST_ALPHA;
    case BF_INV_DST_ALPHA: return GL_ONE_MINUS_DST_ALPHA;
    default: return GL_DST_COLOR;
    }
}

void be_stats(void)
{
    do_stats();
    if (aq_on > 0) aq_report();
    cz_stats();
    if (tf4_n[0]) LOG("GPU GL --tf4 %d: filtered draws with a wrapping axis %llu: clamped (no wrap proven) %llu, range unknown %llu, two periods %llu\n",
                      ff12_tf4_on(), (unsigned long long)tf4_n[0], (unsigned long long)tf4_n[1], (unsigned long long)tf4_n[2],
                      (unsigned long long)tf4_n[3]);
    if (tf4_ee[0]) LOG("UI6 U1: --tf4 ranges with the early stop %llu, stopped early %llu, triangles not walked %llu of %llu\n",
                       (unsigned long long)tf4_ee[0], (unsigned long long)tf4_ee[1], (unsigned long long)tf4_ee[2], (unsigned long long)tf4_ee[3]);
    if (tf4_gpt) LOG("GPU GL --tf4: atlas batches given a P8 view per row (2..4 rows from the vertices) %llu\n", (unsigned long long)tf4_gpt);
}

static void draw_any(const BeDraw *d, const Vtx *v, int n, const VtxN *vn, const uint16_t *idx, int ni, const BeNative *u);
static const VtxN2 *dv2;                           /* draw_any's render-mode-2 batch (with du2) */
static const BeNative2 *du2;
static const VtxL *dvl;                            /* --envgpu: draw_any's lit batch (with u, dlit): its vertices */
static const BeLit *dlit;
static const VtxC *dvc;                            /* --cchar: draw_any's character batch (with du2): the arena, */
static const BeCharSub *dsub;                      /* its sub-draws */
static int dnsub;
static uint64_t do_gl_f = ~0ull;
static void do_gl_tick(const BeDraw *d, const void *v, int nv, const uint16_t *idx, int n)   /* (--dronce census: the host
                                                      shows no frames - the first rectangle overwrite after a new vblank
                                                      stands for the display before it) */
{
    if (hle_frame == do_gl_f) return;
    if (do_act) {
        BeDraw nd;
        int16_t g[4];
        if (!v || !d->rt || !do_norm(d, &nd) || !do_over(&nd, d->rt, (const Vtx *)v, nv, idx, n, g)) return;
        do_rt_ev(NULL, DOW_DISP);
    }
    do_gl_f = hle_frame;
    do_frame();
}
static void do_gl_hook(const BeDraw *d, const void *v, int nv, const uint16_t *idx, int n)   /* (--dronce census) */
{
    const BeDraw *dp = d;
    do_gl_plain = 1;
    (void)do_hook(&dp, v, (size_t)(nv > 0 ? nv : 0) * sizeof(Vtx), idx, n, NULL, 0);
    do_gl_plain = 0;
}
void be_draw(const BeDraw *d, const Vtx *v, int n)
{
    if (__builtin_expect(ff12_dronce, 0)) do_gl_tick(d, v, n, NULL, n);
    if (do_act && n > 0) do_gl_hook(d, v, n, NULL, n);
    do_gl_in++; draw_any(d, v, n, NULL, NULL, 0, NULL); do_gl_in--;
}
void be_draw_i(const BeDraw *d, const Vtx *v, int nv, const uint16_t *idx, int ni)
{
    if (__builtin_expect(ff12_dronce, 0)) do_gl_tick(d, v, nv, idx, ni);
    if (do_act && ni > 0) do_gl_hook(d, v, nv, idx, ni);
    do_gl_in++; draw_any(d, v, 0, NULL, idx, ni, NULL); do_gl_in--;
}
int be_native_ok(void) { return prog_n != 0; }
int be_water_ok(void) { return prog_w != 0; }
void be_draw_water(const BeDraw *d, const BeNative *u, const BeWater *w, const VtxN *v, int nv, const uint16_t *idx, int ni)
{
    if (!prog_w || nv <= 0 || ni <= 0 || !u || !w) return;
    dwat = w;
    draw_any(d, NULL, 0, v, idx, ni, u);
    dwat = NULL;
}
/* --wg2 1 (W2a): the sub-draws as kind 6's one draw (GL: the same vertices and indices as before, built here from the
   16-byte wave words and each sub-draw's grid sums - the GS side's part is what is checked on the host) */
int be_water2_ok(void) { return prog_w != 0; }
void be_draw_water2(const BeDraw *d, const BeNative *u, const BeWater *w, const void *v, int nv, const BeWaterSub *s, int ns)
{
    static VtxN *vb;
    static uint16_t *ib;
    static int vcap, icap;
    if (!prog_w || nv <= 0 || ns <= 0 || !u || !w) return;
    int ni = 0;
    for (int k = 0; k < ns; k++) ni += 6 * (s[k].rows - 1) * (s[k].cols - 1);
    if (nv > vcap) { VtxN *n = realloc(vb, (size_t)nv * sizeof *vb); if (!n) return; vb = n; vcap = nv; }
    if (ni > icap) { uint16_t *n = realloc(ib, (size_t)ni * sizeof *ib); if (!n) return; ib = n; icap = ni; }
    const uint32_t *hq = v;
    uint16_t *x = ib;
    for (int k = 0; k < ns; k++) {
        const int rows = s[k].rows, cols = s[k].cols, base = (int)s[k].v0;
        for (int i = 0; i < rows * cols; i++) {
            const uint32_t *q = hq + 4 * (base + i);
            const int r = (int)(q[3] & 255), c = (int)((q[3] >> 8) & 255);
            float hv[3];
            memcpy(hv, q, 12);
            VtxN *o = &vb[base + i];
            o->x = s[k].g[r][0]; o->y = hv[0]; o->z = s[k].g[c][1]; o->w = 1.0f;
            o->c[0] = (uint8_t)r; o->c[1] = (uint8_t)c; o->c[2] = o->c[3] = 0;
            o->s = hv[1]; o->t = hv[2]; o->q = 1.0f;
        }
        for (int r = 0; r + 1 < rows; r++)
            for (int c = 0; c + 1 < cols; c++) {
                const uint16_t o0 = (uint16_t)(base + r * cols + c), n0 = (uint16_t)(o0 + cols);
                x[0] = o0; x[1] = n0; x[2] = (uint16_t)(o0 + 1);
                x[3] = n0; x[4] = (uint16_t)(o0 + 1); x[5] = (uint16_t)(n0 + 1);
                x += 6;
            }
    }
    be_draw_water(d, u, w, vb, nv, ib, ni);
}
/* --sv7 1: the sub-draws converted here, as vs_strip7 makes them (the GS path's window-coordinate vertices, W 1; the box
   test's dropped triangles left out of the list), and drawn as one GS-vertex draw (the host checks the GS side's part) */
int be_strip7_ok(void) { return prog != 0; }
void be_draw_strip7(const BeDraw *d, const BeNative *u, const void *v, int nv, const uint16_t *idx, int ni, const BeS7Sub *s, int ns)
{
    static Vtx *vb;
    static uint8_t *vin;
    static uint16_t *ib;
    static int vcap, icap;
    if (!prog || nv <= 0 || ni <= 0 || ns <= 0 || !u || !idx) return;
    if (nv > vcap) { Vtx *n = realloc(vb, (size_t)nv * sizeof *vb); uint8_t *m = realloc(vin, (size_t)nv); if (!n || !m) return; vb = n; vin = m; vcap = nv; }
    if (ni > icap) { uint16_t *n = realloc(ib, (size_t)ni * sizeof *ib); if (!n) return; ib = n; icap = ni; }
    int no = 0;
    for (int k = 0; k < ns; k++) {
        const BeS7Sub *b = &s[k];
        for (uint32_t i = 0; i < b->nv; i++) {
            const float *r = (const float *)(const void *)((const uint8_t *)v + 48u * (b->v0 + i));   /* (st 0-2, col 4-7, xyz 8-10) */
            float p[4];
            for (int l = 0; l < 4; l++) p[l] = b->m[l] * r[8] + b->m[4 + l] * r[9] + b->m[8 + l] * r[10] + b->m[12 + l];
            const float iw = p[3] != 0.0f ? 1.0f / p[3] : 0.0f;
            const float sx = p[0] * iw, sy = p[1] * iw, sz = p[2] * iw;
            const int in = p[3] != 0.0f && sx > 0.0f && sy > 0.0f && sz > 0.0f && sx < b->box[0] && sy < b->box[1] && sz < b->box[2];
            Vtx *o = &vb[b->v0 + i];
            vin[b->v0 + i] = (uint8_t)in;
            o->x = sx + u->xf[2] - u->xf[0]; o->y = sy + u->xf[2] - u->xf[1];
            o->z = floorf(sz) * u->xf[3];
            for (int l = 0; l < 4; l++) {
                float c = r[4 + l] * b->cs[l];
                c = c > 0.0f ? c : 0.0f;
                c = c < 255.0f ? c : 255.0f;
                o->c[l] = (uint8_t)c;
            }
            o->s = (r[0] + b->par[0]) * iw; o->t = (r[1] + b->par[1]) * iw; o->q = r[2] * iw; o->w = 1.0f;
            if (b->par[2] != 0.0f || b->par[3] != 0.0f) {   /* (--sv8: unit f42f's ST from the screen position) */
                o->s = (r[0] + b->par[0] + b->par[2] * sx) * iw; o->t = (r[1] + b->par[1] + b->par[3] * sy) * iw;
            }
        }
        for (uint32_t t = 0; t + 2 < b->ni + 0u; t += 3) {
            const uint16_t *x = idx + b->i0 + t;
            const uint32_t a0 = b->v0 + x[0], a1 = b->v0 + x[1], a2 = b->v0 + x[2];
            if (!vin[a0] || !vin[a1] || !vin[a2]) continue;
            ib[no++] = (uint16_t)a0; ib[no++] = (uint16_t)a1; ib[no++] = (uint16_t)a2;
        }
    }
    if (no) be_draw_i(d, vb, nv, ib, no);
}
/* --mflush 16 (lane MFUSE): the host twin draws each call's two passes in order (pass 1: ALPHA 0x44, (Cs - Cd) As + Cd;
   pass 2: 0x48, Cs As + Cd) as GS-vertex draws - the GS path's picture exactly, so host frames check the VIF1 / GS /
   batch plumbing; the fused blend itself is the sceGxm back-end's */
int be_fuse_ok(void) { return prog != 0; }
void be_draw_fuse(const BeDraw *d, const BeNative *u, const VtxF *v, int nv, const uint16_t *idx, int ni, const int *cend, int nc)
{
    static Vtx *vb[2];
    static int vcap;
    (void)u;
    if (!prog || nv <= 0 || ni <= 0 || !idx || nc <= 0) return;
    if (nv > vcap) {
        for (int p = 0; p < 2; p++) { Vtx *n = realloc(vb[p], (size_t)nv * sizeof(Vtx)); if (!n) return; vb[p] = n; }
        vcap = nv;
    }
    for (int i = 0; i < nv; i++) {
        Vtx *a = &vb[0][i], *b = &vb[1][i];
        a->x = b->x = v[i].x; a->y = b->y = v[i].y; a->z = b->z = v[i].z;
        memcpy(a->c, v[i].c, 4); memcpy(b->c, v[i].c2, 4);
        a->s = v[i].s; a->t = v[i].t; b->s = v[i].s2; b->t = v[i].t2;
        a->q = b->q = v[i].q; a->w = b->w = 1.0f;
    }
    BeDraw d1 = *d, d2 = *d;
    d1.bsrc = BF_SRC_ALPHA; d1.bdst = BF_INV_SRC_ALPHA;
    d2.bsrc = BF_SRC_ALPHA; d2.bdst = BF_ONE;
    int i0 = 0;
    for (int k = 0; k < nc; k++) {
        const int i1 = cend[k] < ni ? cend[k] : ni;
        if (i1 > i0) { be_draw_i(&d1, vb[0], nv, idx + i0, i1 - i0); be_draw_i(&d2, vb[1], nv, idx + i0, i1 - i0); }
        i0 = i1;
    }
}
/* --mflush 128 (lane MFUSE2): the host twin again draws each call's two passes in order - pass 1 with its texture and
   palette row, pass 2 with tex2 (whole) and its row, as atlas draws (Vtx.w the row, W 1): the GS path's picture exactly,
   so host frames check the records, the palette rows, pass 2's CLUT load and texture lookup and the batch joins */
int be_fuse2_ok(void) { return prog != 0 && prog_a != 0; }
int be_tex_dims_ok(const BeTex *t, int w, int h) { return t && t->w == w && t->h == h; }
void be_draw_fuse2(const BeDraw *d, const BeNative *u, const VtxF *v, int nv, const uint16_t *idx, int ni, const int *cend,
                   int nc, const BeFu2 *f2)
{
    static Vtx *vb[2];
    static int vcap;
    (void)u;
    if (!prog || !prog_a || nv <= 0 || ni <= 0 || !idx || nc <= 0 || !f2 || !f2->tex2 || !d->pal) return;
    if (nv > vcap) {
        for (int p = 0; p < 2; p++) { Vtx *n = realloc(vb[p], (size_t)nv * sizeof(Vtx)); if (!n) return; vb[p] = n; }
        vcap = nv;
    }
    for (int i = 0; i < nv; i++) {
        Vtx *a = &vb[0][i], *b = &vb[1][i];
        a->x = b->x = v[i].x; a->y = b->y = v[i].y; a->z = b->z = v[i].z;
        memcpy(a->c, v[i].c, 4); memcpy(b->c, v[i].c2, 4);
        a->s = v[i].s; a->t = v[i].t; b->s = v[i].s2; b->t = v[i].t2;
        a->q = b->q = v[i].q;
        a->w = (float)f2->row1; b->w = (float)f2->row2;
    }
    BeDraw d1 = *d, d2 = *d;
    d1.bsrc = BF_SRC_ALPHA; d1.bdst = BF_INV_SRC_ALPHA;
    d2.bsrc = BF_SRC_ALPHA; d2.bdst = BF_ONE;
    d1.atl = d2.atl = 1; d1.palon = d2.palon = 1.0f; d1.prow = d2.prow = 0; d1.nprow = d2.nprow = 0;
    d2.tex = f2->tex2; d2.tex_rt = NULL;
    memcpy(d2.tsize, f2->tsize2, sizeof d2.tsize);
    d2.toff[0] = d2.toff[1] = 0.0f;
    int i0 = 0;
    for (int k = 0; k < nc; k++) {
        const int i1 = cend[k] < ni ? cend[k] : ni;
        if (i1 > i0) { be_draw_i(&d1, vb[0], nv, idx + i0, i1 - i0); be_draw_i(&d2, vb[1], nv, idx + i0, i1 - i0); }
        i0 = i1;
    }
}
void be_np_hint(uint32_t cls, uint32_t calls) { (void)cls; (void)calls; }   /* (--npart 1024: the Vita back-end's) */
void be_draw_native(const BeDraw *d, const BeNative *u, const VtxN *v, int nv, const uint16_t *idx, int ni)
{
    if (prog_n && nv > 0 && ni > 0) draw_any(d, NULL, 0, v, idx, ni, u);
}
/* a batch's vertices in place: one buffer (GL takes client arrays at the draw) */
void *be_batch_mem(size_t bytes)
{
    static void *buf;
    static size_t cap;
    if (bytes > cap) {
        void *n = realloc(buf, bytes);
        if (!n) return NULL;
        buf = n;
        cap = bytes;
    }
    return buf;
}
void be_draw_batch(const BeDraw *d, const void *v, int nv, const uint16_t *idx, int ni, const BeNative *u)
{
    if (u) be_draw_native(d, u, v, nv, idx, ni);
    else if (idx) be_draw_i(d, v, nv, idx, ni);
    else be_draw(d, v, nv);
}
int be_batch_claim(const void *v, int nv) { (void)v; (void)nv; return 0; }   /* (GL: client arrays, the runs drawn as be_draw_i) */
void be_draw_run(const BeDraw *d, const void *v, int nv, const uint16_t *idx, int ni) { be_draw_i(d, v, nv, idx, ni); }
void be_draw_batch2(const BeDraw *d, const VtxN2 *v, int nv, const uint16_t *idx, int ni, const BeNative2 *u)
{
    be_draw_native2(d, u, v, nv, idx, ni);
}
/* --cenv: the static arena (host memory); a draw from it: the vertices it names copied out with u16 indices (OpenGL ES 2) */
static size_t cs_nv;
void *be_static_mem(size_t bytes)
{
    static void *m;
    if (!m) { m = calloc(1, bytes); cs_nv = m ? bytes / sizeof(VtxN) : 0; }
    return m;
}
void be_static_reset(void) {}
/* --cutz N (lane CUTZ, default 0; the host model of vita/ff12_gpu_gxm.c's): the env cut-outs' alpha test (discard) drawn
   in a depth-only pre-pass FRONT TO BACK, then their colour without the test, in game order.
   Class C (bit 0): blended two-pass env alpha tests (blend, GEQUAL + depth write, pass2 2 / 3 with --twopass2 7's plain
   strict second pass). Class K (bit 1): opaque KEEP cut-outs (no blend, GEQUAL / GREATER + write, no second pass).
   A segment = consecutive class draws into one target and depth buffer; anything else (another draw, a texture write /
   free, a target read / write / free, the display) ends it. At its end: (a) every run of every held draw, sorted by its
   nearest vertex (largest z / w first), depth only with the alpha test; (b) in order, each draw's colour with no test and
   no depth write: C pass2 2 one pass GEQUAL (the passing pixels' depth is their own, the failing ones' is older),
   C pass2 3 EQUAL then GREATER RGB, K EQUAL. The final depth is the same as in game order (max over passing fragments,
   order-free). The colour differs only where a fragment drawn EARLIER is covered by a nearer passing fragment drawn
   LATER in the same segment (game order: the earlier one blended, then the later over it; here the earlier is rejected):
   exact where the later one replaces what is under it (K, or C with source alpha >= 0x80).
   bit 2: (a) in game order (no sort; the cost comparison). bit 3: DEBUG (a) not drawn (bound).
   Census (host, FF12_CUTZCEN=f0:f1): per frame, fragments of the class's pass 1 that pass the depth test as drawn (R:
   game order without --cutz, the sorted pre-pass with it), that pass against the segment's final depth (G: a perfect
   per-pixel front-to-back order), all rasterised fragments (B); summed at each display. */
extern int ff12_cutz, ff12_twopass2;
int ff12_gpu_twopass2_on(void);
#define CZ_MAX 512
typedef struct { BeDraw d; BeNative u; int vo, nv, io, ni, ro, nr, cls; } CzE;
typedef struct { int e, i0, i1; float key; } CzR;
static CzE cz_e[CZ_MAX];
static VtxN *cz_v; static uint16_t *cz_i; static int *cz_run; static BeNative *cz_ru; static CzR *cz_r;
static int cz_vtop, cz_itop, cz_rtop, cz_vcap, cz_icap, cz_rcap, cz_rcap_run, cz_rucap;
static BeRt *cz_rt; static BeZb *cz_zb;
static uint64_t cz_cnt[16];                        /* segments, draws, runs, flush reasons 0..6 (at 3..9), full */
static uint64_t cz_seg_h[8];                       /* draws per segment: 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, 65+ */
static long long cz_f0 = -1, cz_f1 = -1;
static int cz_cen = -1;
static uint64_t cz_sum[4], cz_sat;                 /* census sums (R G B), saturated pixels */
typedef struct { int w, h; GLuint tex, fbo; } CzT;
static CzT cz_t[4];
static int cz_on(void) { return cz_cen > 0 && (long long)hle_frame >= cz_f0 && (long long)hle_frame <= cz_f1; }
static CzT *cz_tget(int w, int h)
{
    for (int k = 0; k < 4; k++) if (cz_t[k].tex && cz_t[k].w == w && cz_t[k].h == h) return &cz_t[k];
    for (int k = 0; k < 4; k++) if (!cz_t[k].tex) {
        CzT *t = &cz_t[k];
        t->w = w; t->h = h;
        glGenTextures(1, &t->tex);
        glBindTexture(GL_TEXTURE_2D, t->tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        tex_params();
        glGenFramebuffers(1, &t->fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t->tex, 0);
        glDisable(GL_SCISSOR_TEST);
        GLfloat cc[4];
        glGetFloatv(GL_COLOR_CLEAR_VALUE, cc);
        glClearColor(0, 0, 0, 0);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glClear(GL_COLOR_BUFFER_BIT);
        glClearColor(cc[0], cc[1], cc[2], cc[3]);
        return t;
    }
    return NULL;
}
static void cz_bind(BeRt *r, BeZb *z)
{
    CzT *t = cz_tget(r->w, r->h);
    if (!t) return;
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, z ? z->rb : 0);
    cz_dbg[0]++;
    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE) { cz_dbg[1]++; static int nl; if (nl++ < 4) LOG("CUTZ census fbo %dx%d status %x\n", r->w, r->h, st); }
}
static void cz_frame(void)                         /* (at a display: the census targets summed and cleared) */
{
    if (cz_cen < 0) {
        const char *e = getenv("FF12_CUTZCEN");
        cz_cen = e && sscanf(e, "%lld:%lld", &cz_f0, &cz_f1) == 2;
    }
    if (cz_cen <= 0) return;
    static uint8_t *px;
    static size_t cap;
    for (int k = 0; k < 4; k++) {
        CzT *t = &cz_t[k];
        if (!t->tex) continue;
        size_t n = (size_t)t->w * t->h * 4;
        if (n > cap) { free(px); px = malloc(n); cap = px ? n : 0; if (!px) return; }
        glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0);
        glReadPixels(0, 0, t->w, t->h, GL_RGBA, GL_UNSIGNED_BYTE, px);
        uint64_t s[4] = {0, 0, 0, 0}, sat = 0;
        for (size_t i = 0; i < n; i += 4) {
            s[0] += px[i]; s[1] += px[i + 1]; s[2] += px[i + 2]; s[3] += px[i + 3];
            sat += px[i] == 255 || px[i + 1] == 255 || px[i + 2] == 255;
        }
        if (s[0] | s[1] | s[2]) {
            for (int c = 0; c < 4; c++) cz_sum[c] += s[c];
            cz_sat += sat;
            LOG("CUTZCEN f%llu %dx%d: game %llu sorted %llu raster %llu sat %llu\n", (unsigned long long)hle_frame, t->w, t->h,
                (unsigned long long)s[0], (unsigned long long)s[1], (unsigned long long)s[2], (unsigned long long)sat);
        }
        glDisable(GL_SCISSOR_TEST);
        GLfloat cc[4];
        glGetFloatv(GL_COLOR_CLEAR_VALUE, cc);
        glClearColor(0, 0, 0, 0);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glClear(GL_COLOR_BUFFER_BIT);
        glClearColor(cc[0], cc[1], cc[2], cc[3]);
    }
}
static int cz_cls(const BeDraw *d)                 /* 1 class C, 2 class K, 0 neither (as --cutz selects) */
{
    if (!d->env || !d->rt || !d->zb || d->atest[0] <= 0.5f || !d->zwrite || d->onepass || d->date || d->sten || d->sten2 ||
        d->shuf || d->dof || d->tex_rt || d->pal_rt || d->runl)
        return 0;
    if ((ff12_cutz & 1) && d->blend && (d->pass2 == 2 || d->pass2 == 3) && d->depth == DT_GEQUAL) {
        if (ff12_twopass2 < 0) ff12_gpu_twopass2_on();
        return (ff12_twopass2 & 5) == 5 ? 1 : 0;
    }
    if ((ff12_cutz & 2) && !d->blend && !d->pass2 && (d->depth == DT_GEQUAL || d->depth == DT_GREATER) && (d->cmask & 15) == 15)
        return 2;
    return 0;
}
static int cz_grow(void **p, int *cap, int need, size_t el)
{
    if (need <= *cap) return 1;
    int nc = *cap ? *cap : 65536;
    while (nc < need) nc *= 2;
    void *n = realloc(*p, (size_t)nc * el);
    if (!n) return 0;
    *p = n; *cap = nc;
    return 1;
}
static float cz_key(const BeNative *u, const VtxN *v, const uint16_t *ix, int n)   /* the run's nearest z / w */
{
    float best = -1e30f;
    for (int i = 0; i < n; i++) {
        const VtxN *p = &v[ix[i]];
        float z = u->m[2] * p->x + u->m[6] * p->y + u->m[10] * p->z + u->m[14] * p->w;
        float w = u->m[3] * p->x + u->m[7] * p->y + u->m[11] * p->z + u->m[15] * p->w;
        if (w > 0.0f && z / w > best) best = z / w;
    }
    return best;
}
static int cz_rcmp(const void *a, const void *b)
{
    const CzR *x = a, *y = b;
    if (x->key != y->key) return x->key > y->key ? -1 : 1;
    return x->e != y->e ? x->e - y->e : x->i0 - y->i0;   /* (stable: game order among equals) */
}
static void cz_probe(const BeDraw *d, const BeNative *u, const VtxN *v, const uint16_t *ix, int n, int ch)
{
    if (!cz_prog) return;
    GLuint pn = prog_n; GLint l1[18], m[4], o[4];
    memcpy(l1, loc[1], sizeof l1); memcpy(m, un_m, sizeof m);
    o[0] = un_cs; o[1] = un_par; o[2] = un_xf; o[3] = un_fog;
    prog_n = cz_prog; memcpy(loc[1], cz_loc, sizeof l1); memcpy(un_m, cz_um, sizeof m);
    un_cs = cz_uo[0]; un_par = cz_uo[1]; un_xf = cz_uo[2]; un_fog = cz_uo[3];
    cz_pr = ch;
    draw_any(d, NULL, 0, v, ix, n, u);
    cz_pr = 0;
    prog_n = pn; memcpy(loc[1], l1, sizeof l1); memcpy(un_m, m, sizeof m);
    un_cs = o[0]; un_par = o[1]; un_xf = o[2]; un_fog = o[3];
}
static void cz_drawr(const BeDraw *d, const BeNative *u, const VtxN *v, int nv, const uint16_t *ix, int n, int probe)
{
    if (probe && cz_on()) cz_probe(d, u, v, ix, n, probe);
    else if (!probe) draw_any(d, NULL, 0, v, ix, n, u);
    (void)nv;
}
static void cz_flush(int why)
{
    if (!cz_n || cz_in) return;
    cz_in = 1;
    cz_cnt[0]++;
    cz_cnt[1] += (uint64_t)cz_n;
    cz_cnt[3 + (why & 7)]++;
    int h = cz_n <= 1 ? 0 : cz_n <= 2 ? 1 : cz_n <= 4 ? 2 : cz_n <= 8 ? 3 : cz_n <= 16 ? 4 : cz_n <= 32 ? 5 : cz_n <= 64 ? 6 : 7;
    cz_seg_h[h]++;
    const int lever = (ff12_cutz & 1) || (ff12_cutz & 2) ? !(ff12_cutz & 16) : 0;   /* (bit 4: census only, drawn as today) */
    int nr = 0;
    for (int k = 0; k < cz_n; k++) {
        CzE *e = &cz_e[k];
        int runs = e->nr ? e->nr : 1;
        if (!cz_grow((void **)&cz_r, &cz_rcap, nr + runs, sizeof *cz_r)) break;
        for (int j = 0; j < runs; j++) {
            int i0 = j ? cz_run[e->ro + j - 1] : 0, i1 = j < runs - 1 ? cz_run[e->ro + j] : e->ni;
            CzR *r = &cz_r[nr++];
            r->e = k; r->i0 = i0; r->i1 = i1;
            const BeNative *uk = e->nr && e->d.runu ? &cz_ru[e->ro + j] : &e->u;
            r->key = cz_key(uk, cz_v + e->vo, cz_i + e->io + i0, i1 - i0);
        }
    }
    cz_cnt[2] += (uint64_t)nr;
    if (lever && (ff12_cutz & 32)) {               /* bit 5: colour first (every fragment blended against the depth before
                                                      the segment: exact while no fragment of the segment hides a later one
                                                      of it), then the depth with the test, front to back */
        for (int k = 0; k < cz_n; k++) {
            CzE *e = &cz_e[k];
            int runs = e->nr ? e->nr : 1;
            for (int j = 0; j < runs; j++) {
                int i0 = j ? cz_run[e->ro + j - 1] : 0, i1 = j < runs - 1 ? cz_run[e->ro + j] : e->ni;
                if (i1 <= i0) continue;
                const BeNative *uk = e->nr && e->d.runu ? &cz_ru[e->ro + j] : &e->u;
                BeDraw b = e->d;
                b.atest[0] = 0.0f; b.zwrite = 0; b.pass2 = 0; b.nrun = 0; b.run = NULL; b.runu = NULL;
                if (e->d.pass2 == 3) {             /* (alpha written only where the test passes: that part after the depth) */
                    b.cmask &= 7;
                }
                cz_drawr(&b, uk, cz_v + e->vo, e->nv, cz_i + e->io + i0, i1 - i0, 0);
            }
        }
        if (ff12_cutz & 64) for (int j = 0; j < nr / 2; j++) { CzR t = cz_r[j]; cz_r[j] = cz_r[nr - 1 - j]; cz_r[nr - 1 - j] = t; }
        else if (!(ff12_cutz & 4)) qsort(cz_r, (size_t)nr, sizeof *cz_r, cz_rcmp);   /* (bit 6: reverse game order) */
        for (int j = 0; j < nr && !(ff12_cutz & 8); j++) {
            CzR *r = &cz_r[j];
            CzE *e = &cz_e[r->e];
            int run = 0;
            if (e->nr) for (run = 0; run < e->nr - 1 && cz_run[e->ro + run] <= r->i0; run++) {}
            const BeNative *uk = e->nr && e->d.runu ? &cz_ru[e->ro + run] : &e->u;
            BeDraw a = e->d;
            a.cmask = e->d.pass2 == 3 ? (e->d.cmask & 8) : 0; a.blend = e->d.pass2 == 3 ? a.blend : 0; a.pass2 = 0;
            a.nrun = 0; a.run = NULL; a.runu = NULL;
            cz_drawr(&a, uk, cz_v + e->vo, e->nv, cz_i + e->io + r->i0, r->i1 - r->i0, 1);
            cz_drawr(&a, uk, cz_v + e->vo, e->nv, cz_i + e->io + r->i0, r->i1 - r->i0, 0);
        }
    } else if (lever) {
        if (!(ff12_cutz & 4)) qsort(cz_r, (size_t)nr, sizeof *cz_r, cz_rcmp);
        for (int j = 0; j < nr && !(ff12_cutz & 8); j++) {   /* (a) depth only with the test */
            CzR *r = &cz_r[j];
            CzE *e = &cz_e[r->e];
            int run = 0;
            if (e->nr) for (run = 0; run < e->nr - 1 && cz_run[e->ro + run] <= r->i0; run++) {}
            const BeNative *uk = e->nr && e->d.runu ? &cz_ru[e->ro + run] : &e->u;
            BeDraw a = e->d;
            a.cmask = 0; a.blend = 0; a.pass2 = 0; a.nrun = 0; a.run = NULL; a.runu = NULL;
            cz_drawr(&a, uk, cz_v + e->vo, e->nv, cz_i + e->io + r->i0, r->i1 - r->i0, 1);
            cz_drawr(&a, uk, cz_v + e->vo, e->nv, cz_i + e->io + r->i0, r->i1 - r->i0, 0);
        }
        for (int k = 0; k < cz_n; k++) {           /* (b) colour, no test, in order */
            CzE *e = &cz_e[k];
            int runs = e->nr ? e->nr : 1;
            for (int j = 0; j < runs; j++) {
                int i0 = j ? cz_run[e->ro + j - 1] : 0, i1 = j < runs - 1 ? cz_run[e->ro + j] : e->ni;
                if (i1 <= i0) continue;
                const BeNative *uk = e->nr && e->d.runu ? &cz_ru[e->ro + j] : &e->u;
                BeDraw b = e->d;
                b.atest[0] = 0.0f; b.zwrite = 0; b.pass2 = 0; b.nrun = 0; b.run = NULL; b.runu = NULL;
                if (e->cls == 2) b.depth = DT_EQUAL;
                else if (e->d.pass2 == 3) b.depth = DT_EQUAL;
                else b.depth = DT_GEQUAL;
                cz_drawr(&b, uk, cz_v + e->vo, e->nv, cz_i + e->io + i0, i1 - i0, 0);
                if (e->cls == 1 && e->d.pass2 == 3) {
                    b.depth = DT_GREATER; b.cmask &= 7;
                    cz_drawr(&b, uk, cz_v + e->vo, e->nv, cz_i + e->io + i0, i1 - i0, 0);
                }
            }
        }
    }
    if (cz_on()) for (int j = 0; j < nr; j++) {    /* census: against the final depth (G), all fragments (B) */
        CzR *r = &cz_r[j];
        CzE *e = &cz_e[r->e];
        int run = 0;
        if (e->nr) for (run = 0; run < e->nr - 1 && cz_run[e->ro + run] <= r->i0; run++) {}
        const BeNative *uk = e->nr && e->d.runu ? &cz_ru[e->ro + run] : &e->u;
        BeDraw a = e->d;
        a.pass2 = 0; a.nrun = 0; a.run = NULL; a.runu = NULL;
        cz_drawr(&a, uk, cz_v + e->vo, e->nv, cz_i + e->io + r->i0, r->i1 - r->i0, 2);
        cz_drawr(&a, uk, cz_v + e->vo, e->nv, cz_i + e->io + r->i0, r->i1 - r->i0, 3);
    }
    cz_n = 0; cz_vtop = cz_itop = cz_rtop = 0;
    cz_in = 0;
}
/* 1: taken (held, or drawn and recorded for the census) */
static int cz_take(const BeDraw *d, const BeNative *u, const VtxN *v, int nv, const uint16_t *ix, int ni)
{
    static unsigned long long lastf = ~0ull;
    if (cz_cen < 0 || (cz_cen > 0 && (unsigned long long)hle_frame != lastf)) { cz_frame(); lastf = (unsigned long long)hle_frame; }
    int cls = cz_cls(d);
    if (!cls) return 0;
    if (cz_n && (d->rt != cz_rt || d->zb != cz_zb)) cz_flush(6);
    if (cz_n == CZ_MAX) { cz_flush(7); }
    const int nr = d->nrun > 1 && d->run ? d->nrun : 0;
    if (!cz_grow((void **)&cz_v, &cz_vcap, cz_vtop + nv, sizeof *cz_v) ||
        !cz_grow((void **)&cz_i, &cz_icap, cz_itop + ni, sizeof *cz_i) ||
        !cz_grow((void **)&cz_run, &cz_rcap_run, cz_rtop + nr + 1, sizeof *cz_run) ||
        !cz_grow((void **)&cz_ru, &cz_rucap, cz_rtop + nr + 1, sizeof *cz_ru))
        return 0;
    CzE *e = &cz_e[cz_n];
    e->d = *d; e->u = *u; e->cls = cls;
    if (cls == 1 && d->pass2 == 3) cz_cnt[11]++;
    if (cls == 2) cz_cnt[12]++;
    e->vo = cz_vtop; e->nv = nv; memcpy(cz_v + cz_vtop, v, sizeof *v * (size_t)nv); cz_vtop += nv;
    e->io = cz_itop; e->ni = ni; memcpy(cz_i + cz_itop, ix, sizeof *ix * (size_t)ni); cz_itop += ni;
    e->ro = cz_rtop; e->nr = nr;
    if (nr) {
        memcpy(cz_run + cz_rtop, d->run, sizeof(int) * (size_t)nr);
        if (d->runu) memcpy(cz_ru + cz_rtop, d->runu, sizeof(BeNative) * (size_t)nr);
        cz_rtop += nr;
    }
    e->d.run = NULL; e->d.runu = d->runu ? cz_ru : NULL;   /* (pointers into the hold: fixed up at the draw) */
    cz_rt = d->rt; cz_zb = d->zb;
    cz_n++;
    const int lever = !(ff12_cutz & 16);
    if (!lever) {                                  /* census only: drawn now, as today */
        cz_in = 1;
        if (cz_on()) {
            BeDraw p = *d; p.pass2 = 0; p.nrun = 0; p.run = NULL; p.runu = NULL;
            const int runs = nr ? nr : 1;
            for (int k = 0; k < runs; k++) {
                int i0 = k ? d->run[k - 1] : 0, i1 = k < runs - 1 ? d->run[k] : ni;
                if (i1 > i0) cz_probe(&p, nr && d->runu ? &d->runu[k] : u, v, ix + i0, i1 - i0, 1);
                if (i1 > i0 && k < 64 && (d->nevm >> k & 1))   /* (A: fragments of runs whose test can never pass) */
                    cz_probe(&p, nr && d->runu ? &d->runu[k] : u, v, ix + i0, i1 - i0, 4);
            }
        }
        draw_any(d, NULL, 0, v, ix, ni, u);
        cz_in = 0;
    }
    return 1;
}
static void cz_stats(void)
{
    if (!ff12_cutz) return;
    if (ff12_cutz & 128) LOG("GPU GL --cutz 128: first passes not drawn (the test can never pass) %llu\n", (unsigned long long)cz_nev);
    LOG("GPU GL --cutz %d: segments %llu, draws %llu, runs %llu; ends: draw %llu display %llu texture %llu target %llu other target %llu full %llu; "
        "C pass2 3 %llu, K %llu; draws a segment 1:%llu 2:%llu 3-4:%llu 5-8:%llu 9-16:%llu 17-32:%llu 33-64:%llu 65+:%llu\n", ff12_cutz,
        (unsigned long long)cz_cnt[0], (unsigned long long)cz_cnt[1], (unsigned long long)cz_cnt[2], (unsigned long long)cz_cnt[3],
        (unsigned long long)cz_cnt[4], (unsigned long long)cz_cnt[5], (unsigned long long)cz_cnt[6], (unsigned long long)cz_cnt[9],
        (unsigned long long)cz_cnt[10], (unsigned long long)cz_cnt[11], (unsigned long long)cz_cnt[12], (unsigned long long)cz_seg_h[0], (unsigned long long)cz_seg_h[1], (unsigned long long)cz_seg_h[2],
        (unsigned long long)cz_seg_h[3], (unsigned long long)cz_seg_h[4], (unsigned long long)cz_seg_h[5], (unsigned long long)cz_seg_h[6],
        (unsigned long long)cz_seg_h[7]);
    if (cz_cen > 0)
        LOG("GPU GL --cutz census f%lld-%lld: pass-1 fragments passing the depth test as drawn %llu, against the final depth %llu, "
            "rasterised %llu, as drawn in runs that can never pass %llu; saturated pixels %llu (probes %llu, fbo incomplete %llu, prog %u)\n", cz_f0, cz_f1, (unsigned long long)cz_sum[0], (unsigned long long)cz_sum[1],
            (unsigned long long)cz_sum[2], (unsigned long long)cz_sum[3], (unsigned long long)cz_sat,
            (unsigned long long)cz_dbg[0], (unsigned long long)cz_dbg[1], cz_prog);
}
void be_draw_native_s(const BeDraw *d, const BeNative *u, const VtxN *v, int nv, const uint32_t *idx, int ni)
{
    static uint32_t *gen;                          /* per arena vertex: the draw that copied it, and where to */
    static uint16_t *at;
    static uint32_t g;
    static VtxN cv[65536];
    static uint16_t ci[65536];
    (void)nv;
    if (!v || ni <= 0 || ni > 65536 || !cs_nv) return;
    if (!gen) { gen = calloc(cs_nv, 4); at = calloc(cs_nv, 2); if (!gen || !at) return; }
    if (++g == 0) { memset(gen, 0, cs_nv * 4); g = 1; }
    int n = 0;
    for (int i = 0; i < ni; i++) {
        uint32_t k = idx[i];
        if (k >= cs_nv) return;
        if (gen[k] != g) { if (n == 65536) return; gen[k] = g; at[k] = (uint16_t)n; cv[n++] = v[k]; }
        ci[i] = at[k];
    }
    if (ff12_cutz && !cz_in && cz_take(d, u, cv, n, ci, ni)) return;   /* (--cutz) */
    be_draw_native(d, u, cv, n, ci, ni);
}
/* --envgpu: the lit arena (host memory); a draw from it: the vertices it names copied out with u16 indices (as
   be_draw_native_s) */
static size_t cl_nv;
int be_lit_ok(void) { return prog_nl != 0; }
void *be_lit_mem(size_t bytes)
{
    static void *m;
    static size_t have;
    if (!m) { m = calloc(1, bytes); have = m ? bytes : 0; cl_nv = have / sizeof(VtxL); }
    return bytes <= have ? m : NULL;
}
void be_lit_reset(void) {}
void be_draw_lit_s(const BeDraw *d, const BeNative *u, const BeLit *l, const VtxL *v, int nv, const uint32_t *idx, int ni)
{
    static uint32_t *gen;
    static uint16_t *at;
    static uint32_t g;
    static VtxL cv[65536];
    static uint16_t ci[3 * 6144 + 16];
    (void)nv;
    if (!prog_nl || !v || !u || !l || ni <= 0 || ni > (int)(sizeof ci / sizeof ci[0]) || !cl_nv) return;
    if (!gen) { gen = calloc(cl_nv, 4); at = calloc(cl_nv, 2); if (!gen || !at) return; }
    if (++g == 0) { memset(gen, 0, cl_nv * 4); g = 1; }
    int n = 0;
    for (int i = 0; i < ni; i++) {
        uint32_t k = idx[i];
        if (k >= cl_nv) return;
        if (gen[k] != g) { if (n == 65536) return; gen[k] = g; at[k] = (uint16_t)n; cv[n++] = v[k]; }
        ci[i] = at[k];
    }
    {   /* (lane CUTZ2 debug, FF12_LITLOG=f0: lit alpha-tested draws' light alpha terms and vertex alphas) */
        static long long lf = -2; static int nl;
        if (lf == -2) { const char *e = getenv("FF12_LITLOG"); lf = e ? atoll(e) : -1; }
        if (lf >= 0 && (long long)hle_frame >= lf && nl < 40 && d->atest[0] > 0.5f) {
            int a0 = 99999, a1 = -99999;
            for (int i = 0; i < n; i++) { if (cv[i].c[3] < a0) a0 = cv[i].c[3]; if (cv[i].c[3] > a1) a1 = cv[i].c[3]; }
            nl++;
            LOG("LITLOG f%llu blend %d pass2 %d atst %.0f aref %.0f runs %d: lw %.3f %.3f %.3f %.3f lp.w %.0f cs.w %.3f par.x %.0f valpha %d..%d tex %dx%d\n",
                (unsigned long long)hle_frame, d->blend, d->pass2, (double)d->atest[1], (double)d->atest[2], d->nrun, (double)l->l[0][3], (double)l->l[1][3],
                (double)l->l[2][3], (double)l->l[3][3], (double)l->lp[3], (double)u->cs[3], (double)u->par[0], a0, a1, d->tex ? d->tex->w : 0, d->tex ? d->tex->h : 0);
        }
    }
    dvl = cv; dlit = l;
    draw_any(d, NULL, 0, NULL, ci, ni, u);
    dvl = NULL; dlit = NULL;
}
int be_onepass_ok(int pass2, int zwrite, int cmask) { (void)pass2; (void)zwrite; (void)cmask; return 0; }   /* no fetch */
int be_native2_ok(void) { return prog_n2 != 0; }
/* --cchar: the character arena (host memory) and its draws (client arrays, u32 indices: OES_element_index_uint) */
int be_char_ok(void) { return prog_c != 0; }
void *be_char_mem(size_t bytes)
{
    static void *m;
    static size_t have;
    if (!m) { m = calloc(1, bytes); have = m ? bytes : 0; }
    return bytes <= have ? m : NULL;
}
void be_char_reset(void) {}
void be_draw_char(const BeDraw *d, const BeNative2 *u, const VtxC *arena, const uint32_t *idx, int ni, const BeCharSub *sub,
                  int nsub)
{
    if (!prog_c || !arena || ni <= 0 || nsub <= 0) return;
    du2 = u; dvc = arena; dsub = sub; dnsub = nsub;
    draw_any(d, NULL, 0, NULL, (const uint16_t *)(const void *)idx, ni, NULL);
    du2 = NULL; dvc = NULL; dsub = NULL; dnsub = 0;
}
int be_shuffle_ok(void) { return 0; }             /* (OpenGL ES 2 reads no target in a fragment shader) */
int be_dof_ok(void) { return prog_d != 0; }
/* --dofrt 2 (BeDraw.dof): its own program, no depth, the texture sampled bilinear for this draw */
static void dof_draw(const BeDraw *d, const Vtx *v, int n, const uint16_t *idx, int ni)
{
    BeRt *r = d->rt;
    if (!prog_d || (!d->tex_rt && !d->tex) || d->tex_rt == r) return;
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0);
    if (st_on > 0) {
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, 0);
        glDisable(GL_STENCIL_TEST);
    }
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glViewport(0, 0, r->w, r->h);
    glEnable(GL_SCISSOR_TEST);
    glScissor(d->sx, d->sy, d->sw, d->sh);
    glColorMask((d->cmask & 1) != 0, (d->cmask & 2) != 0, (d->cmask & 4) != 0, (d->cmask & 8) != 0);
    glUseProgram(prog_d);
    if (d->blend) {
        glEnable(GL_BLEND);
        glBlendEquationSeparate(d->beq == BE_REVSUB ? GL_FUNC_REVERSE_SUBTRACT : GL_FUNC_ADD, GL_FUNC_ADD);
        glBlendFuncSeparate(bf(d->bsrc), bf(d->bdst), GL_ONE, GL_ZERO);
    } else glDisable(GL_BLEND);
    glUniform2f(ud_scale, 2.0f / (float)r->w, 2.0f / (float)r->h);
    glUniform1i(ud_tex, 0);
    glUniform4fv(ud_tsize, 1, d->tsize);
    glUniform4fv(ud_toff, 1, d->toff);
    glUniform4fv(ud_mode, 1, d->mode);
    glUniform4fv(ud_dof, 9, d->dofu);
    glUniform1f(ud_dmode, (float)d->dof);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, d->tex_rt ? d->tex_rt->tex : d->tex->tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    set_attribs(v);
    if (idx) glDrawElements(GL_TRIANGLES, ni, GL_UNSIGNED_SHORT, idx);
    else glDrawArrays(GL_TRIANGLES, 0, n);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
}
int be_rv_ok(void) { return prog_r != 0; }
int be_atl_ok(void) { return prog_a != 0; }
int be_rvatl_ok(void) { return prog_ra != 0; }
void be_draw_native2(const BeDraw *d, const BeNative2 *u, const VtxN2 *v, int nv, const uint16_t *idx, int ni)
{
    if (!prog_n2 || nv <= 0 || ni <= 0) return;
    dv2 = v;
    du2 = u;
    draw_any(d, NULL, 0, NULL, idx, ni, NULL);
    dv2 = NULL;
    du2 = NULL;
}
static void draw_any(const BeDraw *d, const Vtx *v, int n, const VtxN *vn, const uint16_t *idx, int ni, const BeNative *u)
{
    { extern volatile int ff12_m30_gs; extern uint32_t ff12_m30_st[8]; if (ff12_m30_gs) ff12_m30_st[6]++; }   /* (--menu30: draws that got past the drop) */
    extern int ff12_gpu_null;                      /* --gpunull 1: no GL work per batch (profiling the CPU side) */
    if (do_act && !do_gl_in) { const BeDraw *dp = d; (void)do_hook(&dp, NULL, 0, idx, ni > 0 ? ni : 1, u, 2); }   /* (--dronce: a draw it cannot record) */
    if (ff12_gpu_null) return;
    if (cz_n && !cz_in) cz_flush(0);               /* (--cutz: the held cut-outs first) */
    if (hs_on > 0) {                               /* (FF12_HEAPSIM: the textures this draw reads) */
        if (d->tex) d->tex->suse = hle_frame ? hle_frame : 1;
        if (d->pal) d->pal->suse = hle_frame ? hle_frame : 1;
        if (d->pidx) d->pidx->suse = hle_frame ? hle_frame : 1;
        hs_tick();
    }
    {   /* debug (flick): FF12_DRAWLOG=f0:f1 - the BeDraws sampling a 1024 x 1024 texture / untextured low on the screen */
        static int on = -1;
        static long long f0, f1;
        if (on < 0) { const char *e = getenv("FF12_DRAWLOG"); on = e && sscanf(e, "%lld:%lld", &f0, &f1) == 2; }
        if (on && (long long)hle_frame >= f0 && (long long)hle_frame <= f1 &&
            ((d->tex && d->tex->w == (getenv("FF12_DRAWLOG_TW") ? atoi(getenv("FF12_DRAWLOG_TW")) : 1024)) || (!d->tex && !d->tex_rt && d->sy >= 300))) {
            int x0 = d->sx < 0 ? 0 : d->sx, y0 = d->sy < 0 ? 0 : d->sy;
            int x1 = d->sx + d->sw > d->rt->w ? d->rt->w : d->sx + d->sw, y1 = d->sy + d->sh > d->rt->h ? d->rt->h : d->sy + d->sh;
            int rc = x0 % 32 == 0 && y0 % 32 == 0 && (x1 % 32 == 0 || x1 == d->rt->w) && (y1 % 32 == 0 || y1 == d->rt->h);
            const Vtx *v0 = v;
            LOG("DL f%llu rt%p %dx%d n%d ni%d tex%p fmt%d pal%p sc%d,%d,%d,%d rc%d bl%d/%d/%d/%d cm%x pal%.0f "
                "toff%.0f,%.0f,%.0f,%.0f mode%.0f,%.0f,%.0f,%.0f at%.2f,%.2f,%.2f p2%d op%d rv%d atl%d dt%d zb%p zw%d date%d "
                "v0 %.1f,%.1f c%u,%u,%u,%u q%08x w%08x\n", (unsigned long long)hle_frame, (void *)d->rt, d->rt->w, d->rt->h,
                n, ni, (void *)d->tex, d->tex ? d->tex->fmt : -1, (void *)d->pal, d->sx, d->sy, d->sw, d->sh, rc, d->blend,
                d->beq, d->bsrc, d->bdst, d->cmask, d->palon, d->toff[0], d->toff[1], d->toff[2], d->toff[3], d->mode[0],
                d->mode[1], d->mode[2], d->mode[3], d->atest[0], d->atest[1], d->atest[2], d->pass2, d->onepass, d->rv,
                d->atl, d->depth, (void *)d->zb, d->zwrite, d->date, v0 ? v0->x : 0.0f, v0 ? v0->y : 0.0f,
                v0 ? v0->c[0] : 0, v0 ? v0->c[1] : 0, v0 ? v0->c[2] : 0, v0 ? v0->c[3] : 0,
                v0 ? *(const uint32_t *)&v0->q : 0, v0 ? *(const uint32_t *)&v0->w : 0);
        }
    }
    {   /* debug (fight1, host): FF12_F1DRAW=f0:f1 - every draw's class and screen box (GS vertices) or none (native) */
        static int on = -1;
        static long long f0, f1;
        if (on < 0) { const char *e = getenv("FF12_F1DRAW"); on = e && sscanf(e, "%lld:%lld", &f0, &f1) == 2; }
        if (on && (long long)hle_frame >= f0 && (long long)hle_frame <= f1) {
            float b[4] = {1e9f, 1e9f, -1e9f, -1e9f};
            int nv = idx ? ni : n;
            for (int i = 0; v && !u && !du2 && !dvc && i < nv; i++) {
                const Vtx *q = &v[idx ? idx[i] : i];
                float w = q->w > 0.0f ? q->w : 1.0f, x = q->x / w, y = q->y / w;
                if (x < b[0]) b[0] = x;
                if (y < b[1]) b[1] = y;
                if (x > b[2]) b[2] = x;
                if (y > b[3]) b[3] = y;
            }
            LOG("F1D f%llu rt%dx%d %s%s tex%s%dx%d fmt%d pal%.0f wrap%.0f p2 %d bl%d z%d zw%d n%d nat%d box %.0f %.0f %.0f %.0f\n",
                (unsigned long long)hle_frame, d->rt->w, d->rt->h, d->tex_rt ? "RT" : "", d->tex_rt == d->rt ? "SELF" : "",
                d->tex ? "T" : "-", d->tex ? d->tex->w : d->tex_rt ? d->tex_rt->w : 0, d->tex ? d->tex->h : d->tex_rt ? d->tex_rt->h : 0,
                d->tex ? d->tex->fmt : -1, d->palon, d->mode[3], d->pass2, d->blend, d->zb != NULL, d->zwrite, nv,
                u ? 1 : du2 ? 2 : dvc ? 3 : 0, b[0], b[1], b[2], b[3]);
        }
    }
    {   /* debug (tf4tap): FF12_TF4LOG=f0 - filtered draws with a REPEAT / REGION_REPEAT axis: what they sample */
        static long long f0 = -2;
        static int lim = 200000;
        if (f0 == -2) { const char *e = getenv("FF12_TF4LOG"); f0 = e ? atoll(e) : -1; }
        int m = (int)d->mode[3], ws = m & 3, wt = (m >> 2) & 3;
        if (f0 >= 0 && (long long)hle_frame >= f0 && lim > 0 && (d->filt || getenv("FF12_TF4ALL")) && d->toff[3] > 0.5f && !d->dof && !d->shuf &&
            (ws == 0 || wt == 0 || ws == 3 || wt == 3)) {
            lim--;
            float s0 = 1e9f, s1 = -1e9f, t0 = 1e9f, t1 = -1e9f;
            int nv = idx ? ni : n;
            for (int i = 0; i < nv; i++) {
                int k = idx ? idx[i] : i;
                float s, t;
                if (vn) { s = vn[k].s + u->par[1]; t = vn[k].t + u->par[2];
                          if (d->mode[2] < 0.5f) { s = s / vn[k].q * d->tsize[0]; t = t / vn[k].q * d->tsize[1]; } }
                else if (v) { float w = d->atl ? 1.0f : v[k].w; s = v[k].s / w; t = v[k].t / w;
                              if (d->mode[2] < 0.5f) { s = v[k].s / v[k].q * d->tsize[0]; t = v[k].t / v[k].q * d->tsize[1]; } }
                else break;
                if (s < s0) s0 = s;
                if (s > s1) s1 = s;
                if (t < t0) t0 = t;
                if (t > t1) t1 = t;
            }
            float rr[4] = {0, 0, 0, 0};
            int rk = v && !u && !du2 && !dvc ? tf4_range(d, d->rt->w, d->rt->h, v, idx, nv, rr) : -1;
            LOG("TF4R %d %.2f..%.2f %.2f..%.2f\n", rk, rr[0], rr[1], rr[2], rr[3]);
            LOG("TF4 self%d rt%dx%d bl%d/%d/%d filt%d f%llu nat%d n%d %s %dx%d fmt%d pal%.0f atl%d rv%d tsz %.0f,%.0f,%.0f,%.0f toff %.0f,%.0f mode %d,%d clamp %.0f,%.0f,%.0f,%.0f "
                "fst%d s %.2f..%.2f t %.2f..%.2f sc %d,%d,%d,%d\n", d->tex_rt == d->rt, d->rt->w, d->rt->h, d->blend, d->bsrc, d->bdst, d->filt, (unsigned long long)hle_frame, u ? 1 : du2 ? 2 : dvc ? 3 : 0, nv,
                d->tex_rt ? "rt" : "tex", d->tex_rt ? d->tex_rt->w : d->tex ? d->tex->w : 0, d->tex_rt ? d->tex_rt->h : d->tex ? d->tex->h : 0,
                d->tex ? d->tex->fmt : -1, d->palon, d->atl, d->rv, d->tsize[0], d->tsize[1], d->tsize[2], d->tsize[3], d->toff[0],
                d->toff[1], ws, wt, d->clampr[0], d->clampr[1], d->clampr[2], d->clampr[3], d->mode[2] > 0.5f, s0, s1, t0, t1,
                d->sx, d->sy, d->sw, d->sh);
        }
    }
    BeDraw tf4d;                                   /* --tf4: REPEAT axes proven not to wrap, clamped (the same taps) */
    if (v && !u && !du2 && !dvc) d = tf4_fold(d, d->rt->w, d->rt->h, v, idx, idx ? ni : n, &tf4d);
    if (v && !u && !du2 && !dvc) d = tf4_glyph(d, v, idx, idx ? ni : n, &tf4d);
    if (d->dof && !u && !du2 && !dvc) { dof_draw(d, v, n, idx, ni); return; }   /* (--dofrt 2) */
    int sc_share = 0;                              /* (--scshare: this self-sampling draw takes the frame's copy) */
    {
        extern int ff12_gpu_scshare;
        BeRt *r = d->rt;
        if (ff12_gpu_scshare && !cz_pr) {          /* (--cutz census probes draw nothing into r) */
            int gs = !u && !du2 && !dvc && v, nv = idx ? ni : n;
            float sb[4] = {1e9f, 1e9f, -1e9f, -1e9f}, db[4] = {1e9f, 1e9f, -1e9f, -1e9f};
            int sok = gs && nv > 0, fst = d->mode[2] > 0.5f;
            for (int i = 0; gs && i < nv; i++) {
                const Vtx *q = &v[idx ? idx[i] : i];
                float w = q->w > 0.0f ? q->w : 1.0f, x = q->x / w, y = q->y / w, sx, sy;
                if (fst) { sx = q->s / w + d->toff[0]; sy = q->t / w + d->toff[1]; }
                else if (q->q > 0.0f) { sx = q->s / q->q * d->tsize[0] + d->toff[0]; sy = q->t / q->q * d->tsize[1] + d->toff[1]; }
                else { sok = 0; sx = sy = 0.0f; }
                if (sx < sb[0]) sb[0] = sx;
                if (sy < sb[1]) sb[1] = sy;
                if (sx > sb[2]) sb[2] = sx;
                if (sy > sb[3]) sb[3] = sy;
                if (x < db[0]) db[0] = x;
                if (y < db[1]) db[1] = y;
                if (x > db[2]) db[2] = x;
                if (y > db[3]) db[3] = y;
            }
            sb[0] -= 2.0f; sb[1] -= 2.0f; sb[2] += 2.0f; sb[3] += 2.0f;
            if (d->tex_rt == r) {
                sc_share = sc_of == r && sc_ep == sc_epoch && sok &&
                           (sc_dirty[2] <= sc_dirty[0] || sb[2] <= sc_dirty[0] || sb[0] >= sc_dirty[2] ||
                            sb[3] <= sc_dirty[1] || sb[1] >= sc_dirty[3]);
                if (!sc_share) { sc_of = r; sc_ep = sc_epoch; sc_dirty[0] = sc_dirty[1] = 1e9f; sc_dirty[2] = sc_dirty[3] = -1e9f; }
            }
            if (sc_of == r && sc_ep == sc_epoch) {
                if (!gs) { db[0] = db[1] = 0.0f; db[2] = (float)r->w; db[3] = (float)r->h; }
                else {
                    db[0] -= 1.0f; db[1] -= 1.0f; db[2] += 1.0f; db[3] += 1.0f;
                    if (d->sw > 0 && d->sh > 0) {
                        if (db[0] < (float)d->sx) db[0] = (float)d->sx;
                        if (db[1] < (float)d->sy) db[1] = (float)d->sy;
                        if (db[2] > (float)(d->sx + d->sw)) db[2] = (float)(d->sx + d->sw);
                        if (db[3] > (float)(d->sy + d->sh)) db[3] = (float)(d->sy + d->sh);
                    }
                }
                if (db[2] > db[0] && db[3] > db[1]) {
                    if (db[0] < sc_dirty[0]) sc_dirty[0] = db[0];
                    if (db[1] < sc_dirty[1]) sc_dirty[1] = db[1];
                    if (db[2] > sc_dirty[2]) sc_dirty[2] = db[2];
                    if (db[3] > sc_dirty[3]) sc_dirty[3] = db[3];
                }
            }
        }
    }
    use_prog(dwat && u ? 8 : dvl ? 7 : dvc ? 5 : du2 ? 2 : u ? 1 : d->rv ? (d->atl && prog_ra ? 6 : 3) : d->atl && prog_a ? 4 : 0);
    BeRt *r = d->rt;
    glBindFramebuffer(GL_FRAMEBUFFER, r->fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, d->zb ? d->zb->rb : 0);
    if (cz_pr) cz_bind(r, d->zb);                  /* (--cutz census probe: the count target, the same depth buffer) */
    GLenum df1 = GL_ALWAYS, df2 = GL_ALWAYS;      /* (--twopass2 1: the second pass's depth function) */
    int tp2plain = 0;
    if (d->zb && d->depth != DT_OFF) {
        glEnable(GL_DEPTH_TEST);
        df1 = d->depth == DT_NEVER ? GL_NEVER : d->depth == DT_GEQUAL ? GL_GEQUAL : d->depth == DT_GREATER ? GL_GREATER : d->depth == DT_EQUAL ? GL_EQUAL
              : GL_ALWAYS;
        glDepthFunc(df1);
    } else glDisable(GL_DEPTH_TEST);
    df2 = df1;
    if (d->pass2 && d->zb && d->depth != DT_OFF && d->zwrite) {   /* --twopass2 1 (ff12_gpu.c; NOT exact): strict */
        if (ff12_twopass2 < 0) ff12_gpu_twopass2_on();
        if (ff12_twopass2 & 1) df2 = df1 == GL_GEQUAL ? GL_GREATER : df1 == GL_ALWAYS ? GL_NOTEQUAL : df1;
        tp2plain = (ff12_twopass2 & 5) == 5 && d->pass2 != 1;   /* (--twopass2 bit 4: the plain second pass) */
        static int never = -1;                     /* (debug FF12_TWOPASS2_NEVER=1: those second passes not drawn, to
                                                      see that the path is taken) */
        if (never < 0) { const char *e = getenv("FF12_TWOPASS2_NEVER"); never = e && *e == '1'; }
        if (never) df2 = GL_NEVER;
    }
    glDepthMask(d->zb && d->zwrite ? GL_TRUE : GL_FALSE);
    if (st_on > 0) {                               /* --dstencil */
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, d->zb ? d->zb->rb : 0);
        if (d->sten && d->zb) {
            glEnable(GL_STENCIL_TEST);
            for (int f = 0; f < 2; f++) {          /* (--e4rec 3: sten2 for the back faces) */
                int c = f && d->sten2 ? d->sten2 : d->sten;
                GLenum face = f ? GL_BACK : GL_FRONT;
                glStencilFuncSeparate(face, c == 3 ? GL_EQUAL : GL_ALWAYS, 1, 0xFF);
                glStencilOpSeparate(face, GL_KEEP, GL_KEEP, c == 1 ? GL_REPLACE : c == 2 ? GL_ZERO : GL_KEEP);
                glStencilMaskSeparate(face, c == 3 ? 0x00 : 0xFF);
            }
        } else glDisable(GL_STENCIL_TEST);
    }
    glViewport(0, 0, r->w, r->h);
    glEnable(GL_SCISSOR_TEST);
    glScissor(d->sx, d->sy, d->sw, d->sh);
    GLboolean cm[4] = {(d->cmask & 1) != 0, (d->cmask & 2) != 0, (d->cmask & 4) != 0, (d->cmask & 8) != 0};
    glColorMask(cm[0], cm[1], cm[2], cm[3]);
    glUseProgram(prog);
    if (d->blend) {
        glEnable(GL_BLEND);
        glBlendEquationSeparate(d->beq == BE_REVSUB ? GL_FUNC_REVERSE_SUBTRACT : GL_FUNC_ADD, GL_FUNC_ADD);
        glBlendFuncSeparate(bf(d->bsrc), bf(d->bdst), GL_ONE, GL_ZERO);
    } else glDisable(GL_BLEND);
    if (cz_pr) {                                   /* (--cutz census probe: +1/255 per fragment in one channel, no writes
                                                      of depth, no alpha test; 3 = no depth test) */
        glColorMask(cz_pr == 1, cz_pr == 2, cz_pr == 3, cz_pr == 4);
        glDepthMask(GL_FALSE);
        if (cz_pr == 3) glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
        glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ONE, GL_ONE);
    }
    glUniform1f(u_afix, d->afix);
    glUniform2f(u_scale, 2.0f / (float)r->w, 2.0f / (float)r->h);
    glUniform1i(u_tex, 0);
    glUniform1i(u_pal, 1);
    glActiveTexture(GL_TEXTURE0);
    if (d->tex || d->tex_rt) {
        GLuint tex;
        if (d->tex_rt == r) {                      /* sampling the target being drawn: a copy on the GPU */
            static GLuint scratch;
            static int sw, sh;
            if (!scratch || sw != r->w || sh != r->h) {
                if (!scratch) glGenTextures(1, &scratch);
                glBindTexture(GL_TEXTURE_2D, scratch);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, r->w, r->h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
                tex_params();
                sw = r->w; sh = r->h;
            }
            glBindTexture(GL_TEXTURE_2D, scratch);
            if (!sc_share) glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, r->w, r->h);   /* (--scshare: or the copy kept) */
            tex = scratch;
        } else tex = d->tex_rt ? d->tex_rt->tex : d->tex->tex;
        if (d->palon > 0.5f && d->pal) {
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, d->pal->tex);
            if (d->palon > 1.5f && d->pidx && d->pal_rt) {   /* --gpureint: entries from a target's texels */
                glActiveTexture(GL_TEXTURE2);
                glBindTexture(GL_TEXTURE_2D, d->pidx->tex);
                glActiveTexture(GL_TEXTURE3);
                glBindTexture(GL_TEXTURE_2D, d->pal_rt->tex);
                glUniform1i(u_pidx, 2);
                glUniform1i(u_prt, 3);
                glUniform4fv(u_prtsz, 1, d->prtsz);
            }
            glActiveTexture(GL_TEXTURE0);
        }
        glBindTexture(GL_TEXTURE_2D, tex);
    }
    glUniform1f(u_palon, d->palon);
    glUniform1f(u_filt, (float)d->filt);          /* (--texfilt: the shader's 4 taps, as the GS filters; 2 per vertex) */
    glUniform1f(u_fogon, d->fog == 2 ? 2.0f : d->fog ? 1.0f : 0.0f);   /* (--fog: 1 per vertex, 2 the FOG register) */
    glUniform4fv(u_fogc, 1, d->fogc);
    if (prog == prog_g) glUniform1f(ug_fogw, d->fog == 3 ? 1.0f : 0.0f);   /* (3: the GS vertices' F in W) */
    if (d->date) {                                 /* DATE: the target's alpha before the draw, from a copy */
        static GLuint dcopy;
        static int dw, dh;
        if (!dcopy || dw != r->w || dh != r->h) {
            if (!dcopy) glGenTextures(1, &dcopy);
            glBindTexture(GL_TEXTURE_2D, dcopy);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, r->w, r->h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
            tex_params();
            dw = r->w; dh = r->h;
        }
        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_2D, dcopy);
        int x0 = d->sx < 0 ? 0 : d->sx, y0 = d->sy < 0 ? 0 : d->sy;
        int x1 = d->sx + d->sw > r->w ? r->w : d->sx + d->sw, y1 = d->sy + d->sh > r->h ? r->h : d->sy + d->sh;
        if (x1 > x0 && y1 > y0) glCopyTexSubImage2D(GL_TEXTURE_2D, 0, x0, y0, x0, y0, x1 - x0, y1 - y0);
        glActiveTexture(GL_TEXTURE0);
        glUniform1i(u_dtex, 4);
        glUniform4f(u_date, (float)d->date, (float)r->w, (float)r->h, d->pink ? 1.0f : 0.0f);
    } else glUniform4f(u_date, 0, 0, 0, d->pink ? 1.0f : 0.0f);   /* (.w: --pinkfb) */
    glUniform4fv(u_tsize, 1, d->tsize);
    glUniform4fv(u_toff, 1, d->toff);
    glUniform4fv(u_mode, 1, d->mode);
    glUniform4fv(u_clamp, 1, d->clampr);
    if (dvl && u) {                                /* --envgpu: the lit shader's inputs and uniforms */
        for (int i = 0; i < 4; i++) glEnableVertexAttribArray((GLuint)i);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(VtxL), &dvl[0].x);
        glVertexAttribPointer(1, 4, GL_SHORT, GL_FALSE, sizeof(VtxL), &dvl[0].n[0]);
        glVertexAttribPointer(2, 4, GL_SHORT, GL_FALSE, sizeof(VtxL), &dvl[0].c[0]);
        glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, sizeof(VtxL), &dvl[0].s);
        for (int i = 0; i < 4; i++) glUniform4fv(ul_m[i], 1, u->m + 4 * i);
        glUniform4fv(ul_cs, 1, u->cs);
        glUniform4fv(ul_par, 1, u->par);
        glUniform4fv(ul_xf, 1, u->xf);
        glUniform4fv(ul_fog, 1, u->fog);
        for (int i = 0; i < 3; i++) glUniform4fv(ul_n[i], 1, dlit->n[i]);
        for (int i = 0; i < 4; i++) glUniform4fv(ul_l[i], 1, dlit->l[i]);
        glUniform4fv(ul_lp, 1, dlit->lp);
    } else if (dwat && u) {                        /* --wgpu: the water shader's inputs and uniforms */
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glEnableVertexAttribArray(2);
        glDisableVertexAttribArray(3);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(VtxN), &vn[0].x);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_FALSE, sizeof(VtxN), &vn[0].c[0]);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(VtxN), &vn[0].s);
        for (int i = 0; i < 4; i++) glUniform4fv(uw_m[i], 1, u->m + 4 * i);
        glUniform4fv(uw_xf, 1, u->xf);
        glUniform4fv(uw_wc, 1, dwat->wc);
        for (int i = 0; i < 5; i++) glUniform4fv(uw_w[i], 1, dwat->w[i]);
    } else if (u) {                                /* native: the vertex shader's inputs and uniforms */
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glEnableVertexAttribArray(2);
        glDisableVertexAttribArray(3);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(VtxN), &vn[0].x);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_FALSE, sizeof(VtxN), &vn[0].c[0]);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(VtxN), &vn[0].s);
        for (int i = 0; i < 4; i++) glUniform4fv(un_m[i], 1, u->m + 4 * i);
        glUniform4fv(un_cs, 1, u->cs);
        glUniform4fv(un_par, 1, u->par);
        glUniform4fv(un_xf, 1, u->xf);
        glUniform4fv(un_fog, 1, u->fog);
    } else if (dvc) {                              /* --cchar: the character shader's inputs and batch uniforms */
        for (int i = 0; i < 6; i++) glEnableVertexAttribArray((GLuint)i);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(VtxC), &dvc[0].x);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(VtxC), &dvc[0].c[0]);
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(VtxC), &dvc[0].s);
        glVertexAttribPointer(3, 3, GL_SHORT, GL_FALSE, sizeof(VtxC), &dvc[0].nx);
        glVertexAttribPointer(4, 4, GL_UNSIGNED_BYTE, GL_FALSE, sizeof(VtxC), &dvc[0].bi[0]);
        glVertexAttribPointer(5, 3, GL_FLOAT, GL_FALSE, sizeof(VtxC), &dvc[0].w[0]);
        for (int i = 0; i < 4; i++) glUniform4fv(uc_m[i], 1, du2->m + 4 * i);
        for (int i = 0; i < 6; i++) glUniform4fv(uc_l[i], 1, du2->l + 4 * i);
        for (int i = 0; i < 7; i++) glUniform4fv(uc_k[i], 1, du2->k + 4 * i);
        glUniform4fv(uc_par, 1, du2->par);
        glUniform4fv(uc_xf, 1, du2->xf);
        if (dvc) glUniform4fv(uc_env, 1, du2->env);
    } else if (du2) {                              /* render mode 2: its vertex shader's inputs and uniforms */
        for (int i = 0; i < 4; i++) glEnableVertexAttribArray((GLuint)i);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(VtxN2), &dv2[0].x);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(VtxN2), &dv2[0].c[0]);
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(VtxN2), &dv2[0].s);
        glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, sizeof(VtxN2), &dv2[0].nx);
        for (int i = 0; i < 4; i++) glUniform4fv(u2_m[i], 1, du2->m + 4 * i);
        for (int i = 0; i < 6; i++) glUniform4fv(u2_l[i], 1, du2->l + 4 * i);
        for (int i = 0; i < 7; i++) glUniform4fv(u2_k[i], 1, du2->k + 4 * i);
        glUniform4fv(u2_par, 1, du2->par);
        glUniform4fv(u2_xf, 1, du2->xf);
    } else if (d->rv) {                            /* --glyphbatch: S T, the rectangle (Vtx.q / .w: 4 x uint16) */
        for (int i = 0; i < 4; i++) glEnableVertexAttribArray((GLuint)i);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vtx), &v[0].x);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Vtx), &v[0].c[0]);
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vtx), &v[0].s);
        glVertexAttribPointer(3, 4, GL_UNSIGNED_SHORT, GL_FALSE, sizeof(Vtx), &v[0].q);
    } else set_attribs(v);
    PZ_SCOPE(gpudraw);
    aq_cls = -1;
    if (__builtin_expect(aq_on != 0, 1)) aq_start(d, dvc ? 0 : du2 ? 1 : d->env ? 4 : dvl ? 2 : u ? 5 : 3);
    if (dvc) {                                     /* --cchar: per sub-draw its palette (pass 1 of all, then pass 2) */
        const uint32_t *ix32 = (const uint32_t *)(const void *)idx;
        for (int pass = 0; pass < (d->pass2 ? 2 : 1); pass++) {
            if (pass) {                            /* the pixels that failed the alpha test */
                if (d->pass2 == 1) glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                else glDepthMask(GL_FALSE);
                if (d->pass2 == 3) glColorMask((d->cmask & 1) != 0, (d->cmask & 2) != 0, (d->cmask & 4) != 0, GL_FALSE);
                if (df2 != df1) glDepthFunc(df2);
                if (tp2plain) glUniform4f(u_atest, 0.0f, 0.0f, 0.0f, 0.0f);   /* (--twopass2 bit 4) */
                else glUniform4f(u_atest, d->atest[0], d->atest[1], d->atest[2], 1.0f);
            } else glUniform4fv(u_atest, 1, d->atest);
            for (int k = 0; k < dnsub; k++) {
                const BeCharSub *s = &dsub[k];
                if (!s->ni || s->nmat <= 0 || s->nmat > BE_CHAR_MAXMAT || (!s->gi && !ix32)) continue;
                glUniform4fv(uc_skin, 1, s->skin);
                glUniform4fv(uc_clip, 1, s->clip);
                glUniform4fv(uc_pal, 4 * s->nmat, s->pal);
                if (s->cull) {                     /* (--nchar 3: window coordinates are GS coordinates here: a positive
                                                      shoelace area is GL's counter-clockwise, its front with GL_CCW) */
                    glEnable(GL_CULL_FACE);
                    glFrontFace(GL_CCW);
                    glCullFace(s->cull == 1 ? GL_FRONT : GL_BACK);
                }
                if (!pass) aq_run_begin();         /* (ATQCEN: per sub-draw) */
                glDrawElements(GL_TRIANGLES, (GLsizei)s->ni, GL_UNSIGNED_INT, s->gi ? s->gi : ix32 + s->i0);
                if (!pass) {
                    aq_run_end((int)s->ni / 3);
                    if (aq_alpha_begin()) {
                        glDrawElements(GL_TRIANGLES, (GLsizei)s->ni, GL_UNSIGNED_INT, s->gi ? s->gi : ix32 + s->i0);
                        aq_alpha_end((int)s->ni / 3);
                    }
                }
                if (s->cull) glDisable(GL_CULL_FACE);
            }
            if (!pass) { aq_any = 0; aq_cls = -1; }
        }
        for (int i = 4; i < 6; i++) glDisableVertexAttribArray((GLuint)i);
        return;
    }
    int cnt = idx ? ni : n, nrun = (d->pass2 || d->runu) && d->nrun > 1 ? d->nrun : 1;
    for (int k = 0; k < nrun; k++) {               /* runs: each with both passes before the next */
        int i0 = k ? d->run[k - 1] : 0, i1 = k < nrun - 1 ? d->run[k] : cnt;
        if (dvl && u && d->runu && nrun > 1) {     /* (--envgpu: the run's own uniforms and light) */
            const BeNative *uk = &d->runu[k];
            const BeLit *lk = d->runl ? &d->runl[k] : dlit;
            for (int i = 0; i < 4; i++) glUniform4fv(ul_m[i], 1, uk->m + 4 * i);
            glUniform4fv(ul_cs, 1, uk->cs);
            glUniform4fv(ul_par, 1, uk->par);
            glUniform4fv(ul_xf, 1, uk->xf);
            glUniform4fv(ul_fog, 1, uk->fog);
            for (int i = 0; i < 3; i++) glUniform4fv(ul_n[i], 1, lk->n[i]);
            for (int i = 0; i < 4; i++) glUniform4fv(ul_l[i], 1, lk->l[i]);
            glUniform4fv(ul_lp, 1, lk->lp);
        } else if (u && d->runu && nrun > 1) {     /* (--envsub: the run's own uniforms) */
            const BeNative *uk = &d->runu[k];
            for (int i = 0; i < 4; i++) glUniform4fv(un_m[i], 1, uk->m + 4 * i);
            glUniform4fv(un_cs, 1, uk->cs);
            glUniform4fv(un_par, 1, uk->par);
            glUniform4fv(un_xf, 1, uk->xf);
            glUniform4fv(un_fog, 1, uk->fog);
        }
        if (k && !cz_pr) {                         /* the first pass's state again */
            glColorMask(cm[0], cm[1], cm[2], cm[3]);
            glDepthMask(d->zb && d->zwrite ? GL_TRUE : GL_FALSE);
            if (df2 != df1) glDepthFunc(df1);
        }
        if (cz_pr) glUniform4f(u_atest, 0.0f, 0.0f, 0.0f, 0.0f);
        else glUniform4fv(u_atest, 1, d->atest);
        const int nev = (ff12_cutz & 128) && !cz_pr && d->nevm && d->atest[0] > 0.5f &&   /* (--cutz 128: a run whose test can never pass:
                                                      its first pass draws nothing) */
                        (nrun > 1 ? k < 64 && (d->nevm >> k & 1) : d->nrun <= 1 ? (d->nevm & 1) : d->nevm == ~0ull);
        if (nev) cz_nev++;
        else {
            aq_run_begin();
            if (idx) glDrawElements(GL_TRIANGLES, i1 - i0, GL_UNSIGNED_SHORT, idx + i0);
            else glDrawArrays(GL_TRIANGLES, i0, i1 - i0);
            aq_run_end((i1 - i0) / 3);
            if (aq_alpha_begin()) {
                if (idx) glDrawElements(GL_TRIANGLES, i1 - i0, GL_UNSIGNED_SHORT, idx + i0);
                else glDrawArrays(GL_TRIANGLES, i0, i1 - i0);
                aq_alpha_end((i1 - i0) / 3);
            }
        }
        if (d->pass2 && !cz_pr) {                            /* the pixels that failed the alpha test */
            if (d->pass2 == 1) glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
            else glDepthMask(GL_FALSE);
            if (d->pass2 == 3) glColorMask((d->cmask & 1) != 0, (d->cmask & 2) != 0, (d->cmask & 4) != 0, GL_FALSE);
            if (df2 != df1) glDepthFunc(df2);
            if (tp2plain) glUniform4f(u_atest, 0.0f, 0.0f, 0.0f, 0.0f);   /* (--twopass2 bit 4: no test, the strict depth) */
            else glUniform4f(u_atest, d->atest[0], d->atest[1], d->atest[2], 1.0f);
            if (idx) glDrawElements(GL_TRIANGLES, i1 - i0, GL_UNSIGNED_SHORT, idx + i0);
            else glDrawArrays(GL_TRIANGLES, i0, i1 - i0);
        }
    }
}
#endif


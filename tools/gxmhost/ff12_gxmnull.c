/* ff12_gxmnull.c - (host tool, lane SHADERS) a null sceGxm under the sceGxm back-end (src/vita/ff12_gpu_gxm.c) on the
 * host harness, so a host run makes the same shader requests as the Vita and logs them: "SHK <v|f> <hash> <what>" per
 * distinct program source (hash = the core's shader cache name, hle_vita_gxm.c shc_hash), and the source itself in
 * $FF12_SHK_DIR/<hash>.cg when that is set. Nothing is drawn (no pixels: read-backs see zeros); every call succeeds.
 * Built only by tools/gxmhost/gxmhost_build.sh (never part of a normal host or Vita build). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <psp2/gxm.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/power.h>
#include <vitashark.h>
#include "hle.h"
#include "hle_hact.h"
#include "hle_vita_gxm.h"

/* ---- the platform layer's GPU (hle_vita_gxm.h) */
SceGxmContext *hle_gxm_ctx = (SceGxmContext *)0x1000;
SceGxmShaderPatcher *hle_gxm_patcher = (SceGxmShaderPatcher *)0x2000;
uint32_t hle_gxm_epoch;
int hle_gxm_init(void) { return 1; }

#define MAXB 4096
static void *blk[MAXB];
static SceUID new_block(size_t size)
{
    for (int i = 1; i < MAXB; i++)
        if (!blk[i]) {   /* (page-aligned as the system's blocks: palettes and textures need their GPU alignment) */
            size_t n = ((size ? size : 1) + 4095) & ~(size_t)4095;
            blk[i] = aligned_alloc(4096, n);
            if (!blk[i]) return -1;
            memset(blk[i], 0, n);
            return i;
        }
    return -1;
}
void *hle_gxm_mem_alloc_named(unsigned type, size_t size, SceUID *uid, const char *name)
{
    (void)type; (void)name;
    SceUID u = new_block(size);
    if (uid) *uid = u;
    return u > 0 ? blk[u] : NULL;
}
void *hle_gxm_mem_alloc(unsigned type, size_t size, SceUID *uid) { return hle_gxm_mem_alloc_named(type, size, uid, ""); }
void hle_gxm_mem_free(SceUID uid) { if (uid > 0 && uid < MAXB) { free(blk[uid]); blk[uid] = NULL; } }
void hle_vita_mem_log(const char *why) { (void)why; }
void hle_vita_mem_fatal(const char *what, size_t bytes, int err)
{
    LOG("GXMNULL: fatal allocation %s (%zu bytes, %08x)\n", what, bytes, (unsigned)err);
    exit(3);
}
unsigned hle_vita_free_main_kb(void) { return 32768; }

/* ---- programs: the request log. A "program" is a small record: its hash, kind, and a fake parameter table */
typedef struct { uint32_t magic; int frag; uint64_t h; int npar; char names[64][32]; } NullProg;
typedef struct { NullProg *p; int ix; } NullPar;
static NullPar pars[64 * 4096];
static int npars;
static uint64_t shk_hash(const char *src, int fragment)   /* (= hle_vita_gxm.c shc_hash, tag shc1) */
{
    uint64_t h = 0xcbf29ce484222325ull;
    for (const char *t = "shc1"; *t; t++) h = (h ^ (uint8_t)*t) * 0x100000001b3ull;
    h = (h ^ (uint8_t)(fragment ? 'f' : 'v')) * 0x100000001b3ull;
    for (const char *t = src; *t; t++) h = (h ^ (uint8_t)*t) * 0x100000001b3ull;
    return h;
}
static uint64_t seen[65536];
static int nseen;
unsigned shk_requests, shk_distinct, shk_made;
SceGxmProgram *hle_gxm_compile(const char *src, int fragment, const char *what)
{
    HACT_ENTER(HA_SHADER);
    uint64_t h = shk_hash(src, fragment);
    shk_requests++;
    int fresh = 1;
    for (int i = 0; i < nseen; i++) if (seen[i] == h) { fresh = 0; break; }
    if (fresh && nseen < 65536) {
        seen[nseen++] = h;
        shk_distinct++;
        shk_made++;
        LOG("SHK %c %016llx %s\n", fragment ? 'f' : 'v', (unsigned long long)h, what);
        const char *d = getenv("FF12_SHK_DIR");
        if (d && *d) {
            char path[512];
            snprintf(path, sizeof path, "%s/%016llx.%s", d, (unsigned long long)h, fragment ? "fcg" : "vcg");
            FILE *f = fopen(path, "wb");
            if (f) { fputs(src, f); fclose(f); }
        }
    }
    NullProg *p = calloc(1, sizeof *p);
    p->magic = 0x4e554c4c; p->frag = fragment; p->h = h;
    HACT_LEAVE(HA_SHADER);
    return (SceGxmProgram *)p;
}
/* (the census: every request answered at once; FF12_SHK_PEND=N: each new program "compiles" for N frames first - a
   host test of the callers' pending path) */
SceGxmProgram *hle_gxm_compile_async(const char *src, int fragment, const char *what, int *pending)
{
    static int pend = -1;
    static struct { uint64_t h; uint64_t until; } pj[4096];
    static int npj;
    if (pend < 0) { const char *e = getenv("FF12_SHK_PEND"); pend = e ? atoi(e) : 0; }
    *pending = 0;
    if (pend > 0) {
        uint64_t h = shk_hash(src, fragment);
        int i;
        for (i = 0; i < npj && pj[i].h != h; i++) ;
        if (i == npj && npj < 4096) { pj[npj].h = h; pj[npj].until = hle_frame + (uint64_t)pend; npj++; *pending = 1; return NULL; }
        if (i < npj && hle_frame < pj[i].until) { *pending = 1; return NULL; }
    }
    return hle_gxm_compile(src, fragment, what);
}
int hle_gxm_compile_busy(void) { return 0; }
int hle_gxm_bg_prio, hle_gxm_bg_mask, hle_gxm_bg_stack_kb, hle_gxm_bg_nocache, hle_gxm_bg_save;
/* ---- the card's cache, simulated (recipe: the first-start warm-up, shc_firststart): the paths are used as they are,
   relative to the run's folder ("ux0:data/ps2rc/<pack>/shaders/<hash>.gxp" an empty file per program a warm-up made,
   "app0:shaders.pak" the pack format of hle_vita_gxm.c). hle_gxm_warm makes the file; hle_gxm_have looks in both.
   FF12_SHK_STOP=N: the N-th first-start screen update answers "START held" (a host test of the skip / resume). */
#include <psp2/io/stat.h>
extern int mkdir(const char *path, unsigned int mode);   /* (host; not <sys/stat.h>: its st_atime macros break SceIoStat) */
static long host_size(const char *path)                   /* (-1: no such file) */
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : 0;
    fclose(f);
    return n;
}
static void shk_cpath(char *path, size_t n, uint64_t h)
{
    snprintf(path, n, "ux0:data/ps2rc/%s/shaders/%016llx.gxp", HLE_PACK_NAME, (unsigned long long)h);
}
static void mkdirs(const char *path)
{
    char t[512];
    snprintf(t, sizeof t, "%s", path);
    for (char *q = t + 1; *q; q++) if (*q == '/') { *q = 0; mkdir(t, 0777); *q = '/'; }
    mkdir(t, 0777);
}
int sceIoMkdir(const char *dir, SceMode mode) { (void)mode; mkdirs(dir); return 0; }
int sceIoGetstat(const char *file, SceIoStat *stat_)
{
    long n = host_size(file);
    if (n < 0) return (int)0x80010002;
    memset(stat_, 0, sizeof *stat_);
    stat_->st_size = n;
    return 0;
}
int hle_gxm_have(const char *src, int fragment)
{
    uint64_t h = shk_hash(src, fragment);
    if (getenv("FF12_SHK_HAVELOG")) LOG("SHKHAVE %c %016llx\n", fragment ? 'f' : 'v', (unsigned long long)h);
    char path[512];
    shk_cpath(path, sizeof path, h);
    if (host_size(path) >= 0) return 1;
    FILE *f = fopen("app0:shaders.pak", "rb");
    if (!f) return 0;
    uint32_t hd[3], e[4];
    int got = 0;
    if (fread(hd, 4, 3, f) == 3 && !memcmp(hd, "SHCP", 4))
        for (uint32_t i = 0; i < hd[2] && !got && fread(e, 4, 4, f) == 4; i++) got = ((uint64_t)e[1] << 32 | e[0]) == h;
    fclose(f);
    return got;
}
unsigned hle_gxm_compiled_n(void) { return shk_made; }
int hle_vita_boot_text(const char *line1, const char *line2)
{
    static int calls, stop = -1;
    if (stop < 0) { const char *e = getenv("FF12_SHK_STOP"); stop = e ? atoi(e) : 0; }
    LOG("BOOTTEXT %s | %s\n", line1 ? line1 : "-", line2 ? line2 : "-");
    return stop > 0 && ++calls >= stop;
}
int hle_gxm_warm(const char *src, int fragment, const char *what)
{
    if (hle_gxm_have(src, fragment)) return 0;
    SceGxmProgram *p = hle_gxm_compile(src, fragment, what);
    free(p);
    char path[512];
    shk_cpath(path, sizeof path, shk_hash(src, fragment));
    char dir[512];
    snprintf(dir, sizeof dir, "%s", path);
    *strrchr(dir, '/') = 0;
    mkdirs(dir);
    FILE *f = fopen(path, "wb");
    if (f) fclose(f);
    return 1;
}
void hle_gxm_shader_stats(void) { LOG("GXMNULL shader requests %u, distinct %u\n", shk_requests, shk_distinct); }
SceGxmShaderPatcherId hle_gxm_register(const SceGxmProgram *p) { return (SceGxmShaderPatcherId)p; }
int hle_gxm_patcher_usage(char *buf, size_t n) { if (n) snprintf(buf, n, "shader patcher: null"); return 0; }
static void (*scene_closer)(void);
void hle_gxm_scene_owner(void (*close)(void)) { scene_closer = close; }
void hle_gxm_close_scene(void) { void (*c)(void) = scene_closer; scene_closer = NULL; if (c) c(); }
void hle_gxm_finish(void) { hle_gxm_close_scene(); hle_gxm_epoch++; }
void hle_gxm_present(const SceGxmTexture *game, float x0, float y0, float x1, float y1, const float uv[4],
                     const SceGxmTexture *overlay)
{ (void)game; (void)x0; (void)y0; (void)x1; (void)y1; (void)uv; (void)overlay; }
void hle_gxm_probe(const char *why) { (void)why; }
void hle_gxm_probe_done(void) {}

/* ---- program parameters: every name is found (a fake parameter, a uniform at its own index) */
const SceGxmProgramParameter *sceGxmProgramFindParameterByName(const SceGxmProgram *program, const char *name)
{
    NullProg *p = (NullProg *)program;
    if (!p || p->magic != 0x4e554c4c) return NULL;
    int k;
    for (k = 0; k < p->npar; k++) if (!strncmp(p->names[k], name, 31)) break;
    if (k == p->npar) { if (k == 64) return NULL; snprintf(p->names[k], 32, "%s", name); p->npar++; }
    for (int i = 0; i < npars; i++) if (pars[i].p == p && pars[i].ix == k) return (const SceGxmProgramParameter *)&pars[i];
    if (npars == (int)(sizeof pars / sizeof pars[0])) return NULL;
    pars[npars].p = p; pars[npars].ix = k;
    return (const SceGxmProgramParameter *)&pars[npars++];
}
unsigned int sceGxmProgramGetDefaultUniformBufferSize(const SceGxmProgram *program) { (void)program; return 4096; }
SceGxmParameterCategory sceGxmProgramParameterGetCategory(const SceGxmProgramParameter *parameter)
{ (void)parameter; return SCE_GXM_PARAMETER_CATEGORY_UNIFORM; }
unsigned int sceGxmProgramParameterGetResourceIndex(const SceGxmProgramParameter *parameter)
{ return (unsigned)((const NullPar *)parameter)->ix * 16u; }   /* (16 floats apart: arrays up to 16 fit) */
int sceGxmSetUniformDataF(void *uniformBuffer, const SceGxmProgramParameter *parameter, unsigned int componentOffset,
                          unsigned int componentCount, const float *sourceData)
{
    unsigned ix = sceGxmProgramParameterGetResourceIndex(parameter) + componentOffset;
    if ((ix + componentCount) * 4 > 4096) return 0;
    memcpy((float *)uniformBuffer + ix, sourceData, componentCount * 4);
    return 0;
}
const SceGxmProgram *sceGxmFragmentProgramGetProgram(const SceGxmFragmentProgram *fragmentProgram)
{ return (const SceGxmProgram *)fragmentProgram; }

/* ---- the patcher */
int sceGxmShaderPatcherCreateFragmentProgram(SceGxmShaderPatcher *shaderPatcher, SceGxmShaderPatcherId programId,
    SceGxmOutputRegisterFormat outputFormat, SceGxmMultisampleMode multisampleMode, const SceGxmBlendInfo *blendInfo,
    const SceGxmProgram *vertexProgram, SceGxmFragmentProgram **fragmentProgram)
{ (void)shaderPatcher; (void)outputFormat; (void)multisampleMode; (void)blendInfo; (void)vertexProgram;
  *fragmentProgram = (SceGxmFragmentProgram *)programId; return 0; }
int sceGxmShaderPatcherCreateVertexProgram(SceGxmShaderPatcher *shaderPatcher, SceGxmShaderPatcherId programId,
    const SceGxmVertexAttribute *attributes, unsigned int attributeCount, const SceGxmVertexStream *streams,
    unsigned int streamCount, SceGxmVertexProgram **vertexProgram)
{ (void)shaderPatcher; (void)attributes; (void)attributeCount; (void)streams; (void)streamCount;
  *vertexProgram = (SceGxmVertexProgram *)programId; return 0; }

/* ---- scenes, draws, state: nothing happens; notifications complete at once */
static float ubuf[2][1024];
int sceGxmBeginScene(SceGxmContext *context, unsigned int flags, const SceGxmRenderTarget *renderTarget,
    const SceGxmValidRegion *validRegion, SceGxmSyncObject *vertexSyncObject, SceGxmSyncObject *fragmentSyncObject,
    const SceGxmColorSurface *colorSurface, const SceGxmDepthStencilSurface *depthStencil)
{ (void)context; (void)flags; (void)renderTarget; (void)validRegion; (void)vertexSyncObject; (void)fragmentSyncObject;
  (void)colorSurface; (void)depthStencil; return 0; }
int sceGxmEndScene(SceGxmContext *context, const SceGxmNotification *vertexNotification,
                   const SceGxmNotification *fragmentNotification)
{
    (void)context;
    if (vertexNotification && vertexNotification->address) *vertexNotification->address = vertexNotification->value;
    if (fragmentNotification && fragmentNotification->address) *fragmentNotification->address = fragmentNotification->value;
    return 0;
}
static volatile unsigned int notif[512];
volatile unsigned int *sceGxmGetNotificationRegion(void) { return notif; }
int sceGxmCreateRenderTarget(const SceGxmRenderTargetParams *params, SceGxmRenderTarget **renderTarget)
{ (void)params; *renderTarget = (SceGxmRenderTarget *)0x3000; return 0; }
int sceGxmColorSurfaceInit(SceGxmColorSurface *surface, SceGxmColorFormat colorFormat, SceGxmColorSurfaceType surfaceType,
    SceGxmColorSurfaceScaleMode scaleMode, SceGxmOutputRegisterSize outputRegisterSize, unsigned int width,
    unsigned int height, unsigned int strideInPixels, void *data)
{ (void)colorFormat; (void)surfaceType; (void)scaleMode; (void)outputRegisterSize; (void)width; (void)height;
  (void)strideInPixels; (void)data; memset(surface, 0, sizeof *surface); return 0; }
int sceGxmDepthStencilSurfaceInit(SceGxmDepthStencilSurface *surface, SceGxmDepthStencilFormat depthStencilFormat,
    SceGxmDepthStencilSurfaceType surfaceType, unsigned int strideInSamples, void *depthData, void *stencilData)
{ (void)depthStencilFormat; (void)surfaceType; (void)strideInSamples; (void)depthData; (void)stencilData;
  memset(surface, 0, sizeof *surface); return 0; }
void sceGxmDepthStencilSurfaceSetBackgroundDepth(SceGxmDepthStencilSurface *s, float d) { (void)s; (void)d; }
void sceGxmDepthStencilSurfaceSetBackgroundStencil(SceGxmDepthStencilSurface *s, unsigned char v) { (void)s; (void)v; }
void sceGxmDepthStencilSurfaceSetForceLoadMode(SceGxmDepthStencilSurface *s, SceGxmDepthStencilForceLoadMode m) { (void)s; (void)m; }
void sceGxmDepthStencilSurfaceSetForceStoreMode(SceGxmDepthStencilSurface *s, SceGxmDepthStencilForceStoreMode m) { (void)s; (void)m; }
int sceGxmDraw(SceGxmContext *context, SceGxmPrimitiveType primType, SceGxmIndexFormat indexType, const void *indexData,
               unsigned int indexCount)
{ (void)context; (void)primType; (void)indexType; (void)indexData; (void)indexCount; return 0; }
int sceGxmReserveFragmentDefaultUniformBuffer(SceGxmContext *c, void **b) { (void)c; *b = ubuf[1]; return 0; }
int sceGxmReserveVertexDefaultUniformBuffer(SceGxmContext *c, void **b) { (void)c; *b = ubuf[0]; return 0; }
int sceGxmSetFragmentDefaultUniformBuffer(SceGxmContext *c, const void *b) { (void)c; (void)b; return 0; }
int sceGxmSetVertexDefaultUniformBuffer(SceGxmContext *c, const void *b) { (void)c; (void)b; return 0; }
void sceGxmSetBackStencilFunc(SceGxmContext *c, SceGxmStencilFunc f, SceGxmStencilOp a, SceGxmStencilOp b,
                              SceGxmStencilOp d, unsigned char m, unsigned char w)
{ (void)c; (void)f; (void)a; (void)b; (void)d; (void)m; (void)w; }
void sceGxmSetFrontStencilFunc(SceGxmContext *c, SceGxmStencilFunc f, SceGxmStencilOp a, SceGxmStencilOp b,
                               SceGxmStencilOp d, unsigned char m, unsigned char w)
{ (void)c; (void)f; (void)a; (void)b; (void)d; (void)m; (void)w; }
void sceGxmSetBackStencilRef(SceGxmContext *c, unsigned int s) { (void)c; (void)s; }
void sceGxmSetFrontStencilRef(SceGxmContext *c, unsigned int s) { (void)c; (void)s; }
void sceGxmSetCullMode(SceGxmContext *c, SceGxmCullMode m) { (void)c; (void)m; }
void sceGxmSetDefaultRegionClipAndViewport(SceGxmContext *c, unsigned int x, unsigned int y) { (void)c; (void)x; (void)y; }
void sceGxmSetFragmentProgram(SceGxmContext *c, const SceGxmFragmentProgram *p) { (void)c; (void)p; }
void sceGxmSetVertexProgram(SceGxmContext *c, const SceGxmVertexProgram *p) { (void)c; (void)p; }
int sceGxmSetFragmentTexture(SceGxmContext *c, unsigned int i, const SceGxmTexture *t) { (void)c; (void)i; (void)t; return 0; }
void sceGxmSetFrontDepthFunc(SceGxmContext *c, SceGxmDepthFunc f) { (void)c; (void)f; }
void sceGxmSetFrontDepthWriteEnable(SceGxmContext *c, SceGxmDepthWriteMode e) { (void)c; (void)e; }
void sceGxmSetRegionClip(SceGxmContext *c, SceGxmRegionClipMode m, unsigned int a, unsigned int b, unsigned int x,
                         unsigned int y)
{ (void)c; (void)m; (void)a; (void)b; (void)x; (void)y; }
void sceGxmSetTwoSidedEnable(SceGxmContext *c, SceGxmTwoSidedMode e) { (void)c; (void)e; }
int sceGxmSetVertexStream(SceGxmContext *c, unsigned int i, const void *d) { (void)c; (void)i; (void)d; return 0; }
void sceGxmSetViewport(SceGxmContext *c, float a, float b, float d, float e, float f, float g)
{ (void)c; (void)a; (void)b; (void)d; (void)e; (void)f; (void)g; }

/* ---- textures: the format, size and data pointer kept in the control words the back-end may read back */
int sceGxmTextureInitLinear(SceGxmTexture *texture, const void *data, SceGxmTextureFormat texFormat, unsigned int width,
                            unsigned int height, unsigned int mipCount)
{ (void)data; (void)texFormat; (void)width; (void)height; (void)mipCount; memset(texture, 0, sizeof *texture); return 0; }
int sceGxmTextureSetFormat(SceGxmTexture *t, SceGxmTextureFormat f) { (void)t; (void)f; return 0; }
int sceGxmTextureSetMagFilter(SceGxmTexture *t, SceGxmTextureFilter f) { (void)t; (void)f; return 0; }
int sceGxmTextureSetMinFilter(SceGxmTexture *t, SceGxmTextureFilter f) { (void)t; (void)f; return 0; }
int sceGxmTextureSetMipFilter(SceGxmTexture *t, SceGxmTextureMipFilter f) { (void)t; (void)f; return 0; }
int sceGxmTextureSetPalette(SceGxmTexture *t, const void *p) { (void)t; (void)p; return 0; }
int sceGxmTextureSetUAddrMode(SceGxmTexture *t, SceGxmTextureAddrMode m) { (void)t; (void)m; return 0; }
int sceGxmTextureSetVAddrMode(SceGxmTexture *t, SceGxmTextureAddrMode m) { (void)t; (void)m; return 0; }
int sceGxmTransferCopy(uint32_t width, uint32_t height, uint32_t colorKeyValue, uint32_t colorKeyMask,
    SceGxmTransferColorKeyMode colorKeyMode, SceGxmTransferFormat srcFormat, SceGxmTransferType srcType,
    const void *srcAddress, uint32_t srcX, uint32_t srcY, int32_t srcStride, SceGxmTransferFormat destFormat,
    SceGxmTransferType destType, void *destAddress, uint32_t destX, uint32_t destY, int32_t destStride,
    SceGxmSyncObject *syncObject, uint32_t syncFlags, const SceGxmNotification *notification)
{
    (void)width; (void)height; (void)colorKeyValue; (void)colorKeyMask; (void)colorKeyMode; (void)srcFormat;
    (void)srcType; (void)srcAddress; (void)srcX; (void)srcY; (void)srcStride; (void)destFormat; (void)destType;
    (void)destAddress; (void)destX; (void)destY; (void)destStride; (void)syncObject; (void)syncFlags;
    if (notification && notification->address) *notification->address = notification->value;
    return 0;
}
int sceGxmTransferFinish(void) { return 0; }

/* ---- kernel */
SceUID sceKernelAllocMemBlock(const char *name, SceKernelMemBlockType type, SceSize size, SceKernelAllocMemBlockOpt *opt)
{ (void)name; (void)type; (void)opt; return new_block(size); }
int sceKernelFreeMemBlock(SceUID uid) { hle_gxm_mem_free(uid); return 0; }
int sceKernelGetMemBlockBase(SceUID uid, void **base) { *base = uid > 0 && uid < MAXB ? blk[uid] : NULL; return *base ? 0 : -1; }
SceUInt64 sceKernelGetProcessTimeWide(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (SceUInt64)ts.tv_sec * 1000000u + (SceUInt64)(ts.tv_nsec / 1000);
}
int sceKernelDelayThread(SceUInt delay) { (void)delay; return 0; }
int sceKernelPowerTick(SceKernelPowerTickType type) { (void)type; return 0; }
SceUID sceKernelCreateThread(const char *name, SceKernelThreadEntry entry, int initPriority, SceSize stackSize,
                             SceUInt attr, int cpuAffinityMask, const SceKernelThreadOptParam *option)
{ (void)name; (void)entry; (void)initPriority; (void)stackSize; (void)attr; (void)cpuAffinityMask; (void)option; return -1; }
int sceKernelStartThread(SceUID thid, SceSize arglen, void *argp) { (void)thid; (void)arglen; (void)argp; return -1; }

/* ---- the compiler: never called (hle_gxm_compile above stands for it) */
void shark_install_log_cb(void (*cb)(const char *msg, shark_log_level msg_level, int line)) { (void)cb; }

/* ---- what the Vita build has from its own files (vita/ff12_gfxq.c, pack_main.c's Vita debug) or the host build from
   host-only code the gxmhost edit turned off */
uint64_t ff12_present_frame;                       /* (0: the game's frame is used) */
int ff12_gspf;
long long ff12_dl_f0 = -1, ff12_dl_f1 = -1;
void ff12_gpu_sct_note(const char *s) { (void)s; }
void *ff12_gpu_mem_eff_begin(void) { return NULL; }
void ff12_gpu_mem_eff_end(void *save) { (void)save; }

/* ff12_gpu_shaders.h - the GS shaders of the GPU back-ends: GLSL (OpenGL ES 2) and Cg (the Vita). Included once, by
 * the back-end. Uniforms: see BeDraw in ff12_gpu_be.h. */
#ifndef FF12_GPU_SHADERS_H
#define FF12_GPU_SHADERS_H

/* --fog (BeDraw.fog): the GS's fogging after the texture function, before the alpha test - RGB = FOGCOL + ((RGB - FOGCOL)
   * F >> 8), alpha untouched (the GS manual's / PCSX2's software renderer's arithmetic; F 255 is not quite identity: it
   is exact hardware rounding, Unknown, beyond that). Render mode 1's F per vertex is the transform loop's (ff12_native.c
   vertex(): min(max((VF13.w - w) * VF13.z, VF13.x), I), truncated by FTOI4), interpolated linearly in screen space as the
   GS does: the vertex shader writes (F w, w), the perspective-correct interpolation of both divides back to the
   screen-linear F (the 1/32 keeps an integer F from rounding below itself, as v_col's) */
#define VS_FOG_GL \
    "  v_fog = vec2((floor(min(max((u_fog.w - p.w) * u_fog.z, u_fog.x), u_par.x)) + 1.0 / 32.0) * p.w, p.w);\n"
#define FS_FOG_GL \
    "  if (u_fogon > 0.5) {\n" \
    "    float fo = u_fogon > 1.5 ? u_fogc.w : floor(v_fog.x / v_fog.y);\n" \
    "    c.rgb = u_fogc.rgb + floor((c.rgb - u_fogc.rgb) * fo / 256.0);\n" \
    "  }\n"
#define VS_FOG_CG \
    "  v_fog = (floor(min(max((u_fog.w - p.w) * u_fog.z, u_fog.x), u_par.x)) + 1.0 / 32.0) * p.w;\n"
#define FS_FOG_CG(f) \
    "  c.rgb = u_fogc.rgb + floor((c.rgb - u_fogc.rgb) * (" f ") / 256.0);\n"

static const char *const vs_src __attribute__((unused)) =
    "attribute vec3 a_pos;\n"
    "attribute vec4 a_col;\n"
    "attribute vec3 a_stq;\n"
    "attribute float a_w;\n"
    "uniform vec2 u_scale;\n"
    "uniform float u_fogw;\n"      /* --fog 3 (BeDraw.fog): a_w is the vertex's F, W 1 */
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  float w = u_fogw > 0.5 ? 1.0 : a_w;\n"
    "  v_fog = vec2(u_fogw > 0.5 ? a_w + 1.0 / 32.0 : 255.0, 1.0);\n"
    "  gl_Position = vec4(a_pos.x * u_scale.x - w, a_pos.y * u_scale.y - w, a_pos.z * 2.0 - w, w);\n"
    "}\n";
static const char *const fs_src __attribute__((unused)) =
    "#ifdef GL_ES\nprecision highp float;\n#endif\n"
    "uniform sampler2D u_tex;\n"
    "uniform vec4 u_tsize;\n"      /* tw, th (the GS texture), the bound texture's width, height */
    "uniform vec4 u_toff;\n"       /* offset x, y in the bound texture; alpha scale (255 decoded, 128 render target); TME */
    "uniform vec4 u_mode;\n"       /* TFX, TCC, FST, wrap (WMS + 4 * WMT) */
    "uniform vec4 u_clamp;\n"      /* MINU, MAXU, MINV, MAXV (region clamp / repeat) */
    "uniform vec4 u_atest;\n"      /* ATE, ATST, AREF, invert */
    "uniform float u_afix;\n"      /* >= 0: the alpha written (blend C = FIX); -2: colour = alpha / 128, -1000 - F: colour = F / 128,
                                      -500: B = R, A = G (ff12_gpu_copy's block shuffle) */
    "uniform sampler2D u_pal;\n"   /* the CLUT, 256 x 1 (CLUT formats: the texture holds indices) */
    "uniform float u_palon;\n"     /* 1: palette u_pal; 2: and entries from u_prt where u_pidx says (--gpureint) */
    "uniform sampler2D u_pidx;\n"  /* 256 x 1: alpha 255 = the entry is texel (R + 256 (G % 16), B + 256 (G / 16)) of u_prt */
    "uniform sampler2D u_prt;\n"   /* the render target (or snapshot) the GPU CLUT entries are in (alpha / 128) */
    "uniform vec4 u_prtsz;\n"      /* its width, height */
    "uniform vec4 u_date;\n"       /* DATE (BeDraw.date: 1 drawn where the target's alpha MSB is 0, 2 where it is 1),
                                      the target's width, height; u_dtex: a copy of the target (window position) */
    "uniform sampler2D u_dtex;\n"
    "uniform float u_filt;\n"     /* --texfilt (BeDraw.filt): 1 bilinear - 4 taps, each wrapped and looked up as the GS
                                      does a tap, weighted; 0 the one point tap (the same maths as before); 2 (glyph
                                      batches) per vertex: MINV's bit 15 (RV_LOCAL_GL's rvf) */
    "uniform vec4 u_fogc;\n"     /* --fog (BeDraw.fog, fogc): FOGCOL R G B, the FOG register's F */
    "uniform float u_fogon;\n"   /* 0 none, 1 F per vertex (v_fog: F w, w - screen-linear), 2 F = u_fogc.w */
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  if (u_date.x > 0.5 && (texture2D(u_dtex, gl_FragCoord.xy / u_date.yz).a > 254.5 / 255.0) != (u_date.x > 1.5))\n"
    "    discard;\n"
    "  vec4 c = floor(v_col);\n"
    "#ifndef TFL\n#define TFL u_filt\n#endif\n"
    "  if (u_toff.w > 0.5) {\n"
    "    vec2 uc = u_mode.z > 0.5 ? v_stq.xy : v_stq.xy / v_stq.z * u_tsize.xy;\n"
    "    vec2 i0 = floor(uc), fw = vec2(0.0);\n"
    "    if (TFL > 0.5) { uc -= 0.5; i0 = floor(uc); fw = uc - i0; }\n"
    "    vec4 ta = vec4(0.0);\n"
    "    float ms = mod(u_mode.w, 4.0), mt = floor(u_mode.w / 4.0);\n"
    "    for (int k = 0; k < 4; k++) {\n"
    "    vec2 o = vec2(mod(float(k), 2.0), floor(float(k) / 2.0));\n"
    "    vec2 uv = i0 + o;\n"
    "    if (ms < 0.5) uv.x = mod(uv.x, u_tsize.x); else if (ms < 1.5) uv.x = clamp(uv.x, 0.0, u_tsize.x - 1.0);\n"
    "    else if (ms < 2.5) uv.x = clamp(uv.x, u_clamp.x, u_clamp.y); else uv.x = mod(uv.x, u_clamp.x + 1.0) + u_clamp.y;\n"
    "    if (mt < 0.5) uv.y = mod(uv.y, u_tsize.y); else if (mt < 1.5) uv.y = clamp(uv.y, 0.0, u_tsize.y - 1.0);\n"
    "    else if (mt < 2.5) uv.y = clamp(uv.y, u_clamp.z, u_clamp.w); else uv.y = mod(uv.y, u_clamp.z + 1.0) + u_clamp.w;\n"
    "    vec4 t = texture2D(u_tex, (uv + u_toff.xy + 0.5) / u_tsize.zw);\n"
    "    if (u_palon > 0.5) {\n"
    "      vec2 pc = vec2((floor(t.r * 255.0 + 0.5) + 0.5) / 256.0, 0.5);\n"
    "      vec4 q = vec4(0.0);\n"
    "      if (u_palon > 1.5) q = texture2D(u_pidx, pc);\n"
    "      if (q.a > 0.5) {\n"
    "        float g = floor(q.g * 255.0 + 0.5), gy = floor(g / 16.0);\n"
    "        vec2 xy = vec2(floor(q.r * 255.0 + 0.5) + 256.0 * (g - 16.0 * gy), floor(q.b * 255.0 + 0.5) + 256.0 * gy);\n"
    "        t = texture2D(u_prt, (xy + 0.5) / u_prtsz.xy);\n"
    "        t.a = t.a * 128.0 / 255.0;\n"
    "      } else t = texture2D(u_pal, pc);\n"
    "    }\n"
    "    vec2 wv = mix(1.0 - fw, fw, o);\n"
    "    ta += t * (wv.x * wv.y);\n"
    "    if (TFL < 0.5) break;\n"
    "    }\n"
    "    vec4 t = ta;\n"
    "    t = floor(vec4(t.rgb * 255.0, u_toff.z < 0.0 ? -u_toff.z - 1.0 : t.a * u_toff.z) + 0.5);\n"
    "    if (u_mode.x < 0.5) { c.rgb = floor(t.rgb * c.rgb / 128.0); if (u_mode.y > 0.5) c.a = floor(t.a * c.a / 128.0); }\n"
    "    else if (u_mode.x < 1.5) { c.rgb = t.rgb; if (u_mode.y > 0.5) c.a = t.a; }\n"
    "    else { c.rgb = floor(t.rgb * c.rgb / 128.0) + c.a; if (u_mode.y > 0.5) c.a = u_mode.x < 2.5 ? t.a + c.a : t.a; }\n"
    "    c = clamp(c, 0.0, 255.0);\n"
    "  }\n"
    FS_FOG_GL
    "  if (u_atest.x > 0.5) {\n"
    "    float a = c.a, r = u_atest.z, m = u_atest.y; bool pass;\n"
    "    if (m < 0.5) pass = false; else if (m < 1.5) pass = true; else if (m < 2.5) pass = a < r;\n"
    "    else if (m < 3.5) pass = a <= r; else if (m < 4.5) pass = a == r; else if (m < 5.5) pass = a >= r;\n"
    "    else if (m < 6.5) pass = a > r; else pass = a != r;\n"
    "    if (pass == (u_atest.w > 0.5)) discard;\n"
    "  }\n"
    "  if (u_afix < -400.0 && u_afix > -600.0) { c.b = c.r; c.a = c.g; }\n"
    "  else if (u_afix < -1.5) { float k = u_afix < -999.0 ? -u_afix - 1000.0 : c.a; c.rgb = vec3(min(k * 255.0 / 128.0, 255.0)); }\n"
    "  if (u_afix >= 0.0) c.a = u_afix;\n"
    /* (afix -0.5: an exact copy between targets, --fxmemo: llvmpipe's float -> unorm8 conversion rounds k / 255 down
       for some k, a copy then loses 1; the bias keeps k under either rounding) */
    "  float eb = (u_afix > -0.75 && u_afix < -0.25) ? 0.25 : 0.0;\n"
    "  if (u_date.w > 0.5) c.rgb = c.rgb * 0.35 + vec3(255.0, 0.0, 255.0) * 0.65;\n"   /* --pinkfb: BeDraw.pink (u_date.w) */
    "  gl_FragColor = vec4((c.rgb + eb) / 255.0, min(c.a / 128.0, 1.0));\n"
    "}\n";

/* a native render mode's vertex shader (BeNative): the VU transform loop's maths on the GPU, clip space out (the GPU
   clips; S T Q times w as the GS's screen-linear S / Q needs). The colour goes out 1/32 above its integer value: the
   GPU interpolates it with perspective (w differs per vertex), and a constant 128 can arrive as 127.99998, which the
   fragment shader's floor() made 127. The castle interior's floor (alpha test GEQUAL 0x40, texel alpha 0x40, vertex
   alpha 0x80: exactly on the threshold) then failed its alpha test: missing (black) on the host, in streaks on the Vita.
   The GS-path shader has w = 1 (screen-linear, as the GS's Gouraud) and does not need it */
static const char *const vs_native_src __attribute__((unused)) =
    "attribute vec4 a_pos;\n"
    "attribute vec4 a_col;\n"
    "attribute vec3 a_st;\n"
    "uniform vec2 u_scale;\n"
    "uniform vec4 u_m0, u_m1, u_m2, u_m3, u_cs, u_par, u_xf, u_fog;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  vec4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3 * a_pos.w;\n"
    "  v_col = floor(clamp(u_cs * a_col, 0.0, u_par.x)) + 1.0 / 32.0;\n"   /* (see below) */
    "  v_stq = vec3(a_st.x + u_par.y, a_st.y + u_par.z, a_st.z);\n"
    VS_FOG_GL
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w, yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  gl_Position = vec4(xh * u_scale.x - p.w, yh * u_scale.y - p.w, p.z * u_xf.w * 2.0 - p.w, p.w);\n"
    "}\n";
static const char *const vs_native_gxm __attribute__((unused)) =
    "void main(float4 a_pos, float4 a_col, float3 a_st, uniform float2 u_scale, uniform float4 u_m0, uniform float4 u_m1,\n"
    "          uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_cs, uniform float4 u_par, uniform float4 u_xf,\n"
    "          uniform float4 u_fog,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float out v_fog : TEXCOORD5) {\n"
    "  float4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3 * a_pos.w;\n"
    "  v_col = floor(clamp(u_cs * a_col, 0.0, u_par.x)) + 1.0 / 32.0;\n"
    "  v_stq = float3(a_st.x + u_par.y, a_st.y + u_par.z, a_st.z);\n"
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w;\n"
    "  float yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  v_pix = float3(xh, yh, p.w);\n"
    VS_FOG_CG
    "  v_position = float4(xh * u_scale.x - p.w, yh * u_scale.y - p.w, p.z * u_xf.w * 2.0 - p.w, p.w);\n"
    "}\n";

/* --envgpu (envgpu2 2026-11-12): the lit env items' vertex shader - ff12_nenv.c draw_lit's per-vertex lighting (the lit
   modules 0x21b / 0x443 in plain floats: the normal's products, the point light's 1 / |d|^3, the colour rows, times the
   vertex colour, clamped, truncated) in front of the native vertex shader's (BeNative: the colour scale, the transform,
   fog). VtxL: a_nrm / a_col int16 as unpacked. The same outputs as vs_native (its fragment programs are used) */
#define VS_LIT_GL \
    "  vec3 nr = a_nrm.xyz * (1.0 / 32768.0);\n" \
    "  float nw = a_nrm.w * (1.0 / 32768.0);\n" \
    "  vec3 nl = u_n0.xyz * nr.x + u_n1.xyz * nr.y + u_n2.xyz * nr.z;\n" \
    "  float lw;\n" \
    "  if (u_lp.w > 0.5) {\n" \
    "    vec3 dl = a_pos.xyz - u_lp.xyz;\n" \
    "    float dd = dot(dl, dl);\n" \
    "    float pr = dd > 0.0 ? inversesqrt(dd) : 0.0;\n" \
    "    nl.z = -dot(dl, nr) * (pr * pr * pr);\n" \
    "    lw = nw;\n" \
    "  } else {\n" \
    "    lw = nw > 0.0 ? nw * abs(nl.x) : 0.0;\n" \
    "    lw = lw * lw;\n" \
    "  }\n" \
    "  vec3 lt = max(nl, 0.0);\n" \
    "  vec4 lc = floor(clamp((u_l0 * lt.x + u_l1 * lt.y + u_l2 * lt.z + u_l3 * lw) * a_col, 0.0, 255.0));\n"
#define VS_LIT_CG \
    "  float3 nr = a_nrm.xyz * (1.0 / 32768.0);\n" \
    "  float nw = a_nrm.w * (1.0 / 32768.0);\n" \
    "  float3 nl = u_n0.xyz * nr.x + u_n1.xyz * nr.y + u_n2.xyz * nr.z;\n" \
    "  float lw;\n" \
    "  if (u_lp.w > 0.5) {\n" \
    "    float3 dl = a_pos.xyz - u_lp.xyz;\n" \
    "    float dd = dot(dl, dl);\n" \
    "    float pr = dd > 0.0 ? rsqrt(dd) : 0.0;\n" \
    "    nl.z = -dot(dl, nr) * (pr * pr * pr);\n" \
    "    lw = nw;\n" \
    "  } else {\n" \
    "    lw = nw > 0.0 ? nw * abs(nl.x) : 0.0;\n" \
    "    lw = lw * lw;\n" \
    "  }\n" \
    "  float3 lt = max(nl, 0.0);\n" \
    "  float4 lc = floor(clamp((u_l0 * lt.x + u_l1 * lt.y + u_l2 * lt.z + u_l3 * lw) * a_col, 0.0, 255.0));\n"
static const char *const vs_nlit_src __attribute__((unused)) =
    "attribute vec4 a_pos;\n"
    "attribute vec4 a_nrm;\n"
    "attribute vec4 a_col;\n"
    "attribute vec3 a_st;\n"
    "uniform vec2 u_scale;\n"
    "uniform vec4 u_m0, u_m1, u_m2, u_m3, u_cs, u_par, u_xf, u_fog;\n"
    "uniform vec4 u_n0, u_n1, u_n2, u_l0, u_l1, u_l2, u_l3, u_lp;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  vec4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3 * a_pos.w;\n"
    VS_LIT_GL
    "  v_col = floor(clamp(u_cs * lc, 0.0, u_par.x)) + 1.0 / 32.0;\n"
    "  v_stq = vec3(a_st.x + u_par.y, a_st.y + u_par.z, a_st.z);\n"
    VS_FOG_GL
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w, yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  gl_Position = vec4(xh * u_scale.x - p.w, yh * u_scale.y - p.w, p.z * u_xf.w * 2.0 - p.w, p.w);\n"
    "}\n";
static const char *const vs_nlit_gxm __attribute__((unused)) =
    "void main(float4 a_pos, float4 a_nrm, float4 a_col, float3 a_st, uniform float2 u_scale, uniform float4 u_m0, uniform float4 u_m1,\n"
    "          uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_cs, uniform float4 u_par, uniform float4 u_xf,\n"
    "          uniform float4 u_fog, uniform float4 u_n0, uniform float4 u_n1, uniform float4 u_n2, uniform float4 u_l0,\n"
    "          uniform float4 u_l1, uniform float4 u_l2, uniform float4 u_l3, uniform float4 u_lp,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float out v_fog : TEXCOORD5) {\n"
    "  float4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3 * a_pos.w;\n"
    VS_LIT_CG
    "  v_col = floor(clamp(u_cs * lc, 0.0, u_par.x)) + 1.0 / 32.0;\n"
    "  v_stq = float3(a_st.x + u_par.y, a_st.y + u_par.z, a_st.z);\n"
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w;\n"
    "  float yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  v_pix = float3(xh, yh, p.w);\n"
    VS_FOG_CG
    "  v_position = float4(xh * u_scale.x - p.w, yh * u_scale.y - p.w, p.z * u_xf.w * 2.0 - p.w, p.w);\n"
    "}\n";

/* --wgpu 1 (wgpu 2026-11-26, ff12_nwater.c): the water surface program's per-vertex maths (unit 76c395f2, VU 30 + i
   the vertex's wave data: x height, z w texture offsets) on the GPU. VtxN as: a_pos x z the grid position, y the height,
   a_st x y the offsets (raw), a_col x y the grid row / column. Uniforms (BeWater): u_wc VF10 (the colour, alpha) (BeWater.w[0], the grid,
   is applied on the GS side), u_w1 (VF16 y = the y floor, VF19 y = the height scale, VF11 x = brightness / height, VF11 y = offset scale),
   u_w2 (brightness max, min, colour max, min), u_w3 the screen ST (VF26 xy offset, VF27 xy scale) or the grid's own
   UV (u0, v0, u step a row, v step a column), u_w4 the clip box (VF01 xyz) and w 1 = screen ST. Out in window
   coordinates with W 1 (as the GS path: colour, S T and Z screen-linear, Q 1); a vertex outside the box (ADC) or
   behind the eye gets the clip distance -1e9 (Z: the tag's XYZF2 takes FTOI4's word >> 4, i.e. floor(z / w)): its triangles are not drawn (the program's rule; the GL form clips them
   at the far plane instead). The same outputs as vs_native (its fragment programs are used) */
#define VS_WATER_BODY(F2, F3, F4) \
    "  float h = a_pos.y;\n" \
    "  float x = a_pos.x, z = a_pos.z;\n" \
    "  float y = max(u_w1.x, u_w1.y * h);\n" \
    "  float b = max(min(1.0 + h * u_w1.z, u_w2.x), u_w2.y);\n" \
    "  " F3 " rgb = max(min(u_wc.xyz * b, u_w2.z), u_w2.w);\n" \
    "  v_col = " F4 "(floor(clamp(rgb, 0.0, 255.0)), u_wc.w) + 1.0 / 32.0;\n" \
    "  " F4 " p = u_m0 * x + u_m1 * y + u_m2 * z + u_m3;\n" \
    "  float iw = p.w > 0.0 ? 1.0 / p.w : 0.0;\n" \
    "  " F3 " sv = p.xyz * iw;\n" \
    "  bool vin = p.w > 0.0 && sv.x >= 0.0 && sv.y >= 0.0 && sv.z >= 0.0 && sv.x <= u_w4.x && sv.y <= u_w4.y && sv.z <= u_w4.z;\n" \
    "  " F2 " st = u_w4.w > 0.5 ? (sv.xy - u_w3.xy) * u_w3.zw : u_w3.xy + a_col.xy * u_w3.zw;\n" \
    "  st += a_st.xy * u_w1.w;\n" \
    "  v_stq = " F3 "(st, 1.0);\n" \
    "  float xh = sv.x + u_xf.z - u_xf.x, yh = sv.y + u_xf.z - u_xf.y;\n" \
    "  if (!vin) { xh = 0.0; yh = 0.0; }\n"
static const char *const vs_water_src __attribute__((unused)) =
    "attribute vec4 a_pos;\n"
    "attribute vec4 a_col;\n"
    "attribute vec3 a_st;\n"
    "uniform vec2 u_scale;\n"
    "uniform vec4 u_m0, u_m1, u_m2, u_m3, u_xf, u_wc, u_w1, u_w2, u_w3, u_w4;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    VS_WATER_BODY("vec2", "vec3", "vec4")
    "  v_fog = vec2(255.0, 1.0);\n"
    "  gl_Position = vec4(xh * u_scale.x - 1.0, yh * u_scale.y - 1.0, vin ? floor(sv.z) * u_xf.w * 2.0 - 1.0 : 2.0, 1.0);\n"
    "}\n";
static const char *const vs_water_gxm __attribute__((unused)) =
    "void main(float4 a_pos, float4 a_col, float3 a_st, uniform float2 u_scale, uniform float4 u_m0, uniform float4 u_m1,\n"
    "          uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_xf, uniform float4 u_wc,\n"
    "          uniform float4 u_w1, uniform float4 u_w2, uniform float4 u_w3, uniform float4 u_w4,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float out v_fog : TEXCOORD5, float out v_clip : CLP0) {\n"
    VS_WATER_BODY("float2", "float3", "float4")
    "  v_pix = float3(xh, yh, 1.0);\n"
    "  v_fog = 255.0;\n"
    "  v_clip = vin ? 1.0 : -1.0e9;\n"
    "  v_position = float4(xh * u_scale.x - 1.0, yh * u_scale.y - 1.0, floor(sv.z) * u_xf.w * 2.0 - 1.0, 1.0);\n"
    "}\n";

/* --wg2 1 (W2a, lane W2 2026-11-26): vs_water with the call's own 16-byte wave words as the vertex (a_w: the height, the
   two texture offsets; a_rc: row, column) and the grid sums as uniforms (u_g[i].x: x of row i, .y: z of column i; the
   GS side's sums) - the same inputs, the same maths as vs_water (Vita only; the GL back-end draws kind 6's form) */
static const char *const vs_water2_gxm __attribute__((unused)) =
    "void main(float3 a_w, float2 a_rc, uniform float2 u_scale, uniform float4 u_m0, uniform float4 u_m1,\n"
    "          uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_xf, uniform float4 u_wc,\n"
    "          uniform float4 u_w1, uniform float4 u_w2, uniform float4 u_w3, uniform float4 u_w4, uniform float4 u_g[64],\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float out v_fog : TEXCOORD5, float out v_clip : CLP0) {\n"
    "  float h = a_w.x;\n"
    "  float x = u_g[(int)a_rc.x].x, z = u_g[(int)a_rc.y].y;\n"
    "  float y = max(u_w1.x, u_w1.y * h);\n"
    "  float b = max(min(1.0 + h * u_w1.z, u_w2.x), u_w2.y);\n"
    "  float3 rgb = max(min(u_wc.xyz * b, u_w2.z), u_w2.w);\n"
    "  v_col = float4(floor(clamp(rgb, 0.0, 255.0)), u_wc.w) + 1.0 / 32.0;\n"
    "  float4 p = u_m0 * x + u_m1 * y + u_m2 * z + u_m3;\n"
    "  float iw = p.w > 0.0 ? 1.0 / p.w : 0.0;\n"
    "  float3 sv = p.xyz * iw;\n"
    "  bool vin = p.w > 0.0 && sv.x >= 0.0 && sv.y >= 0.0 && sv.z >= 0.0 && sv.x <= u_w4.x && sv.y <= u_w4.y && sv.z <= u_w4.z;\n"
    "  float2 st = u_w4.w > 0.5 ? (sv.xy - u_w3.xy) * u_w3.zw : u_w3.xy + a_rc.xy * u_w3.zw;\n"
    "  st += a_w.yz * u_w1.w;\n"
    "  v_stq = float3(st, 1.0);\n"
    "  float xh = sv.x + u_xf.z - u_xf.x, yh = sv.y + u_xf.z - u_xf.y;\n"
    "  if (!vin) { xh = 0.0; yh = 0.0; }\n"
    "  v_pix = float3(xh, yh, 1.0);\n"
    "  v_fog = 255.0;\n"
    "  v_clip = vin ? 1.0 : -1.0e9;\n"
    "  v_position = float4(xh * u_scale.x - 1.0, yh * u_scale.y - 1.0, floor(sv.z) * u_xf.w * 2.0 - 1.0, 1.0);\n"
    "}\n";

/* --sv7 1 (lane SV7 2026-11-29): VU1 unit 7429be93 (strip vertices) on the GPU from the call's raw vertex block (48 bytes
   a vertex: a_st S T Q, a_col RGBA floats, a_pos XYZ) with the call's constants as uniforms (BeS7Sub: u_m0-3 VF28-31,
   u_cs VF27, u_par VF26 xy the ST offset, u_box VU 8): the program's maths - transform, 1 / w, x y z / w, S T Q / w
   (S T plus the offset), the colour times the scale clamped to 0..255 and truncated - in window coordinates with W 1
   (screen-linear as the GS). Its box test (inside: 0 < v < box in x, y and z) by the clip distance: a vertex outside
   kills its triangles (the program's ADC on it and the next two), as vs_water's. The same outputs as vs_native */
static const char *const vs_strip7_gxm __attribute__((unused)) =
    "void main(float3 a_st, float4 a_col, float3 a_pos, uniform float2 u_scale, uniform float4 u_m0, uniform float4 u_m1,\n"
    "          uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_cs, uniform float4 u_par, uniform float4 u_box,\n"
    "          uniform float4 u_xf,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float out v_fog : TEXCOORD5, float out v_clip : CLP0) {\n"
    "  float4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3;\n"
    "  float iw = p.w != 0.0 ? 1.0 / p.w : 0.0;\n"
    "  float3 sv = p.xyz * iw;\n"
    "  bool vin = p.w != 0.0 && sv.x > 0.0 && sv.y > 0.0 && sv.z > 0.0 && sv.x < u_box.x && sv.y < u_box.y && sv.z < u_box.z;\n"
    "  v_col = floor(clamp(a_col * u_cs, 0.0, 255.0)) + 1.0 / 32.0;\n"
    "  v_stq = float3(a_st.x + u_par.x, a_st.y + u_par.y, a_st.z) * iw;\n"
    "  float xh = sv.x + u_xf.z - u_xf.x, yh = sv.y + u_xf.z - u_xf.y;\n"
    "  if (!vin) { xh = 0.0; yh = 0.0; }\n"
    "  v_pix = float3(xh, yh, 1.0);\n"
    "  v_fog = 255.0;\n"
    "  v_clip = vin ? 1.0 : -1.0e9;\n"
    "  v_position = float4(xh * u_scale.x - 1.0, yh * u_scale.y - 1.0, floor(sv.z) * u_xf.w * 2.0 - 1.0, 1.0);\n"
    "}\n";

/* --mflush 16 (lane MFUSE 2026-12-05): unit b78e's two passes in one draw - the GS vertex shader (W 1, window coordinates)
   with pass 2's colour and S T beside pass 1's (VtxF: a_col2, a_st2; Q shared; a_st2.zw: --mflush 128's texture 2 size,
   VtxF.pad, 0 otherwise); the fused fragment variant (V_FUSE,
   vita/ff12_gpu_gxm.c variant_src) samples the texture at both and returns Cs1 * As1 + Cs2 * As2, As1 */
static const char *const vs_fuse_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float4 a_col, float3 a_stq, float4 a_col2, float4 a_st2, uniform float2 u_scale,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float4 out v_co2 : TEXCOORD3, float4 out v_st2 : TEXCOORD4) {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_co2 = a_col2 * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  v_st2 = a_st2;\n"
    "  v_pix = float3(a_pos.xy, 1.0);\n"
    "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";

/* --sv8 1 (lane SV8 2026-11-29): vs_strip7 plus a screen term in S T (u_par zw times x / w, y / w: unit f42f's ST from
   the screen position; zero for unit 7429's calls, which then come out as vs_strip7's) - made instead of vs_strip7 when
   --sv8 is on */
static const char *const vs_strip8_gxm __attribute__((unused)) =
    "void main(float3 a_st, float4 a_col, float3 a_pos, uniform float2 u_scale, uniform float4 u_m0, uniform float4 u_m1,\n"
    "          uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_cs, uniform float4 u_par, uniform float4 u_box,\n"
    "          uniform float4 u_xf,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float out v_fog : TEXCOORD5, float out v_clip : CLP0) {\n"
    "  float4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3;\n"
    "  float iw = p.w != 0.0 ? 1.0 / p.w : 0.0;\n"
    "  float3 sv = p.xyz * iw;\n"
    "  bool vin = p.w != 0.0 && sv.x > 0.0 && sv.y > 0.0 && sv.z > 0.0 && sv.x < u_box.x && sv.y < u_box.y && sv.z < u_box.z;\n"
    "  v_col = floor(clamp(a_col * u_cs, 0.0, 255.0)) + 1.0 / 32.0;\n"
    "  v_stq = float3(a_st.x + u_par.x + u_par.z * sv.x, a_st.y + u_par.y + u_par.w * sv.y, a_st.z) * iw;\n"
    "  float xh = sv.x + u_xf.z - u_xf.x, yh = sv.y + u_xf.z - u_xf.y;\n"
    "  if (!vin) { xh = 0.0; yh = 0.0; }\n"
    "  v_pix = float3(xh, yh, 1.0);\n"
    "  v_fog = 255.0;\n"
    "  v_clip = vin ? 1.0 : -1.0e9;\n"
    "  v_position = float4(xh * u_scale.x - 1.0, yh * u_scale.y - 1.0, floor(sv.z) * u_xf.w * 2.0 - 1.0, 1.0);\n"
    "}\n";

/* render mode 2's vertex shader (BeNative2): the transform, the lighting (two 4-direction light matrices, 6 light
   colours and an ambient, times the vertex colour, clamped, by a flag at least the vertex colour) - the strip loop's
   maths in float; S T 1 (the GS's S / Q, T / Q with Q = 1 / w) */
static const char *const vs_native2_src __attribute__((unused)) =
    "attribute vec3 a_pos;\n"
    "attribute vec3 a_nrm;\n"
    "attribute vec4 a_col;\n"
    "attribute vec2 a_st;\n"
    "uniform vec2 u_scale;\n"
    "uniform vec4 u_m0, u_m1, u_m2, u_m3, u_l0, u_l1, u_l2, u_l3, u_l4, u_l5, u_k0, u_k1, u_k2, u_k3, u_k4, u_k5, u_k6;\n"
    "uniform vec4 u_par, u_xf;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  v_fog = vec2(255.0, 1.0);\n"
    "  vec4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3;\n"
    "  vec3 nr = a_nrm;\n"
    "  if (u_par.y > 0.5) { float nd = dot(nr, nr); if (nd > 0.0) nr = nr * inversesqrt(nd); }\n"
    "  vec4 la = max(u_l0 * nr.x + u_l1 * nr.y + u_l2 * nr.z, 0.0);\n"
    "  vec4 lb = max(u_l3 * nr.x + u_l4 * nr.y + u_l5 * nr.z, 0.0);\n"
    "  vec3 lit = u_k0.xyz * la.x + u_k1.xyz * la.y + u_k2.xyz * la.z + u_k3.xyz * lb.x + u_k4.xyz * lb.y + u_k5.xyz * lb.z + u_k6.xyz;\n"
    "  vec4 c = clamp(a_col * vec4(lit, u_k6.w), 0.0, 1.0);\n"
    "  if (u_par.x < 0.5) c.rgb = max(c.rgb, a_col.rgb);\n"
    "  v_col = floor(c * 255.0);\n"
    "  v_stq = vec3(a_st, 1.0);\n"
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w, yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  gl_Position = vec4(xh * u_scale.x - p.w, yh * u_scale.y - p.w, p.z * u_xf.w * 2.0 - p.w, p.w);\n"
    "}\n";
static const char *const vs_native2_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float3 a_nrm, float4 a_col, float2 a_st, uniform float2 u_scale, uniform float4 u_m0,\n"
    "          uniform float4 u_m1, uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_l0, uniform float4 u_l1,\n"
    "          uniform float4 u_l2, uniform float4 u_l3, uniform float4 u_l4, uniform float4 u_l5, uniform float4 u_k0,\n"
    "          uniform float4 u_k1, uniform float4 u_k2, uniform float4 u_k3, uniform float4 u_k4, uniform float4 u_k5,\n"
    "          uniform float4 u_k6, uniform float4 u_par, uniform float4 u_xf,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2) {\n"
    "  float4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3;\n"
    "  float3 nr = a_nrm;\n"
    "  float nd = dot(nr, nr);\n"
    "  if (u_par.y > 0.5 && nd > 0.0) nr = nr * rsqrt(nd);\n"
    "  float4 la = max(u_l0 * nr.x + u_l1 * nr.y + u_l2 * nr.z, 0.0);\n"
    "  float4 lb = max(u_l3 * nr.x + u_l4 * nr.y + u_l5 * nr.z, 0.0);\n"
    "  float3 lit = u_k0.xyz * la.x + u_k1.xyz * la.y + u_k2.xyz * la.z + u_k3.xyz * lb.x + u_k4.xyz * lb.y + u_k5.xyz * lb.z + u_k6.xyz;\n"
    "  float4 c = clamp(a_col * float4(lit, u_k6.w), 0.0, 1.0);\n"
    "  if (u_par.x < 0.5) c.xyz = max(c.xyz, a_col.xyz);\n"
    "  v_col = floor(c * 255.0);\n"
    "  v_stq = float3(a_st, 1.0);\n"
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w;\n"
    "  float yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  v_pix = float3(xh, yh, p.w);\n"
    "  v_position = float4(xh * u_scale.x - p.w, yh * u_scale.y - p.w, p.z * u_xf.w * 2.0 - p.w, p.w);\n"
    "}\n";

/* --cchar (ff12_cchar.h): render mode 2's vertex shader with the skinning in front (the skinning modules' maths: the
   model's x scaled by u_skin.x, position' = sum over the vertex's matrices of (C0 x + C1 y + C2 z + C3) * weight, the
   normal the same without C3; rigid (u_skin.y 1): one matrix, no weight); then the transform and lighting of
   vs_native2. VtxC: a_nrm 1.15 fixed, a_col 0..1, a_bi the palette slots (matrix k = u_bpal[4k .. 4k + 3]).
   u_clip (BeCharSub.clip, --nchar 3): with w on, a vertex at w <= 0 or outside the box (0, u_clip.x / y / z) in GS
   screen coordinates (native2's test: x / w, y / w, z / w with the depth offset) gets the clip distance -1e9, every
   other 1: a triangle with such a corner is clipped to a sliver at its other edge (no pixel) - render mode 2's strip
   loop drops it (the ADC bit at mem[33].w). The Vita: the hardware's user clip plane (CLP0); OpenGL ES 2 has none:
   v_clip is a varying and the characters' fragment shader discards below 0 (fs_char_clip) */
#define VS_CHAR_SKIN_GL \
    "  vec3 q = vec3(a_pos.x * u_skin.x, a_pos.y, a_pos.z);\n" \
    "  vec3 nq = vec3(a_nrm.x * u_skin.x, a_nrm.y, a_nrm.z) * (1.0 / 32768.0);\n" \
    "  int b0 = int(a_bi.x) * 4, b1 = int(a_bi.y) * 4, b2 = int(a_bi.z) * 4, b3 = int(a_bi.w) * 4;\n" \
    "  vec3 w = u_skin.y < 1.5 ? vec3(1.0, 0.0, 0.0) : (u_skin.y < 2.5 ? vec3(a_w.x, a_w.y, 0.0) : a_w);\n" \
    "  float w3 = u_skin.y > 3.5 ? 1.0 - w.x - w.y - w.z : 0.0;\n" \
    "  vec3 sp = (u_bpal[b0].xyz * q.x + u_bpal[b0 + 1].xyz * q.y + u_bpal[b0 + 2].xyz * q.z + u_bpal[b0 + 3].xyz) * w.x\n" \
    "          + (u_bpal[b1].xyz * q.x + u_bpal[b1 + 1].xyz * q.y + u_bpal[b1 + 2].xyz * q.z + u_bpal[b1 + 3].xyz) * w.y\n" \
    "          + (u_bpal[b2].xyz * q.x + u_bpal[b2 + 1].xyz * q.y + u_bpal[b2 + 2].xyz * q.z + u_bpal[b2 + 3].xyz) * w.z\n" \
    "          + (u_bpal[b3].xyz * q.x + u_bpal[b3 + 1].xyz * q.y + u_bpal[b3 + 2].xyz * q.z + u_bpal[b3 + 3].xyz) * w3;\n" \
    "  vec3 sn = (u_bpal[b0].xyz * nq.x + u_bpal[b0 + 1].xyz * nq.y + u_bpal[b0 + 2].xyz * nq.z) * w.x\n" \
    "          + (u_bpal[b1].xyz * nq.x + u_bpal[b1 + 1].xyz * nq.y + u_bpal[b1 + 2].xyz * nq.z) * w.y\n" \
    "          + (u_bpal[b2].xyz * nq.x + u_bpal[b2 + 1].xyz * nq.y + u_bpal[b2 + 2].xyz * nq.z) * w.z\n" \
    "          + (u_bpal[b3].xyz * nq.x + u_bpal[b3 + 1].xyz * nq.y + u_bpal[b3 + 2].xyz * nq.z) * w3;\n"
/* --ncunk 1 (ff12_cchar.c nc_xpass, u_par.z 3): the root-flag strip loop's extra pass - S T from the screen position and
   the view-space normal: ((x, y) / w - VU 29.xy) / 512 + VU 64.x * (R n).xy with y negated (R: VU 24-26 as u_l0-2, the
   rest of u_env: VU 29.xy, VU 64.x, the alpha), the colour (128, 128, 128, alpha) */
#define VS_CHAR_SCREEN_GL \
    "    vec2 rn = (u_l0.xy * sn.x + u_l1.xy * sn.y + u_l2.xy * sn.z) * u_env.z;\n" \
    "    st = (p.xy * (1.0 / p.w) - u_env.xy) * (1.0 / 512.0) + vec2(rn.x, -rn.y);\n" \
    "    v_col = vec4(128.0, 128.0, 128.0, u_env.w);\n"
static const char *const vs_char_src __attribute__((unused)) =
    "attribute vec3 a_pos;\n"
    "attribute vec3 a_nrm;\n"
    "attribute vec4 a_col;\n"
    "attribute vec2 a_st;\n"
    "attribute vec4 a_bi;\n"
    "attribute vec3 a_w;\n"
    "uniform vec2 u_scale;\n"
    "uniform vec4 u_m0, u_m1, u_m2, u_m3, u_l0, u_l1, u_l2, u_l3, u_l4, u_l5, u_k0, u_k1, u_k2, u_k3, u_k4, u_k5, u_k6;\n"
    "uniform vec4 u_par, u_xf, u_skin, u_env;\n"
    "uniform vec4 u_bpal[96];\n"
    "uniform vec4 u_clip;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying highp float v_clip;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  v_fog = vec2(255.0, 1.0);\n"
    VS_CHAR_SKIN_GL
    "  if (u_par.y > 0.5) { float nd = dot(sn, sn); if (nd > 0.0) sn = sn * inversesqrt(nd); }\n"
    "  vec4 p = u_m0 * sp.x + u_m1 * sp.y + u_m2 * sp.z + u_m3;\n"
    "  p.z += u_skin.z * p.w;\n"
    "  vec4 la = max(u_l0 * sn.x + u_l1 * sn.y + u_l2 * sn.z, 0.0);\n"
    "  vec4 lb = max(u_l3 * sn.x + u_l4 * sn.y + u_l5 * sn.z, 0.0);\n"
    "  vec3 lit = u_k0.xyz * la.x + u_k1.xyz * la.y + u_k2.xyz * la.z + u_k3.xyz * lb.x + u_k4.xyz * lb.y + u_k5.xyz * lb.z + u_k6.xyz;\n"
    "  vec4 lw = vec4(lit, u_k6.w);\n"
    "  lw += (1.0 - lw) * u_par.w;\n"
    "  vec4 c = clamp(a_col * lw, 0.0, 1.0);\n"
    "  if (u_skin.w < 0.5) c.rgb = max(c.rgb, a_col.rgb);\n"
    "  v_col = floor(c * 255.0);\n"
    "  vec2 st = a_st;\n"
    "  if (u_par.z > 2.5) {\n"
    VS_CHAR_SCREEN_GL
    "  } else if (u_par.z > 0.5) {\n"
    "    vec3 r = sn * (2.0 * dot(sn, u_env.xyz)) - u_env.xyz;\n"
    "    if (u_par.z < 1.5) { r.y += 1.0; r = r * (0.5 * inversesqrt(dot(r, r))) + 0.5; st = r.xz; }\n"
    "    else { r.z += 1.0; r = 0.5 - r * (0.5 * inversesqrt(dot(r, r))); st = r.xy; }\n"
    "  }\n"
    "  v_stq = vec3(st, 1.0);\n"
    "  vec3 sv = p.xyz * (1.0 / p.w);\n"
    "  bool vin = p.w > 0.0 && sv.x > 0.0 && sv.x < u_clip.x && sv.y > 0.0 && sv.y < u_clip.y && sv.z > 0.0 && sv.z < u_clip.z;\n"
    "  v_clip = u_clip.w > 0.5 && !vin ? -1.0e9 : 1.0;\n"
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w, yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  gl_Position = vec4(xh * u_scale.x - p.w, yh * u_scale.y - p.w, p.z * u_xf.w * 2.0 - p.w, p.w);\n"
    "}\n";
static const char *const vs_char_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float3 a_nrm, float4 a_col, float2 a_st, float4 a_bi, float3 a_w, uniform float2 u_scale,\n"
    "          uniform float4 u_m0, uniform float4 u_m1, uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_l0,\n"
    "          uniform float4 u_l1, uniform float4 u_l2, uniform float4 u_l3, uniform float4 u_l4, uniform float4 u_l5,\n"
    "          uniform float4 u_k0, uniform float4 u_k1, uniform float4 u_k2, uniform float4 u_k3, uniform float4 u_k4,\n"
    "          uniform float4 u_k5, uniform float4 u_k6, uniform float4 u_par, uniform float4 u_xf, uniform float4 u_skin,\n"
    "          uniform float4 u_env, uniform float4 u_bpal[96], uniform float4 u_clip,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float out v_clip : CLP0) {\n"
    "  float3 q = float3(a_pos.x * u_skin.x, a_pos.y, a_pos.z);\n"
    "  float3 nq = float3(a_nrm.x * u_skin.x, a_nrm.y, a_nrm.z) * (1.0 / 32768.0);\n"
    "  int b0 = (int)a_bi.x * 4;\n"
    "  int b1 = (int)a_bi.y * 4;\n"
    "  int b2 = (int)a_bi.z * 4;\n"
    "  int b3 = (int)a_bi.w * 4;\n"
    "  float3 w = u_skin.y < 1.5 ? float3(1.0, 0.0, 0.0) : (u_skin.y < 2.5 ? float3(a_w.x, a_w.y, 0.0) : a_w);\n"
    "  float w3 = u_skin.y > 3.5 ? 1.0 - w.x - w.y - w.z : 0.0;\n"
    "  float3 sp = (u_bpal[b0].xyz * q.x + u_bpal[b0 + 1].xyz * q.y + u_bpal[b0 + 2].xyz * q.z + u_bpal[b0 + 3].xyz) * w.x\n"
    "            + (u_bpal[b1].xyz * q.x + u_bpal[b1 + 1].xyz * q.y + u_bpal[b1 + 2].xyz * q.z + u_bpal[b1 + 3].xyz) * w.y\n"
    "            + (u_bpal[b2].xyz * q.x + u_bpal[b2 + 1].xyz * q.y + u_bpal[b2 + 2].xyz * q.z + u_bpal[b2 + 3].xyz) * w.z\n"
    "            + (u_bpal[b3].xyz * q.x + u_bpal[b3 + 1].xyz * q.y + u_bpal[b3 + 2].xyz * q.z + u_bpal[b3 + 3].xyz) * w3;\n"
    "  float3 sn = (u_bpal[b0].xyz * nq.x + u_bpal[b0 + 1].xyz * nq.y + u_bpal[b0 + 2].xyz * nq.z) * w.x\n"
    "            + (u_bpal[b1].xyz * nq.x + u_bpal[b1 + 1].xyz * nq.y + u_bpal[b1 + 2].xyz * nq.z) * w.y\n"
    "            + (u_bpal[b2].xyz * nq.x + u_bpal[b2 + 1].xyz * nq.y + u_bpal[b2 + 2].xyz * nq.z) * w.z\n"
    "            + (u_bpal[b3].xyz * nq.x + u_bpal[b3 + 1].xyz * nq.y + u_bpal[b3 + 2].xyz * nq.z) * w3;\n"
    "  float snd = dot(sn, sn);\n"
    "  if (u_par.y > 0.5 && snd > 0.0) sn = sn * rsqrt(snd);\n"
    "  float4 p = u_m0 * sp.x + u_m1 * sp.y + u_m2 * sp.z + u_m3;\n"
    "  p.z += u_skin.z * p.w;\n"
    "  float4 la = max(u_l0 * sn.x + u_l1 * sn.y + u_l2 * sn.z, 0.0);\n"
    "  float4 lb = max(u_l3 * sn.x + u_l4 * sn.y + u_l5 * sn.z, 0.0);\n"
    "  float3 lit = u_k0.xyz * la.x + u_k1.xyz * la.y + u_k2.xyz * la.z + u_k3.xyz * lb.x + u_k4.xyz * lb.y + u_k5.xyz * lb.z + u_k6.xyz;\n"
    "  float4 lw = float4(lit, u_k6.w);\n"
    "  lw = lw + (1.0 - lw) * u_par.w;\n"
    "  float4 c = clamp(a_col * lw, 0.0, 1.0);\n"
    "  if (u_skin.w < 0.5) c.xyz = max(c.xyz, a_col.xyz);\n"
    "  v_col = floor(c * 255.0);\n"
    "  float2 st = a_st;\n"
    "  if (u_par.z > 2.5) {\n"
    "    float2 rn = (u_l0.xy * sn.x + u_l1.xy * sn.y + u_l2.xy * sn.z) * u_env.z;\n"
    "    st = (p.xy * (1.0 / p.w) - u_env.xy) * (1.0 / 512.0) + float2(rn.x, -rn.y);\n"
    "    v_col = float4(128.0, 128.0, 128.0, u_env.w);\n"
    "  } else if (u_par.z > 0.5) {\n"
    "    float3 r = sn * (2.0 * dot(sn, u_env.xyz)) - u_env.xyz;\n"
    "    if (u_par.z < 1.5) { r.y = r.y + 1.0; r = r * (0.5 * rsqrt(dot(r, r))) + 0.5; st = r.xz; }\n"
    "    else { r.z = r.z + 1.0; r = 0.5 - r * (0.5 * rsqrt(dot(r, r))); st = r.xy; }\n"
    "  }\n"
    "  v_stq = float3(st, 1.0);\n"
    "  float3 sv = p.xyz * (1.0 / p.w);\n"
    "  float vin = (p.w > 0.0 && sv.x > 0.0 && sv.x < u_clip.x && sv.y > 0.0 && sv.y < u_clip.y && sv.z > 0.0 && sv.z < u_clip.z) ? 1.0 : 0.0;\n"
    "  v_clip = (u_clip.w > 0.5 && vin < 0.5) ? -1.0e9 : 1.0;\n"
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w;\n"
    "  float yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  v_pix = float3(xh, yh, p.w);\n"
    "  v_position = float4(xh * u_scale.x - p.w, yh * u_scale.y - p.w, p.z * u_xf.w * 2.0 - p.w, p.w);\n"
    "}\n";

/* the Vita: the same shaders in Cg, for the system's shader compiler (vitaGL's GLSL translator is not used) */
static const char *const vs_cg __attribute__((unused)) =
    "void main(float3 a_pos, float4 a_col, float3 a_stq, uniform float2 u_scale,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1) {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
static const char *const fs_cg __attribute__((unused)) =
    "float wrapc(float x, float n) { return x - n * floor(x / n); }\n"
    "float4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1, uniform sampler2D u_tex, uniform float4 u_tsize,\n"
    "            uniform float4 u_toff, uniform float4 u_mode, uniform float4 u_clamp, uniform float4 u_atest, uniform float u_afix,\n"
    "            uniform sampler2D u_pal, uniform float u_palon) : COLOR {\n"
    "  float4 c = floor(v_col);\n"
    "  if (u_toff.w > 0.5) {\n"
    "    float2 uv = v_stq.xy;\n"
    "    if (u_mode.z < 0.5) uv = v_stq.xy / v_stq.z * u_tsize.xy;\n"
    "    uv = floor(uv);\n"
    "    float ms = wrapc(u_mode.w, 4.0), mt = floor(u_mode.w / 4.0);\n"
    "    if (ms < 0.5) uv.x = wrapc(uv.x, u_tsize.x); else if (ms < 1.5) uv.x = clamp(uv.x, 0.0, u_tsize.x - 1.0);\n"
    "    else if (ms < 2.5) uv.x = clamp(uv.x, u_clamp.x, u_clamp.y); else uv.x = wrapc(uv.x, u_clamp.x + 1.0) + u_clamp.y;\n"
    "    if (mt < 0.5) uv.y = wrapc(uv.y, u_tsize.y); else if (mt < 1.5) uv.y = clamp(uv.y, 0.0, u_tsize.y - 1.0);\n"
    "    else if (mt < 2.5) uv.y = clamp(uv.y, u_clamp.z, u_clamp.w); else uv.y = wrapc(uv.y, u_clamp.z + 1.0) + u_clamp.w;\n"
    "    float4 t = tex2D(u_tex, (uv + u_toff.xy + 0.5) / u_tsize.zw);\n"
    "    if (u_palon > 0.5) t = tex2D(u_pal, float2((floor(t.r * 255.0 + 0.5) + 0.5) / 256.0, 0.5));\n"
    "    t = floor(float4(t.rgb * 255.0, u_toff.z < 0.0 ? -u_toff.z - 1.0 : t.a * u_toff.z) + 0.5);\n"
    "    if (u_mode.x < 0.5) { c.rgb = floor(t.rgb * c.rgb / 128.0); if (u_mode.y > 0.5) c.a = floor(t.a * c.a / 128.0); }\n"
    "    else if (u_mode.x < 1.5) { c.rgb = t.rgb; if (u_mode.y > 0.5) c.a = t.a; }\n"
    "    else { c.rgb = floor(t.rgb * c.rgb / 128.0) + c.a; if (u_mode.y > 0.5) { if (u_mode.x < 2.5) c.a = t.a + c.a; else c.a = t.a; } }\n"
    "    c = clamp(c, 0.0, 255.0);\n"
    "  }\n"
    "  if (u_atest.x > 0.5) {\n"
    "    float a = c.a, r = u_atest.z, m = u_atest.y, ok = 0.0;\n"   /* not \"pass\": a Cg keyword */
    "    if (m < 0.5) ok = 0.0; else if (m < 1.5) ok = 1.0; else if (m < 2.5) ok = a < r ? 1.0 : 0.0;\n"
    "    else if (m < 3.5) ok = a <= r ? 1.0 : 0.0; else if (m < 4.5) ok = a == r ? 1.0 : 0.0;\n"
    "    else if (m < 5.5) ok = a >= r ? 1.0 : 0.0; else if (m < 6.5) ok = a > r ? 1.0 : 0.0; else ok = a != r ? 1.0 : 0.0;\n"
    "    float inv = u_atest.w > 0.5 ? 1.0 : 0.0;\n"
    "    if (ok == inv) discard;\n"
    "  }\n"
    "  if (u_afix < -400.0 && u_afix > -600.0) { c.b = c.r; c.a = c.g; }\n"
    "  else if (u_afix < -1.5) { float k = u_afix < -999.0 ? -u_afix - 1000.0 : c.a; c.rgb = float3(min(k * 255.0 / 128.0, 255.0)); }\n"
    "  if (u_afix >= 0.0) c.a = u_afix;\n"
    "  return float4(c.rgb / 255.0, min(c.a / 128.0, 1.0));\n"
    "}\n";

/* sceGxm: the Cg shaders above (keep them in step) plus the scissor, which GXM clips only per tile: v_pix is the pixel
   position (a_pos is in window coordinates already), u_sc the scissor (x0, y0, x1 + 1, y1 + 1; x0 < 0: off) */
static const char *const vs_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float4 a_col, float3 a_stq, float a_w, uniform float2 u_scale,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2) {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  v_pix = float3(a_pos.xy, a_w);\n"             /* x / w, y / w per pixel: the window position */
    "  v_position = float4(a_pos.x * u_scale.x - a_w, a_pos.y * u_scale.y - a_w, a_pos.z * 2.0 - a_w, a_w);\n"
    "}\n";
/* --fog 3 (BeDraw.fog): the GS vertex shader for an FGE batch of GS vertices - W 1 (window coordinates), Vtx.w (a_w)
   the vertex's F, out as v_fog over v_pix.z = 1 (the native shader's form: V_FOGV's fragment shaders take both) */
static const char *const vs_gfog_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float4 a_col, float3 a_stq, float a_w, uniform float2 u_scale,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float out v_fog : TEXCOORD5) {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  v_pix = float3(a_pos.xy, 1.0);\n"
    "  v_fog = a_w + 1.0 / 32.0;\n"
    "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
/* --gpureint 1 (u_palon 2): the palette entry from the target texel u_pidx names, else from u_pal (Cg; t holds the
   index in its red channel before, the entry after) */
#define GPAL_CG                                                                                                        \
    "    { float2 pc = float2((floor(t.r * 255.0 + 0.5) + 0.5) / 256.0, 0.5);\n"                                     \
    "      float4 q = tex2D(u_pidx, pc);\n"                                                                          \
    "      if (q.a > 0.5) {\n"                                                                                       \
    "        float g = floor(q.g * 255.0 + 0.5); float gy = floor(g / 16.0);\n"                                       \
    "        float2 xy = float2(floor(q.r * 255.0 + 0.5) + 256.0 * (g - 16.0 * gy), floor(q.b * 255.0 + 0.5) + 256.0 * gy);\n" \
    "        t = tex2D(u_prt, (xy + 0.5) / u_prtsz.xy); t.a = t.a * 128.0 / 255.0;\n"                                \
    "      } else t = tex2D(u_pal, pc); }\n"
/* the GS fragment shader (sceGxm uber shader) in three pieces: fs_gxm as before; fs_gxm_gpal (--gpureint 1, compiled
   only then) the same with the GPU CLUT lookup (u_palon 2) */
#define FS_GXM_HEAD                                                                                                    \
    "float wrapc(float x, float n) { return x - n * floor(x / n); }\n"                                               \
    "float4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1, float3 v_pix : TEXCOORD2,\n"                    \
    "            uniform sampler2D u_tex, uniform float4 u_tsize,\n"                                                  \
    "            uniform float4 u_toff, uniform float4 u_mode, uniform float4 u_clamp, uniform float4 u_atest, uniform float u_afix,\n" \
    "            uniform sampler2D u_pal, uniform float u_palon, uniform float4 u_sc"
#define FS_GXM_PRE                                                                                                     \
    "  if (u_sc.x >= 0.0) {\n"                                                                                       \
    "    float2 p = floor(v_pix.xy / v_pix.z);\n"                                                                    \
    "    if (p.x < u_sc.x || p.y < u_sc.y || p.x >= u_sc.z || p.y >= u_sc.w) discard;\n"                            \
    "  }\n"                                                                                                          \
    "  float4 c = floor(v_col);\n"                                                                                   \
    "  if (u_toff.w > 0.5) {\n"                                                                                      \
    "    float2 uv = v_stq.xy;\n"                                                                                    \
    "    if (u_mode.z < 0.5) uv = v_stq.xy / v_stq.z * u_tsize.xy;\n"                                                \
    "    uv = floor(uv);\n"                                                                                          \
    "    float ms = wrapc(u_mode.w, 4.0), mt = floor(u_mode.w / 4.0);\n"                                             \
    "    if (ms < 0.5) uv.x = wrapc(uv.x, u_tsize.x); else if (ms < 1.5) uv.x = clamp(uv.x, 0.0, u_tsize.x - 1.0);\n" \
    "    else if (ms < 2.5) uv.x = clamp(uv.x, u_clamp.x, u_clamp.y); else uv.x = wrapc(uv.x, u_clamp.x + 1.0) + u_clamp.y;\n" \
    "    if (mt < 0.5) uv.y = wrapc(uv.y, u_tsize.y); else if (mt < 1.5) uv.y = clamp(uv.y, 0.0, u_tsize.y - 1.0);\n" \
    "    else if (mt < 2.5) uv.y = clamp(uv.y, u_clamp.z, u_clamp.w); else uv.y = wrapc(uv.y, u_clamp.z + 1.0) + u_clamp.w;\n" \
    "    float4 t = tex2D(u_tex, (uv + u_toff.xy + 0.5) / u_tsize.zw);\n"
#define FS_GXM_PAL "    if (u_palon > 0.5) t = tex2D(u_pal, float2((floor(t.r * 255.0 + 0.5) + 0.5) / 256.0, 0.5));\n"
#define FS_GXM_POST                                                                                                    \
    "    t = floor(float4(t.rgb * 255.0, u_toff.z < 0.0 ? -u_toff.z - 1.0 : t.a * u_toff.z) + 0.5);\n"               \
    "    if (u_mode.x < 0.5) { c.rgb = floor(t.rgb * c.rgb / 128.0); if (u_mode.y > 0.5) c.a = floor(t.a * c.a / 128.0); }\n" \
    "    else if (u_mode.x < 1.5) { c.rgb = t.rgb; if (u_mode.y > 0.5) c.a = t.a; }\n"                               \
    "    else { c.rgb = floor(t.rgb * c.rgb / 128.0) + c.a; if (u_mode.y > 0.5) { if (u_mode.x < 2.5) c.a = t.a + c.a; else c.a = t.a; } }\n" \
    "    c = clamp(c, 0.0, 255.0);\n"                                                                                \
    "  }\n"                                                                                                          \
    "  if (u_atest.x > 0.5) {\n"                                                                                     \
    "    float a = c.a, r = u_atest.z, m = u_atest.y, ok = 0.0;\n"                                                   \
    "    if (m < 0.5) ok = 0.0; else if (m < 1.5) ok = 1.0; else if (m < 2.5) ok = a < r ? 1.0 : 0.0;\n"            \
    "    else if (m < 3.5) ok = a <= r ? 1.0 : 0.0; else if (m < 4.5) ok = a == r ? 1.0 : 0.0;\n"                    \
    "    else if (m < 5.5) ok = a >= r ? 1.0 : 0.0; else if (m < 6.5) ok = a > r ? 1.0 : 0.0; else ok = a != r ? 1.0 : 0.0;\n" \
    "    float inv = u_atest.w > 0.5 ? 1.0 : 0.0;\n"                                                                 \
    "    if (ok == inv) discard;\n"                                                                                  \
    "  }\n"                                                                                                          \
    "  if (u_afix < -400.0 && u_afix > -600.0) { c.b = c.r; c.a = c.g; }\n"                                         \
    "  else if (u_afix < -1.5) { float k = u_afix < -999.0 ? -u_afix - 1000.0 : c.a; c.rgb = float3(min(k * 255.0 / 128.0, 255.0)); }\n" \
    "  if (u_afix >= 0.0) c.a = u_afix;\n"                                                                           \
    "  return float4(c.rgb / 255.0, min(c.a / 128.0, 1.0));\n"                                                       \
    "}\n"
static const char *const fs_gxm __attribute__((unused)) = FS_GXM_HEAD ") : COLOR {\n" FS_GXM_PRE FS_GXM_PAL FS_GXM_POST;
static const char *const fs_gxm_gpal __attribute__((unused)) =
    FS_GXM_HEAD ",\n            uniform sampler2D u_pidx, uniform sampler2D u_prt, uniform float4 u_prtsz) : COLOR {\n"
    FS_GXM_PRE "    if (u_palon > 1.5)\n" GPAL_CG "    else\n" FS_GXM_PAL FS_GXM_POST;

/* --glyphbatch (BeDraw.rv): the GS vertex shader with the clamp rectangle per vertex - a_rc: Vtx.q / .w as 4 x uint16
   (MINU MAXU MINV MAXV), Q = W = 1 (texel coordinates) - otherwise the GS vertex shader's maths with w = 1; and the GS
   fragment shaders made over by rv_sub: the rectangle a varying, rounded (interpolating a constant may be off by a
   rounding error), u_clamp a local of it (so the clamp is the uniform's maths) */
static const char *const vs_rv_src __attribute__((unused)) =
    "attribute vec3 a_pos;\n"
    "attribute vec4 a_col;\n"
    "attribute vec2 a_st;\n"
    "attribute vec4 a_rc;\n"
    "uniform vec2 u_scale;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying vec4 v_rc;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  v_fog = vec2(255.0, 1.0);\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = vec3(a_st, 1.0);\n"
    "  v_rc = a_rc;\n"
    "  gl_Position = vec4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
static const char *const vs_rv_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float4 a_col, float2 a_st, float4 a_rc, uniform float2 u_scale,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float4 out v_rc : TEXCOORD3) {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = float3(a_st, 1.0);\n"
    "  v_pix = float3(a_pos.xy, 1.0);\n"
    "  v_rc = a_rc;\n"
    "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
#define RV_LOCAL_GL "  vec4 u_clamp = floor(v_rc + 0.5);\n  float rvf = u_clamp.z > 32767.5 ? 1.0 : 0.0;\n  u_clamp.z -= rvf * 32768.0;\n" \
                    "#define TFL (u_filt > 1.5 ? rvf : u_filt)\n"   /* (--texfilt 2 on a glyph batch: MINV's bit 15 = bilinear) */
#define RV_LOCAL_FLV_CG "  float4 u_clamp = floor(v_rc + 0.5);\n  float rvf = u_clamp.z > 32767.5 ? 1.0 : 0.0;\n  u_clamp.z -= rvf * 32768.0;\n"
#define RV_LOCAL_CG "  float4 u_clamp = floor(v_rc + 0.5);\n"
/* --clutatlas (BeDraw.atl): the GS vertex shader with W = 1 and Vtx.w as the palette atlas row, a varying (v_pr; in the
   Cg one a float4 like --glyphbatch's v_rc, its x); the GS fragment shaders made over by rv_sub: v_pr declared and the
   palette lookup's 0.5 (the one row of the 256 x 1 palette) its row of the atlas (rounded: interpolating a constant may
   be off by a rounding error) */
static const char *const vs_atl_src __attribute__((unused)) =
    "attribute vec3 a_pos;\n"
    "attribute vec4 a_col;\n"
    "attribute vec3 a_stq;\n"
    "attribute float a_w;\n"
    "uniform vec2 u_scale;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying float v_pr;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  v_fog = vec2(255.0, 1.0);\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  v_pr = a_w;\n"
    "  gl_Position = vec4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
static const char *const vs_atl_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float4 a_col, float3 a_stq, float a_w, uniform float2 u_scale,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float4 out v_pr : TEXCOORD3) {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = a_stq;\n"
    "  v_pix = float3(a_pos.xy, 1.0);\n"
    "  v_pr = float4(a_w, 0.0, 0.0, 0.0);\n"
    "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
#define CA_PAL_FROM "/ 256.0, 0.5)"                /* (once in fs_src and in fs_gxm: the palette's row) */
#define CA_PAL_GL "/ 256.0, (floor(v_pr + 0.5) + 0.5) / " CA_ROWS_S ")"
#define CA_PAL_CG "/ 256.0, (floor(v_pr.x + 0.5) + 0.5) / " CA_ROWS_S ")"
#define CA_VAR_GL_FROM "uniform float u_palon;\n"
#define CA_VAR_GL "uniform float u_palon;\nvarying float v_pr;\n"
#define CA_VAR_CG_FROM "float3 v_pix : TEXCOORD2,"
#define CA_VAR_CG "float3 v_pix : TEXCOORD2, float4 v_pr : TEXCOORD3,"
/* --glyphbatch 2 (BeDraw.rv and BeDraw.atl together): the per-vertex clamp vertex shader whose a_rc also carries the
   palette atlas row - MINU's bits 10..15 the row's low 6 bits, MAXU's bits 10..12 its high 3 (the rectangle's values
   are 10-bit: MINU MAXU MINV MAXV <= 1023) - split here into v_rc (the rectangle, as --glyphbatch's) and v_pr (the row,
   as --clutatlas's); the GS fragment shaders made over by both rv_sub sets (in the Cg ones v_pr is TEXCOORD4) */
static const char *const vs_rvatl_src __attribute__((unused)) =
    "attribute vec3 a_pos;\n"
    "attribute vec4 a_col;\n"
    "attribute vec2 a_st;\n"
    "attribute vec4 a_rc;\n"
    "uniform vec2 u_scale;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "varying vec4 v_rc;\n"
    "varying float v_pr;\n"
    "varying vec2 v_fog;\n"
    "void main() {\n"
    "  v_fog = vec2(255.0, 1.0);\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = vec3(a_st, 1.0);\n"
    "  vec2 hi = floor(a_rc.xy / 1024.0);\n"
    "  v_rc = vec4(a_rc.xy - hi * 1024.0, a_rc.zw);\n"
    "  v_pr = hi.x + 64.0 * hi.y;\n"
    "  gl_Position = vec4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
static const char *const vs_rvatl_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float4 a_col, float2 a_st, float4 a_rc, uniform float2 u_scale,\n"
    "          float4 out v_position : POSITION, float4 out v_col : TEXCOORD0, float3 out v_stq : TEXCOORD1,\n"
    "          float3 out v_pix : TEXCOORD2, float4 out v_rc : TEXCOORD3, float4 out v_pr : TEXCOORD4) {\n"
    "  v_col = a_col * 255.0;\n"
    "  v_stq = float3(a_st, 1.0);\n"
    "  v_pix = float3(a_pos.xy, 1.0);\n"
    "  float2 hi = floor(a_rc.xy / 1024.0);\n"
    "  v_rc = float4(a_rc.xy - hi * 1024.0, a_rc.zw);\n"
    "  v_pr = float4(hi.x + 64.0 * hi.y, 0.0, 0.0, 0.0);\n"
    "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0);\n"
    "}\n";
#define RVATL_VAR_CG "float3 v_pix : TEXCOORD2, float4 v_rc : TEXCOORD3, float4 v_pr : TEXCOORD4,"
/* o = s with its first `from` replaced by `to` (0: not there, or no room) */
static int __attribute__((unused)) rv_sub(char *o, size_t cap, const char *s, const char *from, const char *to)
{
    const char *p = strstr(s, from);
    if (!p) return 0;
    size_t a = (size_t)(p - s), b = strlen(to), nf = strlen(from), c = strlen(p + nf);
    if (a + b + c + 1 > cap) return 0;
    memmove(o, s, a);
    memcpy(o + a + b, p + nf, c + 1);              /* (o != s) */
    memcpy(o + a, to, b);
    return 1;
}

/* --dofrt 2 (BeDraw.dof): the depth of field's own shaders; the texture is bound with a BILINEAR sampler (the GS's
   TEX1 61 on its downsample and composite). dof 1, the downsample: the GS's S / Q, T / Q mapping clamped to u_dof[0]
   (texel units), the texel as it is (a render target's alpha stays in its / 128 domain). dof 2, the composite: v_stq.xy
   is the GS pixel; per tap k the texel (p - u_dof[k].xy) * u_dof[8].xy where p is inside u_dof[4 + k] (x0 y0 x1 y1),
   lerped in by its alpha (/ 128 domain: As / 128); out: the sum S, alpha the product P of the (1 - a)s, for the blend
   ONE, SRC_ALPHA: Cd * P + S = the 4 GS steps (Cs - Cd) * As + Cd in order (no per-step rounding) */
static const char *const fs_dof_src __attribute__((unused)) =
    "#ifdef GL_ES\nprecision highp float;\n#endif\n"
    "uniform sampler2D u_tex;\n"
    "uniform vec4 u_tsize;\n"
    "uniform vec4 u_toff;\n"
    "uniform vec4 u_mode;\n"
    "uniform vec4 u_dof[9];\n"
    "uniform float u_dmode;\n"
    "varying vec4 v_col;\n"
    "varying vec3 v_stq;\n"
    "void main() {\n"
    "  if (u_dmode < 1.5) {\n"
    "    vec2 uv = u_mode.z > 0.5 ? v_stq.xy : v_stq.xy / v_stq.z * u_tsize.xy;\n"
    "    uv = clamp(uv, u_dof[0].xy, u_dof[0].zw);\n"
    "    gl_FragColor = texture2D(u_tex, (uv + u_toff.xy) / u_tsize.zw);\n"
    "  } else {\n"
    "    vec2 p = v_stq.xy;\n"
    "    vec3 s = vec3(0.0);\n"
    "    float pr = 1.0;\n"
    "    for (int k = 0; k < 4; k++) {\n"
    "      vec4 o = u_dof[k], r = u_dof[4 + k];\n"
    "      vec4 t = texture2D(u_tex, (p - o.xy) * u_dof[8].xy * u_dof[8].zw);\n"
    "      float a = (p.x >= r.x && p.y >= r.y && p.x < r.z && p.y < r.w) ? t.a : 0.0;\n"
    "      s = mix(s, t.rgb, a);\n"
    "      pr *= 1.0 - a;\n"
    "    }\n"
    "    gl_FragColor = vec4(s, pr);\n"
    "  }\n"
    "}\n";
/* the same for sceGxm (Cg; the GS vertex shader's outputs; compiled as shader variants V_DOF 1 / 2) */
static const char *const fs_dof1_gxm __attribute__((unused)) =
    "float4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1, float3 v_pix : TEXCOORD2,\n"
    "            uniform sampler2D u_tex, uniform float4 u_tsize, uniform float4 u_toff, uniform float4 u_mode,\n"
    "            uniform float4 u_dof[9]) : COLOR {\n"
    "  float2 uv = v_stq.xy;\n"
    "  if (u_mode.z < 0.5) uv = v_stq.xy / v_stq.z * u_tsize.xy;\n"
    "  uv = clamp(uv, u_dof[0].xy, u_dof[0].zw);\n"
    "  return tex2D(u_tex, (uv + u_toff.xy) / u_tsize.zw);\n"
    "}\n";
static const char *const fs_dof2_gxm __attribute__((unused)) =
    "float4 main(float4 v_col : TEXCOORD0, float3 v_stq : TEXCOORD1, float3 v_pix : TEXCOORD2,\n"
    "            uniform sampler2D u_tex, uniform float4 u_dof[9]) : COLOR {\n"
    "  float2 p = v_stq.xy;\n"
    "  float3 s = float3(0.0, 0.0, 0.0);\n"
    "  float pr = 1.0;\n"
    "  for (int k = 0; k < 4; k++) {\n"
    "    float4 o = u_dof[k];\n"
    "    float4 r = u_dof[4 + k];\n"
    "    float4 t = tex2D(u_tex, (p - o.xy) * u_dof[8].xy * u_dof[8].zw);\n"
    "    float a = (p.x >= r.x && p.y >= r.y && p.x < r.z && p.y < r.w) ? t.a : 0.0;\n"
    "    s = lerp(s, t.rgb, a);\n"
    "    pr = pr * (1.0 - a);\n"
    "  }\n"
    "  return float4(s, pr);\n"
    "}\n";

/* batch 8 FX3 --ptlayer 1 (sceGxm; NOT exact, effects only): the particle class's lean shaders (vita/ff12_gpu_gxm.c
   pt_*). The vertex shader does the texture mapping per vertex - (S / Q, T / Q) or the FST texel position scaled and
   offset to the texture's normalised coordinates (u_tc) - so the fragment shader's one texture read takes a varying
   as it is (no dependent read) and the GS's modulate is one multiply (the colour pre-scaled: RGB x 255 / 128, alpha by
   u_ka). The GS divides S T by Q per pixel: the clip w is 1 / Q (the position scaled by it: the same pixel, the same
   depth), so the GPU's perspective-correct interpolation of S / Q weighted by Q gives (sum S) / (sum Q) - the GS's own
   mapping. The colour is interpolated that way too: it differs from the GS's screen-linear colour only inside triangles
   whose Q and colour both vary. The palette atlas vertex layout (W = 1, Vtx.w the row: unused here). The fragment
   shader's - 0.5 level: the GS truncates its products (floor), the output register rounds - without it the lean
   picture was 2.1 levels brighter on average (device g9 f12700, up to 20 where many additive layers overlap) */
static const char *const vs_pt_gxm __attribute__((unused)) =
    "void main(float3 a_pos, float4 a_col, float3 a_stq, float a_w, uniform float2 u_scale, uniform float4 u_tc,\n"
    "          uniform float2 u_ka, float4 out v_position : POSITION, float4 out v_col : TEXCOORD0,\n"
    "          float2 out v_tc : TEXCOORD1) {\n"
    "  float q = u_ka.y > 0.5 ? 1.0 : a_stq.z;\n"   /* (u_ka.y 1: FST, texel coordinates) */
    "  float w = q > 0.0 ? 1.0 / q : 1.0;\n"
    "  if (!(q > 0.0)) q = 1.0;\n"
    "  v_col = a_col * float4(255.0 / 128.0, 255.0 / 128.0, 255.0 / 128.0, u_ka.x);\n"
    "  v_tc = a_stq.xy / q * u_tc.xy + u_tc.zw;\n"
    "  v_position = float4(a_pos.x * u_scale.x - 1.0, a_pos.y * u_scale.y - 1.0, a_pos.z * 2.0 - 1.0, 1.0) * w;\n"
    "}\n";
static const char *const fs_pt_gxm[2] __attribute__((unused)) = {   /* [tcc]: the texture's alpha used */
    "half4 main(half4 v_col : TEXCOORD0, float2 v_tc : TEXCOORD1, uniform sampler2D u_tex) : COLOR {\n"
    "  half4 t = tex2D(u_tex, v_tc);\n"
    "  return half4(t.rgb * v_col.rgb - 0.5 / 255.0, v_col.a);\n"
    "}\n",
    "half4 main(half4 v_col : TEXCOORD0, float2 v_tc : TEXCOORD1, uniform sampler2D u_tex) : COLOR {\n"
    "  return tex2D(u_tex, v_tc) * v_col - half4(0.5 / 255.0, 0.5 / 255.0, 0.5 / 255.0, 0.5 / 128.0);\n"
    "}\n"};

/* lane FXP2 (batch 20) --fxp 512 / 1024 (NOT exact, effects only): the lean particle shaders for NATIVE render mode 1
   draws (BeNative / VtxN vertices: the VU program's inputs, transformed in the vertex shader) of the fan class - the
   STQ, depth-tested, alpha-tested (GEQUAL) blended fans. The vertex shader is the native one up to the window position
   (xh yh over w, z), then as vs_pt_gxm: the texture mapping per vertex (S / Q, T / Q: the GS's per-pixel division is
   the same where Q is the 1 / clip w of --ptlayer's own trick) and the clip w = 1 / Q (position times it: the same
   pixel and depth). The fragment shader keeps the alpha test as a discard (the depth write, if any, stays right) or
   leaves it out (--fxp 1024 where the draw writes no depth). u_ka.x: alpha scale (TA / 16384 or 1 / 128) */
static const char *const vs_ptn_gxm __attribute__((unused)) =
    "void main(float4 a_pos, float4 a_col, float3 a_st, uniform float2 u_scale, uniform float4 u_m0, uniform float4 u_m1,\n"
    "          uniform float4 u_m2, uniform float4 u_m3, uniform float4 u_cs, uniform float4 u_par, uniform float4 u_xf,\n"
    "          uniform float4 u_tc, uniform float2 u_ka, float4 out v_position : POSITION, float4 out v_col : TEXCOORD0,\n"
    "          float2 out v_tc : TEXCOORD1) {\n"
    "  float4 p = u_m0 * a_pos.x + u_m1 * a_pos.y + u_m2 * a_pos.z + u_m3 * a_pos.w;\n"
    "  float4 cc = floor(clamp(u_cs * a_col, 0.0, u_par.x)) + 1.0 / 32.0;\n"
    "  v_col = cc * float4(1.0 / 128.0, 1.0 / 128.0, 1.0 / 128.0, u_ka.x);\n"
    "  float q = a_st.z;\n"
    "  float w = q > 0.0 ? 1.0 / q : 1.0;\n"
    "  if (!(q > 0.0)) q = 1.0;\n"
    "  v_tc = float2(a_st.x + u_par.y, a_st.y + u_par.z) / q * u_tc.xy + u_tc.zw;\n"
    "  float xh = p.x + (u_xf.z - u_xf.x) * p.w;\n"
    "  float yh = p.y + (u_xf.z - u_xf.y) * p.w;\n"
    "  float iw = p.w > 0.0 ? 1.0 / p.w : 0.0;\n"
    "  v_position = float4(xh * u_scale.x * iw - 1.0, yh * u_scale.y * iw - 1.0, p.z * u_xf.w * 2.0 * iw - 1.0, 1.0) * w;\n"
    "}\n";
static const char *const fs_ptn_gxm[4] __attribute__((unused)) = {   /* [tcc * 2 + ate]: the texture's alpha used, GEQUAL test */
    "half4 main(half4 v_col : TEXCOORD0, float2 v_tc : TEXCOORD1, uniform sampler2D u_tex) : COLOR {\n"
    "  half4 t = tex2D(u_tex, v_tc);\n"
    "  return half4(t.rgb * v_col.rgb - 0.5 / 255.0, v_col.a);\n"
    "}\n",
    "half4 main(half4 v_col : TEXCOORD0, float2 v_tc : TEXCOORD1, uniform sampler2D u_tex, uniform float4 u_at) : COLOR {\n"
    "  half4 t = tex2D(u_tex, v_tc);\n"
    "  if (v_col.a * 128.0 < u_at.z) discard;\n"
    "  return half4(t.rgb * v_col.rgb - 0.5 / 255.0, v_col.a);\n"
    "}\n",
    "half4 main(half4 v_col : TEXCOORD0, float2 v_tc : TEXCOORD1, uniform sampler2D u_tex) : COLOR {\n"
    "  return tex2D(u_tex, v_tc) * v_col - half4(0.5 / 255.0, 0.5 / 255.0, 0.5 / 255.0, 0.5 / 128.0);\n"
    "}\n",
    "half4 main(half4 v_col : TEXCOORD0, float2 v_tc : TEXCOORD1, uniform sampler2D u_tex, uniform float4 u_at) : COLOR {\n"
    "  half4 c = tex2D(u_tex, v_tc) * v_col;\n"
    "  if (c.a * 128.0 < u_at.z) discard;\n"
    "  return c - half4(0.5 / 255.0, 0.5 / 255.0, 0.5 / 255.0, 0.5 / 128.0);\n"
    "}\n"};

#endif

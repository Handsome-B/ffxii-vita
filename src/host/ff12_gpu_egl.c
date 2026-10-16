/* ff12_gpu_egl.c - host: a headless OpenGL ES 2 context (EGL, Mesa's surfaceless platform) for the GPU back-end, so
 * its frames can be compared with the software rasteriser's on the PC. Everything renders into framebuffer objects. */
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include "hle.h"
#include "ff12_gpu.h"

int ff12_gpu_context(void)
{
    PFNEGLGETPLATFORMDISPLAYEXTPROC get_display =
        (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    EGLDisplay d = get_display ? get_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL)
                               : eglGetDisplay(EGL_DEFAULT_DISPLAY);
    EGLint major, minor;
    if (d == EGL_NO_DISPLAY || !eglInitialize(d, &major, &minor)) {
        LOG("GPU: no EGL display\n");
        return 0;
    }
    static const EGLint cfg_attr[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                                      EGL_NONE};
    EGLConfig cfg;
    EGLint n = 0;
    if (!eglChooseConfig(d, cfg_attr, &cfg, 1, &n) || n < 1) {
        static const EGLint any[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT, EGL_NONE};
        if (!eglChooseConfig(d, any, &cfg, 1, &n) || n < 1) { LOG("GPU: no EGL config\n"); return 0; }
    }
    eglBindAPI(EGL_OPENGL_ES_API);
    static const EGLint ctx_attr[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    EGLContext c = eglCreateContext(d, cfg, EGL_NO_CONTEXT, ctx_attr);
    if (c == EGL_NO_CONTEXT || !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, c)) {
        LOG("GPU: no EGL context (0x%x)\n", eglGetError());
        return 0;
    }
    LOG("GPU: EGL %d.%d, %s\n", major, minor, eglQueryString(d, EGL_VENDOR));
    return 1;
}

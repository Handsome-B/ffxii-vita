/* ff12_gpu_vita.c - Vita: the GL context of the GPU back-end is vitaGL's, made by the platform layer (hle/vita) before
 * the game starts, on the thread that runs the emulator. */
#include "ff12_gpu.h"

int ff12_gpu_context(void) { return 1; }

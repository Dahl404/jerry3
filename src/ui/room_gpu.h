#ifndef JERRY3_UI_ROOM_GPU_H
#define JERRY3_UI_ROOM_GPU_H
#include <stdint.h>
/* GPU (Adreno Vulkan compute) braille rasterizer for room+hands.
   TTT only runs at sleep, so the GPU is free during the day.
   Async double-buffered: submit frame N, blit the last completed
   frame; never waits on the GPU in the render path. Any failure
   (no Vulkan, no SPIR-V in this build, device error) returns 0
   and the caller uses the CPU rasterizer for the session. */
typedef struct { float a[4], b[4], c[4], d[4]; } room_tri_t; /* d: mat,area,0,0 */
#define ROOM_GPU_MAX_ROOM_TRIS  8192
#define ROOM_GPU_MAX_HAND_TRIS  4096
#define ROOM_GPU_MAX_CELLS      (512 * 256) /* sanity cap, matches room3d.c */
/* Queue a frame. room soup is re-uploaded only when room_dirty.
   Returns 1 if a frame was queued / is in flight, 2 while the
   GPU is still initialising on its worker thread (caller draws
   CPU this frame and retries next frame -- init NEVER blocks the
   render thread), 0 when the GPU path is dead for the session
   (init failure, init/fence timeout) and CPU takes over for good.
   No env var needed for any of this. */
int room_gpu_submit(const room_tri_t *room, int nroom, int room_dirty,
                    const room_tri_t *hands, int nhand,
                    int rw, int rh, float ocx, float ocy, float orx, float ory);
/* Poll for a completed frame matching rw x rh; NULL if none yet. */
const uint32_t *room_gpu_completed(int rw, int rh);
#endif

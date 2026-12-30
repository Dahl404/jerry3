// Host-side declarations for the FastRPC IDL in htp/htp_iface.idl.
// Forwarded by idl_shim.c to the prebuilt b12952 HTP runtime (libggml-htp-rt.so).
#pragma once

#include <stdint.h>
#include <remote.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t events[8];
} htp_iface_pmu_conf;

int htp_iface_open(const char * uri, remote_handle64 * handle);
int htp_iface_close(remote_handle64 handle);
int htp_iface_start(remote_handle64 handle, uint32_t sess_id, uint64_t dsp_queue_id,
                    uint32_t n_hvx, uint32_t n_hmx, unsigned long long vtcm_size,
                    uint64_t max_vmem, uint32_t power_mode);
int htp_iface_stop(remote_handle64 handle);
int htp_iface_mmap(remote_handle64 handle, uint32_t fd, uint64_t size);
int htp_iface_munmap(remote_handle64 handle, uint32_t fd);
int htp_iface_profiler(remote_handle64 handle, uint32_t mode, htp_iface_pmu_conf * pmu);
int htp_iface_etm(remote_handle64 handle, uint32_t enable);
int htp_iface_hwinfo(remote_handle64 handle, uint32_t * n_threads, uint32_t * n_hvx,
                     uint32_t * n_hmx, unsigned long long * vtcm_size);

#ifdef __cplusplus
}
#endif

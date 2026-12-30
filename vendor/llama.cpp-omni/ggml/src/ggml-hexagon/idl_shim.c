// Pure native FastRPC client stubs for htp/htp_iface.idl (matching llama.cpp b12952 libggml-htp-v79.so).
// Calls the FastRPC function pointers resolved by htp-drv.cpp directly — no external runtime library needed.
#include "htp_iface.h"

#include <string.h>

extern int remote_handle64_open(const char * name, remote_handle64 * ph);
extern int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg * pra);
extern int remote_handle64_close(remote_handle64 h);

int htp_iface_open(const char * uri, remote_handle64 * handle) {
    return remote_handle64_open(uri, handle);
}

int htp_iface_close(remote_handle64 handle) {
    return remote_handle64_close(handle);
}

int htp_iface_start(remote_handle64 handle, uint32_t sess_id, uint64_t dsp_queue_id,
                    uint32_t n_hvx, uint32_t n_hmx, unsigned long long vtcm_size,
                    uint64_t max_vmem, uint32_t power_mode) {
    uint64_t buf[6];
    memset(buf, 0, sizeof(buf));
    uint8_t * p = (uint8_t *) buf;
    memcpy(p + 0x00, &sess_id,      sizeof(uint32_t));
    memcpy(p + 0x08, &dsp_queue_id, sizeof(uint64_t));
    memcpy(p + 0x10, &n_hvx,        sizeof(uint32_t));
    memcpy(p + 0x14, &n_hmx,        sizeof(uint32_t));
    uint64_t vtcm64 = (uint64_t) vtcm_size;
    memcpy(p + 0x18, &vtcm64,       sizeof(uint64_t));
    memcpy(p + 0x20, &max_vmem,     sizeof(uint64_t));
    memcpy(p + 0x28, &power_mode,   sizeof(uint32_t));

    remote_arg pra[1];
    pra[0].buf.pv   = buf;
    pra[0].buf.nLen = 48;
    return remote_handle64_invoke(handle, 0x02010000u, pra);
}

int htp_iface_stop(remote_handle64 handle) {
    return remote_handle64_invoke(handle, 0x03000000u, NULL);
}

int htp_iface_mmap(remote_handle64 handle, uint32_t fd, uint64_t size) {
    uint64_t buf[2];
    memset(buf, 0, sizeof(buf));
    uint8_t * p = (uint8_t *) buf;
    memcpy(p + 0x00, &fd,   sizeof(uint32_t));
    memcpy(p + 0x08, &size, sizeof(uint64_t));

    remote_arg pra[1];
    pra[0].buf.pv   = buf;
    pra[0].buf.nLen = 16;
    return remote_handle64_invoke(handle, 0x04010000u, pra);
}

int htp_iface_munmap(remote_handle64 handle, uint32_t fd) {
    remote_arg pra[1];
    pra[0].buf.pv   = &fd;
    pra[0].buf.nLen = 4;
    return remote_handle64_invoke(handle, 0x05010000u, pra);
}

int htp_iface_profiler(remote_handle64 handle, uint32_t mode, htp_iface_pmu_conf * pmu) {
    uint32_t buf[9];
    buf[0] = mode;
    if (pmu) {
        memcpy(&buf[1], pmu->events, sizeof(pmu->events));
    } else {
        memset(&buf[1], 0, 8 * sizeof(uint32_t));
    }

    remote_arg pra[1];
    pra[0].buf.pv   = buf;
    pra[0].buf.nLen = 36;
    return remote_handle64_invoke(handle, 0x06010000u, pra);
}

int htp_iface_etm(remote_handle64 handle, uint32_t enable) {
    remote_arg pra[1];
    pra[0].buf.pv   = &enable;
    pra[0].buf.nLen = 4;
    return remote_handle64_invoke(handle, 0x07010000u, pra);
}

int htp_iface_hwinfo(remote_handle64 handle, uint32_t * n_threads, uint32_t * n_hvx,
                     uint32_t * n_hmx, unsigned long long * vtcm_size) {
    uint64_t buf[3];
    memset(buf, 0, sizeof(buf));

    remote_arg pra[1];
    pra[0].buf.pv   = buf;
    pra[0].buf.nLen = 24;
    int err = remote_handle64_invoke(handle, 0x08000100u, pra);
    if (err == 0) {
        uint8_t * p = (uint8_t *) buf;
        uint32_t nt = 0, nhvx = 0, nhmx = 0;
        uint64_t vtcm64 = 0;
        memcpy(&nt,     p + 0x00, sizeof(uint32_t));
        memcpy(&nhvx,   p + 0x04, sizeof(uint32_t));
        memcpy(&nhmx,   p + 0x08, sizeof(uint32_t));
        memcpy(&vtcm64, p + 0x10, sizeof(uint64_t));
        if (n_threads) *n_threads = nt;
        if (n_hvx)     *n_hvx     = nhvx;
        if (n_hmx)     *n_hmx     = nhmx;
        if (vtcm_size) *vtcm_size = (unsigned long long) vtcm64;
    }
    return err;
}

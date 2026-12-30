#pragma once
#include <remote.h>

static domain supported_domains[] = {
    { ADSP_DOMAIN_ID,  ADSP_DOMAIN  },
    { MDSP_DOMAIN_ID,  MDSP_DOMAIN  },
    { SDSP_DOMAIN_ID,  SDSP_DOMAIN  },
    { CDSP_DOMAIN_ID,  CDSP_DOMAIN  },
    { CDSP1_DOMAIN_ID, CDSP1_DOMAIN },
};

#ifndef FASTRPC_MANAGE_DSP_LIBRARY_PATH
#define FASTRPC_MANAGE_DSP_LIBRARY_PATH 19
#define FASTRPC_SET_PATH 0
typedef struct fastrpc_manage_dsp_lib_path {
    int      effec_domain_id;
    int      type;
    char *   path;
    uint32_t pathlen;
} fastrpc_manage_dsp_lib_path;
#endif

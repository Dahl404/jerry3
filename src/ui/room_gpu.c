/* Adreno Vulkan compute rasterizer for the braille room+hands.
   dlopen'ed libvulkan (the same loader ggml-vulkan uses for
   GPU-TTT, ICD via VK_ICD_FILENAMES) so jerry_ui keeps no link
   dependency and the standalone UI build still works. SPIR-V is
   compiled from room_raster.comp by glslc at build time (already
   required by ggml-vulkan); builds without it stub to CPU.
   Every failure path disables the GPU path for the session and
   the CPU rasterizer takes over -- never hang, never crash. */
#define _GNU_SOURCE
#include "room_gpu.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef JERRY3_ROOM_GPU_SPV
int room_gpu_submit(const room_tri_t *r,int nr,int rd,const room_tri_t *h,int nh,
                    int rw,int rh,float a,float b,float c,float d){
    (void)r;(void)nr;(void)rd;(void)h;(void)nh;(void)rw;(void)rh;
    (void)a;(void)b;(void)c;(void)d; return 0;
}
const uint32_t *room_gpu_completed(int rw,int rh){ (void)rw;(void)rh; return NULL; }
#else

typedef void *VkHandle;
typedef uint32_t VkFlags;
typedef int32_t VkResult;
#define VK_SUCCESS 0
#define VK_TIMEOUT 2
#define VK_NOT_READY 1
enum {
    ST_APP_INFO=0, ST_INSTANCE_CI=1, ST_DEVICE_QUEUE_CI=2, ST_DEVICE_CI=3,
    ST_SUBMIT_INFO=4, ST_MEMORY_ALLOC=5, ST_FENCE_CI=8, ST_BUFFER_CI=12,
    ST_PIPELINE_LAYOUT_CI=30, ST_COMPUTE_PIPELINE_CI=29, ST_SHADER_MODULE_CI=16,
    ST_DESCRIPTOR_SET_LAYOUT_CI=32, ST_DESCRIPTOR_POOL_CI=33,
    ST_DESCRIPTOR_SET_ALLOC=34, ST_WRITE_DESCRIPTOR_SET=35,
    ST_COMMAND_POOL_CI=39, ST_COMMAND_BUFFER_ALLOC=40, ST_COMMAND_BUFFER_BEGIN=42,
    ST_MEMORY_BARRIER=46, ST_PUSH_CONSTANT_RANGE=0
};
#define VK_QUEUE_COMPUTE_BIT 0x2
#define VK_BUFFER_USAGE_STORAGE 0x20
#define VK_MEMORY_HOST_VISIBLE 0x2
#define VK_MEMORY_HOST_COHERENT 0x4
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_SHADER_STAGE_COMPUTE 0x20
#define VK_PIPELINE_BIND_COMPUTE 1
#define VK_ACCESS_SHADER_WRITE 0x40
#define VK_ACCESS_HOST_READ 0x2000
#define VK_PIPELINE_STAGE_COMPUTE 0x800
#define VK_PIPELINE_STAGE_HOST 0x4000

typedef struct { uint32_t sType; const void *pNext; const char *pAppName;
    uint32_t appVer; const char *pEngineName; uint32_t engineVer; uint32_t apiVer; } AppInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    const AppInfo *pAppInfo; uint32_t nLayers; const char *const *layers;
    uint32_t nExts; const char *const *exts; } InstanceCI;
typedef struct { uint32_t sType; void *pNext; VkFlags flags; uint32_t family;
    uint32_t count; const float *prios; } QueueCI;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    uint32_t nQueues; const QueueCI *queues; uint32_t nLayers;
    const char *const *layers; uint32_t nExts; const char *const *exts;
    const void *features; } DeviceCI;
typedef struct { VkFlags queueFlags; uint32_t queueCount; uint32_t tsValidBits;
    uint32_t minImageGran[3]; } QueueFamilyProps;
typedef struct { uint64_t size, alignment; uint32_t memoryTypeBits; } MemReq;
typedef struct { uint32_t propertyFlags; uint32_t heapIndex; } MemType;
typedef struct { uint64_t size; VkFlags flags; } MemHeap;
typedef struct { uint32_t typeCount; MemType types[32];
    uint32_t heapCount; MemHeap heaps[16]; } PhysMemProps;
typedef struct { uint32_t sType; const void *pNext; uint64_t size;
    uint32_t typeIndex; } MemAlloc;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint64_t size;
    VkFlags usage; uint32_t sharing; uint32_t nFamilies; const uint32_t *families; } BufferCI;
typedef struct { VkHandle buffer; uint64_t offset, range; } DescBufferInfo;
typedef struct { uint32_t binding, type, count, stage; const void *samplers; } DescLayoutBinding;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    uint32_t nBindings; const DescLayoutBinding *bindings; } DescLayoutCI;
typedef struct { uint32_t type, count; } DescPoolSize;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    uint32_t maxSets, nSizes; const DescPoolSize *sizes; } DescPoolCI;
typedef struct { uint32_t sType; const void *pNext; VkHandle pool;
    uint32_t nSets; const VkHandle *layouts; } DescAlloc;
typedef struct { uint32_t sType; const void *pNext; VkHandle dstSet;
    uint32_t dstBinding, dstElem, count, type; const void *images;
    const DescBufferInfo *buffers; const void *texels; } WriteDesc;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    size_t codeSize; const uint32_t *code; } ShaderCI;
typedef struct { VkFlags stage; uint32_t offset, size; } PushRange;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    uint32_t nSets; const VkHandle *sets; uint32_t nRanges;
    const PushRange *ranges; } PipeLayoutCI;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    VkHandle module; const char *name; const void *spec; } ShaderStageCI;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    ShaderStageCI stage; VkHandle layout; VkHandle base; int32_t baseIdx; } ComputePipeCI;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    uint32_t family; } CmdPoolCI;
typedef struct { uint32_t sType; const void *pNext; VkHandle pool;
    uint32_t level, count; } CmdAlloc;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags;
    const void *inherit; } CmdBegin;
typedef struct { uint32_t sType; const void *pNext; VkFlags srcAccess, dstAccess; } MemBarrier;
typedef struct { uint32_t sType; const void *pNext; uint32_t nWaitSem;
    const VkHandle *waitSems; const VkFlags *waitStages; uint32_t nCmds;
    const VkHandle *cmds; uint32_t nSigSem; const VkHandle *sigSems; } SubmitInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; } FenceCI;

static const uint32_t room_spv[] = {
#include "room_raster_spv.inc"
};

#define VKFN(name) static VkResult (*p_##name)()
VKFN(vkCreateInstance); VKFN(vkEnumeratePhysicalDevices);
VKFN(vkGetPhysicalDeviceQueueFamilyProperties);
VKFN(vkGetPhysicalDeviceMemoryProperties);
VKFN(vkCreateDevice); VKFN(vkGetDeviceQueue);
VKFN(vkCreateBuffer); VKFN(vkGetBufferMemoryRequirements);
VKFN(vkAllocateMemory); VKFN(vkBindBufferMemory); VKFN(vkMapMemory);
VKFN(vkCreateDescriptorSetLayout); VKFN(vkCreateDescriptorPool);
VKFN(vkAllocateDescriptorSets); VKFN(vkUpdateDescriptorSets);
VKFN(vkCreateShaderModule); VKFN(vkCreatePipelineLayout);
VKFN(vkCreateComputePipelines); VKFN(vkCreateCommandPool);
VKFN(vkAllocateCommandBuffers); VKFN(vkCreateFence);
VKFN(vkGetFenceStatus); VKFN(vkResetFences);
VKFN(vkBeginCommandBuffer); VKFN(vkEndCommandBuffer);
VKFN(vkCmdBindPipeline); VKFN(vkCmdBindDescriptorSets);
VKFN(vkCmdPushConstants); VKFN(vkCmdDispatch); VKFN(vkCmdPipelineBarrier);
VKFN(vkQueueSubmit);
#undef VKFN

typedef struct { VkHandle buf, mem; void *mapped; } gbuf_t;
static struct {
    _Atomic int state; /* 0 uninit 2 initialising 1 ok -1 dead */
    double init_start_ms;
    VkHandle inst, phys, dev, queue;
    uint32_t family, mem_type;
    gbuf_t room, hands[2], out[2];
    VkHandle desc_layout, desc_pool, desc[2], pipe_layout, pipe;
    VkHandle cmd_pool, cmd[2], fence[2];
    int pending[2], pend_rw[2], pend_rh[2], slot;
    double pend_since_ms[2];
    uint32_t cells[ROOM_GPU_MAX_CELLS];
    int cells_rw, cells_rh, cells_valid;
} G;

static double gpu_mono_ms(void){
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1000.0+ts.tv_nsec/1e6;
}
static int fail(const char *what, VkResult r){
    fprintf(stderr,"jerry3 room gpu: %s failed (%d), CPU rasterizer\n",what,(int)r);
    atomic_store(&G.state,-1); return 0;
}
static int make_buf(gbuf_t *b, uint64_t size){
    BufferCI ci={ST_BUFFER_CI,NULL,0,size,VK_BUFFER_USAGE_STORAGE,0,0,NULL};
    VkResult r=p_vkCreateBuffer(G.dev,&ci,NULL,&b->buf);
    if(r) return fail("vkCreateBuffer",r);
    MemReq req; p_vkGetBufferMemoryRequirements(G.dev,b->buf,&req);
    if(!(req.memoryTypeBits & (1u<<G.mem_type))) return fail("memory type",-1);
    MemAlloc ma={ST_MEMORY_ALLOC,NULL,req.size,G.mem_type};
    r=p_vkAllocateMemory(G.dev,&ma,NULL,&b->mem);
    if(r) return fail("vkAllocateMemory",r);
    r=p_vkBindBufferMemory(G.dev,b->buf,b->mem,0);
    if(r) return fail("vkBindBufferMemory",r);
    r=p_vkMapMemory(G.dev,b->mem,0,size,0,&b->mapped);
    if(r) return fail("vkMapMemory",r);
    return 1;
}
/* Synchronous Vulkan bring-up. Runs ONLY on the init worker
   thread: dlopen + vkCreateInstance/Device + pipeline compile on
   Adreno can block for seconds (or wedge against ggml-vulkan),
   and doing it on the render thread froze startup on the
   self-reexec line. Nothing here may touch ncurses. */
static int gpu_init_sync(void){
    const char *env=getenv("JERRY3_ROOM_GPU");
    if(env && !strcmp(env,"0")){ atomic_store(&G.state,-1); return 0; }
    void *lib=dlopen("libvulkan.so.1",RTLD_NOW|RTLD_LOCAL);
    if(!lib) lib=dlopen("libvulkan.so",RTLD_NOW|RTLD_LOCAL);
    if(!lib) return fail("dlopen libvulkan",-1);
    void *(*getproc)(VkHandle,const char*)=
        (void*(*)(VkHandle,const char*))dlsym(lib,"vkGetInstanceProcAddr");
    if(!getproc) return fail("vkGetInstanceProcAddr",-1);
    #define LOAD(n) do{ p_##n=(VkResult(*)())getproc(NULL,#n); \
        if(!p_##n) return fail(#n,-1); }while(0)
    LOAD(vkCreateInstance); LOAD(vkEnumeratePhysicalDevices);
    #undef LOAD
    AppInfo app={ST_APP_INFO,NULL,"jerry3-room",1,"jerry3",1,(1u<<22)};
    InstanceCI ici={ST_INSTANCE_CI,NULL,0,&app,0,NULL,0,NULL};
    VkResult r=p_vkCreateInstance(&ici,NULL,&G.inst);
    if(r) return fail("vkCreateInstance",r);
    #define LOAD(n) do{ p_##n=(VkResult(*)())getproc(G.inst,#n); \
        if(!p_##n) return fail(#n,-1); }while(0)
    LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD(vkGetPhysicalDeviceMemoryProperties);
    LOAD(vkCreateDevice); LOAD(vkGetDeviceQueue);
    LOAD(vkCreateBuffer); LOAD(vkGetBufferMemoryRequirements);
    LOAD(vkAllocateMemory); LOAD(vkBindBufferMemory); LOAD(vkMapMemory);
    LOAD(vkCreateDescriptorSetLayout); LOAD(vkCreateDescriptorPool);
    LOAD(vkAllocateDescriptorSets); LOAD(vkUpdateDescriptorSets);
    LOAD(vkCreateShaderModule); LOAD(vkCreatePipelineLayout);
    LOAD(vkCreateComputePipelines); LOAD(vkCreateCommandPool);
    LOAD(vkAllocateCommandBuffers); LOAD(vkCreateFence);
    LOAD(vkGetFenceStatus); LOAD(vkResetFences);
    LOAD(vkBeginCommandBuffer); LOAD(vkEndCommandBuffer);
    LOAD(vkCmdBindPipeline); LOAD(vkCmdBindDescriptorSets);
    LOAD(vkCmdPushConstants); LOAD(vkCmdDispatch); LOAD(vkCmdPipelineBarrier);
    LOAD(vkQueueSubmit);
    #undef LOAD
    uint32_t nphys=0;
    r=p_vkEnumeratePhysicalDevices(G.inst,&nphys,NULL);
    if(r||!nphys) return fail("no Vulkan device",r);
    VkHandle phys[8]; if(nphys>8)nphys=8;
    r=p_vkEnumeratePhysicalDevices(G.inst,&nphys,phys);
    if(r) return fail("vkEnumeratePhysicalDevices",r);
    for(uint32_t i=0;i<nphys && !G.phys;i++){
        uint32_t nfam=0;
        p_vkGetPhysicalDeviceQueueFamilyProperties(phys[i],&nfam,NULL);
        QueueFamilyProps fam[16]; if(nfam>16)nfam=16;
        p_vkGetPhysicalDeviceQueueFamilyProperties(phys[i],&nfam,fam);
        for(uint32_t f=0;f<nfam;f++)
            if(fam[f].queueFlags & VK_QUEUE_COMPUTE_BIT){
                G.phys=phys[i]; G.family=f; break;
            }
    }
    if(!G.phys) return fail("no compute queue",-1);
    PhysMemProps mp; p_vkGetPhysicalDeviceMemoryProperties(G.phys,&mp);
    G.mem_type=32;
    for(uint32_t i=0;i<mp.typeCount;i++)
        if((mp.types[i].propertyFlags & (VK_MEMORY_HOST_VISIBLE|VK_MEMORY_HOST_COHERENT))
           ==(VK_MEMORY_HOST_VISIBLE|VK_MEMORY_HOST_COHERENT)){ G.mem_type=i; break; }
    if(G.mem_type>=32) return fail("no host-visible coherent memory",-1);
    float prio=1.0f;
    QueueCI qci={ST_DEVICE_QUEUE_CI,NULL,0,G.family,1,&prio};
    DeviceCI dci={ST_DEVICE_CI,NULL,0,1,&qci,0,NULL,0,NULL,NULL};
    r=p_vkCreateDevice(G.phys,&dci,NULL,&G.dev);
    if(r) return fail("vkCreateDevice",r);
    p_vkGetDeviceQueue(G.dev,G.family,0,&G.queue);
    if(!make_buf(&G.room,(uint64_t)ROOM_GPU_MAX_ROOM_TRIS*sizeof(room_tri_t))) return 0;
    for(int s=0;s<2;s++){
        if(!make_buf(&G.hands[s],(uint64_t)ROOM_GPU_MAX_HAND_TRIS*sizeof(room_tri_t))) return 0;
        if(!make_buf(&G.out[s],(uint64_t)ROOM_GPU_MAX_CELLS*4)) return 0;
    }
    DescLayoutBinding binds[3];
    for(int i=0;i<3;i++) binds[i]=(DescLayoutBinding){
        (uint32_t)i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE,NULL};
    DescLayoutCI dlci={ST_DESCRIPTOR_SET_LAYOUT_CI,NULL,0,3,binds};
    r=p_vkCreateDescriptorSetLayout(G.dev,&dlci,NULL,&G.desc_layout);
    if(r) return fail("vkCreateDescriptorSetLayout",r);
    DescPoolSize psz={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,6};
    DescPoolCI dpci={ST_DESCRIPTOR_POOL_CI,NULL,0,2,1,&psz};
    r=p_vkCreateDescriptorPool(G.dev,&dpci,NULL,&G.desc_pool);
    if(r) return fail("vkCreateDescriptorPool",r);
    VkHandle layouts[2]={G.desc_layout,G.desc_layout};
    DescAlloc da={ST_DESCRIPTOR_SET_ALLOC,NULL,G.desc_pool,2,layouts};
    r=p_vkAllocateDescriptorSets(G.dev,&da,G.desc);
    if(r) return fail("vkAllocateDescriptorSets",r);
    for(int s=0;s<2;s++){
        DescBufferInfo infos[3]={
            {G.room.buf,0,(uint64_t)ROOM_GPU_MAX_ROOM_TRIS*sizeof(room_tri_t)},
            {G.hands[s].buf,0,(uint64_t)ROOM_GPU_MAX_HAND_TRIS*sizeof(room_tri_t)},
            {G.out[s].buf,0,(uint64_t)ROOM_GPU_MAX_CELLS*4}};
        WriteDesc wd[3];
        for(int i=0;i<3;i++) wd[i]=(WriteDesc){ST_WRITE_DESCRIPTOR_SET,NULL,
            G.desc[s],(uint32_t)i,0,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            NULL,&infos[i],NULL};
        p_vkUpdateDescriptorSets(G.dev,3,wd,0,NULL);
    }
    ShaderCI sci={ST_SHADER_MODULE_CI,NULL,0,sizeof(room_spv),room_spv};
    VkHandle module=NULL;
    r=p_vkCreateShaderModule(G.dev,&sci,NULL,&module);
    if(r) return fail("vkCreateShaderModule",r);
    PushRange pr={VK_SHADER_STAGE_COMPUTE,0,32};
    PipeLayoutCI plci={ST_PIPELINE_LAYOUT_CI,NULL,0,1,&G.desc_layout,1,&pr};
    r=p_vkCreatePipelineLayout(G.dev,&plci,NULL,&G.pipe_layout);
    if(r) return fail("vkCreatePipelineLayout",r);
    ComputePipeCI cpci={ST_COMPUTE_PIPELINE_CI,NULL,0,
        {ST_SHADER_MODULE_CI+1,NULL,0,module,"main",NULL},
        G.pipe_layout,NULL,-1};
    /* stage sType is VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO=18 */
    cpci.stage.sType=18;
    r=p_vkCreateComputePipelines(G.dev,NULL,1,&cpci,NULL,&G.pipe);
    if(r) return fail("vkCreateComputePipelines",r);
    CmdPoolCI cp={ST_COMMAND_POOL_CI,NULL,0x2 /*RESET_COMMAND_BUFFER*/,G.family};
    r=p_vkCreateCommandPool(G.dev,&cp,NULL,&G.cmd_pool);
    if(r) return fail("vkCreateCommandPool",r);
    CmdAlloc ca={ST_COMMAND_BUFFER_ALLOC,NULL,G.cmd_pool,0,2};
    r=p_vkAllocateCommandBuffers(G.dev,&ca,G.cmd);
    if(r) return fail("vkAllocateCommandBuffers",r);
    for(int s=0;s<2;s++){
        FenceCI fci={ST_FENCE_CI,NULL,0};
        r=p_vkCreateFence(G.dev,&fci,NULL,&G.fence[s]);
        if(r) return fail("vkCreateFence",r);
    }
    /* Publish only if the render thread has not already timed us
       out and fallen back to CPU for the session; if it has, the
       handles simply leak (process-lifetime, a few MB) rather
       than racing a teardown that does not exist. */
    int expect=2;
    if(!atomic_compare_exchange_strong(&G.state,&expect,1)){
        fprintf(stderr,"jerry3 room gpu: init finished after timeout, staying on CPU\n");
        return 0;
    }
    fprintf(stderr,"jerry3 room gpu: Vulkan compute rasterizer on\n");
    return 1;
}
static void *gpu_init_thread(void *arg){
    (void)arg;
    gpu_init_sync();
    return NULL;
}
/* Nonblocking: 1 = ready, 2 = initialising (CPU this frame),
   0 = dead for the session (CPU for good). Init gets 3s; a
   wedged driver must never freeze the UI. */
#define ROOM_GPU_INIT_TIMEOUT_MS 3000.0
#define ROOM_GPU_FENCE_TIMEOUT_MS 2000.0
static int gpu_ensure(void){
    int st=atomic_load(&G.state);
    if(st==1) return 1;
    if(st==-1) return 0;
    if(st==2){
        if(gpu_mono_ms()-G.init_start_ms>ROOM_GPU_INIT_TIMEOUT_MS){
            int expect=2;
            if(atomic_compare_exchange_strong(&G.state,&expect,-1))
                fprintf(stderr,"jerry3 room gpu: init timeout %.0fms, CPU rasterizer for session\n",
                        ROOM_GPU_INIT_TIMEOUT_MS);
            return 0;
        }
        return 2;
    }
    int expect=0;
    if(!atomic_compare_exchange_strong(&G.state,&expect,2))
        return gpu_ensure(); /* lost the race; re-read state */
    G.init_start_ms=gpu_mono_ms();
    pthread_t th;
    if(pthread_create(&th,NULL,gpu_init_thread,NULL)!=0){
        atomic_store(&G.state,-1);
        fprintf(stderr,"jerry3 room gpu: cannot spawn init thread, CPU rasterizer\n");
        return 0;
    }
    pthread_detach(th);
    return 2;
}
static void poll(void){
    for(int s=0;s<2;s++){
        if(!G.pending[s]) continue;
        if(p_vkGetFenceStatus(G.dev,G.fence[s])!=VK_SUCCESS){
            if(gpu_mono_ms()-G.pend_since_ms[s]>ROOM_GPU_FENCE_TIMEOUT_MS){
                fprintf(stderr,"jerry3 room gpu: fence timeout %.0fms, CPU rasterizer for session\n",
                        ROOM_GPU_FENCE_TIMEOUT_MS);
                atomic_store(&G.state,-1);
                G.pending[0]=G.pending[1]=0;
            }
            continue;
        }
        G.pending[s]=0;
        memcpy(G.cells,G.out[s].mapped,
               (size_t)G.pend_rw[s]*G.pend_rh[s]*4);
        G.cells_rw=G.pend_rw[s]; G.cells_rh=G.pend_rh[s]; G.cells_valid=1;
    }
}
const uint32_t *room_gpu_completed(int rw,int rh){
    if(atomic_load(&G.state)!=1) return NULL;
    poll();
    if(G.cells_valid && G.cells_rw==rw && G.cells_rh==rh) return G.cells;
    return NULL;
}
int room_gpu_submit(const room_tri_t *room,int nroom,int room_dirty,
                    const room_tri_t *hands,int nhand,
                    int rw,int rh,float ocx,float ocy,float orx,float ory){
    int ready=gpu_ensure();
    if(ready!=1) return ready; /* 2 warming (CPU frame), 0 dead */
    if(nroom>ROOM_GPU_MAX_ROOM_TRIS||nhand>ROOM_GPU_MAX_HAND_TRIS) return fail("soup too big",-1);
    if(rw<1||rh<1||(int64_t)rw*rh>ROOM_GPU_MAX_CELLS) return 0; /* CPU fallback, not a GPU failure */
    poll();
    int s=G.slot;
    if(G.pending[s]) return 1; /* previous frame still in flight; blit last completed */
    if(room_dirty && nroom>0)
        memcpy(G.room.mapped,room,(size_t)nroom*sizeof(room_tri_t));
    if(nhand>0) memcpy(G.hands[s].mapped,hands,(size_t)nhand*sizeof(room_tri_t));
    VkResult r=p_vkResetFences(G.dev,1,&G.fence[s]);
    if(r) return fail("vkResetFences",r);
    CmdBegin begin={ST_COMMAND_BUFFER_BEGIN,NULL,0x1 /*ONE_TIME_SUBMIT*/,NULL};
    r=p_vkBeginCommandBuffer(G.cmd[s],&begin);
    if(r) return fail("vkBeginCommandBuffer",r);
    p_vkCmdBindPipeline(G.cmd[s],VK_PIPELINE_BIND_COMPUTE,G.pipe);
    p_vkCmdBindDescriptorSets(G.cmd[s],VK_PIPELINE_BIND_COMPUTE,G.pipe_layout,
                              0,1,&G.desc[s],0,NULL);
    struct { int rw,rh,nroom,nhand; float ocx,ocy,orx,ory; } push=
        {rw,rh,nroom,nhand,ocx,ocy,orx,ory};
    p_vkCmdPushConstants(G.cmd[s],G.pipe_layout,VK_SHADER_STAGE_COMPUTE,0,32,&push);
    p_vkCmdDispatch(G.cmd[s],(uint32_t)((rw*rh+63)/64),1,1);
    MemBarrier mb={ST_MEMORY_BARRIER,NULL,VK_ACCESS_SHADER_WRITE,VK_ACCESS_HOST_READ};
    p_vkCmdPipelineBarrier(G.cmd[s],VK_PIPELINE_STAGE_COMPUTE,VK_PIPELINE_STAGE_HOST,
                           0,1,&mb,0,NULL,0,NULL);
    r=p_vkEndCommandBuffer(G.cmd[s]);
    if(r) return fail("vkEndCommandBuffer",r);
    SubmitInfo si={ST_SUBMIT_INFO,NULL,0,NULL,NULL,1,&G.cmd[s],0,NULL};
    r=p_vkQueueSubmit(G.queue,1,&si,G.fence[s]);
    if(r) return fail("vkQueueSubmit",r);
    G.pending[s]=1; G.pend_rw[s]=rw; G.pend_rh[s]=rh;
    G.pend_since_ms[s]=gpu_mono_ms();
    G.slot^=1;
    return 1;
}
#endif

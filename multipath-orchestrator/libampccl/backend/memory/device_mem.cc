#include "backend/memory/device_mem.h"
#include "common/log.h"
#ifdef AMPCCL_ENABLE_PCIE
#if defined(AMPCCL_USE_CUDA_TIMER)
#include <cuda_runtime.h>
#endif
#endif

namespace ampccl {

#ifdef AMPCCL_ENABLE_PCIE
#if defined(AMPCCL_USE_CUDA_TIMER)

void* AllocDeviceBuffer(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
        AMPCCL_LOG(ERROR,"cudaMalloc failed");
        return nullptr;
    }
    return ptr;
}

void FreeDeviceBuffer(void* ptr) {
    if (ptr) {
        (void)cudaFree(ptr);
    }
}

void FreeDeviceBufferAsync(void* ptr, void* stream) {
    if (!ptr) return;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (stream && cudaFreeAsync(ptr, static_cast<cudaStream_t>(stream)) == cudaSuccess) {
        return;
    }
#endif
    AMPCCL_LOG(WARN, "cudaFreeAsync unavailable or failed; deferring device buffer free is unsupported");
}

void DeviceMemcpyH2D(void* dev_dst, const void* host_src, size_t bytes) {
    if (bytes == 0 || !dev_dst || !host_src) return;
    (void)cudaMemcpy(dev_dst, host_src, bytes, cudaMemcpyHostToDevice);
}

void DeviceMemcpyD2D(void* dst, const void* src, size_t bytes) {
    if (bytes == 0 || !dst || !src) return;
    (void)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
}

void DeviceMemcpyD2DAsync(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0 || !dst || !src || !stream) return;
    (void)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                         static_cast<cudaStream_t>(stream));
}

void DeviceMemcpyD2H(void* host_dst, const void* dev_src, size_t bytes) {
    if (bytes == 0 || !host_dst || !dev_src) return;
    (void)cudaMemcpy(host_dst, dev_src, bytes, cudaMemcpyDeviceToHost);
}

#else

void* AllocDeviceBuffer(size_t bytes) {
    (void)bytes;
    return nullptr;
}
void FreeDeviceBuffer(void* ptr) { (void)ptr; }
void FreeDeviceBufferAsync(void* ptr, void* stream) {
    (void)ptr;
    (void)stream;
}
void DeviceMemcpyH2D(void* dev_dst, const void* host_src, size_t bytes) {
    (void)dev_dst;
    (void)host_src;
    (void)bytes;
}
void DeviceMemcpyD2D(void* dst, const void* src, size_t bytes) {
    (void)dst;
    (void)src;
    (void)bytes;
}
void DeviceMemcpyD2DAsync(void* dst, const void* src, size_t bytes, void* stream) {
    (void)dst;
    (void)src;
    (void)bytes;
    (void)stream;
}
void DeviceMemcpyD2H(void* host_dst, const void* dev_src, size_t bytes) {
    (void)host_dst;
    (void)dev_src;
    (void)bytes;
}

#endif  // AMPCCL_USE_CUDA_TIMER
#else

void* AllocDeviceBuffer(size_t bytes) {
    (void)bytes;
    return nullptr;
}
void FreeDeviceBuffer(void* ptr) { (void)ptr; }
void FreeDeviceBufferAsync(void* ptr, void* stream) {
    (void)ptr;
    (void)stream;
}
void DeviceMemcpyH2D(void* dev_dst, const void* host_src, size_t bytes) {
    (void)dev_dst;
    (void)host_src;
    (void)bytes;
}
void DeviceMemcpyD2D(void* dst, const void* src, size_t bytes) {
    (void)dst;
    (void)src;
    (void)bytes;
}
void DeviceMemcpyD2DAsync(void* dst, const void* src, size_t bytes, void* stream) {
    (void)dst;
    (void)src;
    (void)bytes;
    (void)stream;
}
void DeviceMemcpyD2H(void* host_dst, const void* dev_src, size_t bytes) {
    (void)host_dst;
    (void)dev_src;
    (void)bytes;
}

#endif  // AMPCCL_ENABLE_PCIE

}  // namespace ampccl

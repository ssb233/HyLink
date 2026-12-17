#include "pcie_backend.h"
#include "backend/dtype/dtype_nccl.h"
#include "backend/dtype/native_dtype.h"
#include "core/domain.h"

#ifdef AMPCCL_ENABLE_PCIE
#include <pccl/pccl.h>
#endif

namespace ampccl {

#ifdef AMPCCL_ENABLE_PCIE

namespace {

constexpr int kNcclReduceSum = 0;

pcclComm_t GetComm(CommDomain* domain) {
    return static_cast<pcclComm_t>(domain->pcie_comm());
}

pcclStream_t GetStream(void* stream) {
    return static_cast<pcclStream_t>(stream);
}

BackendResult ToBackendResult(pcclResult_t r) {
    return (r == pcclSuccess) ? BackendResult(BackendResult::Success, 0)
                              : BackendResult(BackendResult::UnhandledError, static_cast<int>(r));
}

}  // namespace

#endif

// TODO(cuda-debug): pcie-ccl-cuda's public C API currently exposes only untyped
// collectives (defaulting to 4-byte float32 / sum). Expose typed collectives in
// pcie-ccl-cuda and map NCCL dtypes (including bfloat16) and reduce ops here.
bool BackendBase<PCIeBackend>::SupportsAllReduce(int datatype, int op) {
#ifdef AMPCCL_ENABLE_PCIE
    return static_cast<NcclDataTypeAlias>(datatype) == NcclDataTypeAlias::Float32 &&
           op == kNcclReduceSum;
#else
    (void)datatype;
    (void)op;
    return false;
#endif
}

bool BackendBase<PCIeBackend>::SupportsAllGather(int datatype) {
#ifdef AMPCCL_ENABLE_PCIE
    return NativeDataTypeElemSize(datatype) == sizeof(float);
#else
    (void)datatype;
    return false;
#endif
}

bool BackendBase<PCIeBackend>::SupportsReduceScatter(int datatype, int op) {
#ifdef AMPCCL_ENABLE_PCIE
    return static_cast<NcclDataTypeAlias>(datatype) == NcclDataTypeAlias::Float32 &&
           op == kNcclReduceSum;
#else
    (void)datatype;
    (void)op;
    return false;
#endif
}

bool BackendBase<PCIeBackend>::SupportsAllToAll(int datatype) {
#ifdef AMPCCL_ENABLE_PCIE
    return NativeDataTypeElemSize(datatype) == sizeof(float);
#else
    (void)datatype;
    return false;
#endif
}

BackendResult BackendBase<PCIeBackend>::AllReduce(
    CommDomain* domain,
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    int datatype,
    int op,
    void* stream) {
#ifdef AMPCCL_ENABLE_PCIE
    pcclComm_t comm = GetComm(domain);
    if (!comm) {
        return BackendResult::UnhandledError;
    }
    if (!SupportsAllReduce(datatype, op)) {
        return BackendResult::InvalidArgument;
    }
    return ToBackendResult(pcclAllReduce(sendbuff, recvbuff, count, comm, GetStream(stream)));
#else
    (void)domain;
    (void)sendbuff;
    (void)recvbuff;
    (void)count;
    (void)datatype;
    (void)op;
    (void)stream;
    return BackendResult::UnhandledError;
#endif
}

BackendResult BackendBase<PCIeBackend>::AllGather(
    CommDomain* domain,
    const void* sendbuff,
    void* recvbuff,
    size_t sendcount,
    int datatype,
    void* stream) {
#ifdef AMPCCL_ENABLE_PCIE
    pcclComm_t comm = GetComm(domain);
    if (!comm) {
        return BackendResult::UnhandledError;
    }
    if (!SupportsAllGather(datatype)) {
        return BackendResult::InvalidArgument;
    }
    return ToBackendResult(pcclAllGather(sendbuff, recvbuff, sendcount, comm, GetStream(stream)));
#else
    (void)domain;
    (void)sendbuff;
    (void)recvbuff;
    (void)sendcount;
    (void)datatype;
    (void)stream;
    return BackendResult::UnhandledError;
#endif
}

BackendResult BackendBase<PCIeBackend>::AllGatherStrided(
    CommDomain* domain,
    const void* sendbuff,
    void* recvbuff,
    size_t sendcount,
    size_t stride_elems,
    int datatype,
    void* stream) {
#ifdef AMPCCL_ENABLE_PCIE
    pcclComm_t comm = GetComm(domain);
    if (!comm) {
        return BackendResult::UnhandledError;
    }
    if (!SupportsAllGather(datatype)) {
        return BackendResult::InvalidArgument;
    }
    return ToBackendResult(
        pcclAllGatherStrided(sendbuff, recvbuff, sendcount, stride_elems, comm, GetStream(stream)));
#else
    (void)domain;
    (void)sendbuff;
    (void)recvbuff;
    (void)sendcount;
    (void)stride_elems;
    (void)datatype;
    (void)stream;
    return BackendResult::UnhandledError;
#endif
}

BackendResult BackendBase<PCIeBackend>::ReduceScatter(
    CommDomain* domain,
    const void* sendbuff,
    void* recvbuff,
    size_t recvcount,
    int datatype,
    int op,
    void* stream) {
#ifdef AMPCCL_ENABLE_PCIE
    pcclComm_t comm = GetComm(domain);
    if (!comm) {
        return BackendResult::UnhandledError;
    }
    if (!SupportsReduceScatter(datatype, op)) {
        return BackendResult::InvalidArgument;
    }
    return ToBackendResult(
        pcclReduceScatter(sendbuff, recvbuff, recvcount, comm, GetStream(stream)));
#else
    (void)domain;
    (void)sendbuff;
    (void)recvbuff;
    (void)recvcount;
    (void)datatype;
    (void)op;
    (void)stream;
    return BackendResult::UnhandledError;
#endif
}

BackendResult BackendBase<PCIeBackend>::ReduceScatterStrided(
    CommDomain* domain,
    const void* sendbuff,
    void* recvbuff,
    size_t total_elems,
    size_t stride_elems,
    int datatype,
    int op,
    void* stream) {
#ifdef AMPCCL_ENABLE_PCIE
    pcclComm_t comm = GetComm(domain);
    if (!comm) {
        return BackendResult::UnhandledError;
    }
    if (!SupportsReduceScatter(datatype, op)) {
        return BackendResult::InvalidArgument;
    }
    return ToBackendResult(pcclReduceScatterStrided(sendbuff, recvbuff, total_elems, stride_elems,
                                                    comm, GetStream(stream)));
#else
    (void)domain;
    (void)sendbuff;
    (void)recvbuff;
    (void)total_elems;
    (void)stride_elems;
    (void)datatype;
    (void)op;
    (void)stream;
    return BackendResult::UnhandledError;
#endif
}

BackendResult BackendBase<PCIeBackend>::AllToAll(
    CommDomain* domain,
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    int datatype,
    void* stream) {
#ifdef AMPCCL_ENABLE_PCIE
    pcclComm_t comm = GetComm(domain);
    if (!comm) {
        return BackendResult::UnhandledError;
    }
    if (!SupportsAllToAll(datatype)) {
        return BackendResult::InvalidArgument;
    }
    return ToBackendResult(pcclAllToAll(sendbuff, recvbuff, count, comm, GetStream(stream)));
#else
    (void)domain;
    (void)sendbuff;
    (void)recvbuff;
    (void)count;
    (void)datatype;
    (void)stream;
    return BackendResult::UnhandledError;
#endif
}

BackendResult BackendBase<PCIeBackend>::AllToAllStrided(
    CommDomain* domain,
    const void* sendbuff,
    void* recvbuff,
    size_t total_elems,
    size_t stride_elems,
    int datatype,
    void* stream) {
#ifdef AMPCCL_ENABLE_PCIE
    pcclComm_t comm = GetComm(domain);
    if (!comm) {
        return BackendResult::UnhandledError;
    }
    if (!SupportsAllToAll(datatype)) {
        return BackendResult::InvalidArgument;
    }
    return ToBackendResult(
        pcclAllToAllStrided(sendbuff, recvbuff, total_elems, stride_elems, comm, GetStream(stream)));
#else
    (void)domain;
    (void)sendbuff;
    (void)recvbuff;
    (void)total_elems;
    (void)stride_elems;
    (void)datatype;
    (void)stream;
    return BackendResult::UnhandledError;
#endif
}

BackendResult BackendBase<PCIeBackend>::Broadcast(
    CommDomain* domain,
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    int datatype,
    int root,
    void* stream) {
    (void)domain;
    (void)sendbuff;
    (void)recvbuff;
    (void)count;
    (void)datatype;
    (void)root;
    (void)stream;
    return BackendResult::UnhandledError;
}

}  // namespace ampccl

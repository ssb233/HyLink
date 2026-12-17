#include "fast_backend.h"
#include "original_collective_api.h"

namespace ampccl {


BackendResult BackendBase<FastBackend>::AllReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    int datatype,
    int op,
    void* comm,
    void* stream) {
    return OriginalCollectiveAPI::AllReduce(
        sendbuff, recvbuff, count, datatype, op, comm, stream);
}

BackendResult BackendBase<FastBackend>::AllGather(
    const void* sendbuff,
    void* recvbuff,
    size_t sendcount,
    int datatype,
    void* comm,
    void* stream) {
    return OriginalCollectiveAPI::AllGather(
        sendbuff, recvbuff, sendcount, datatype, comm, stream);
}

BackendResult BackendBase<FastBackend>::ReduceScatter(
    const void* sendbuff,
    void* recvbuff,
    size_t recvcount,
    int datatype,
    int op,
    void* comm,
    void* stream) {
    return OriginalCollectiveAPI::ReduceScatter(
        sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
}

BackendResult BackendBase<FastBackend>::AllToAll(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    int datatype,
    void* comm,
    void* stream) {
    return OriginalCollectiveAPI::AllToAll(sendbuff, recvbuff, count, datatype, comm, stream);
}

}  // namespace ampccl

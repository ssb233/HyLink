
#include "original_collective_api.h"
#include "nccl_p2p_v_collectives.h"
#include "common/config.h"
#include "common/log.h"
#include <cstddef>
#include <cstdint>

namespace ampccl {

using NcclAllReduceFn = int (*)(const void*, void*, size_t, int, int, void*, void*);
using NcclAllGatherFn = int (*)(const void*, void*, size_t, int, void*, void*);
using NcclReduceScatterFn = int (*)(const void*, void*, size_t, int, int, void*, void*);
using NcclBroadcastFn = int (*)(const void*, void*, size_t, int, int, void*, void*);
using NcclAllToAllFn = int (*)(const void*, void*, size_t, int, void*, void*);

// Generic stream synchronize function pointer type
using StreamSynchronizeFn = int (*)(void* stream);
using EventSynchronizeFn = int (*)(void* event);

static StreamSynchronizeFn g_stream_synchronize = nullptr;
static EventSynchronizeFn g_event_synchronize = nullptr;

// ncclAllGatherv(sendbuff, sendcount, recvbuff, recvcounts[], displs[], dtype, comm, stream)
typedef int (*NcclAllGatherVFn)(const void*, size_t, void*, const size_t*, const size_t*, int, void*, void*);
static NcclAllGatherVFn g_nccl_allgather_v = nullptr;

static NcclAllReduceFn g_nccl_allreduce = nullptr;
static NcclAllGatherFn g_nccl_allgather = nullptr;
static NcclReduceScatterFn g_nccl_reducescatter = nullptr;
static NcclBroadcastFn g_nccl_broadcast = nullptr;
static NcclAllToAllFn g_nccl_alltoall = nullptr;

void OriginalCollectiveAPI::RegisterSynchronize(void* sync_func) {
    g_stream_synchronize = reinterpret_cast<StreamSynchronizeFn>(sync_func);
}

void OriginalCollectiveAPI::RegisterSynchronizeEvent(void* sync_event_func) {
    g_event_synchronize = reinterpret_cast<EventSynchronizeFn>(sync_event_func);
}

void OriginalCollectiveAPI::RegisterNccl(void* allreduce, void* allgather, void* reducescatter,
                                         void* broadcast, void* alltoall) {
    g_nccl_allreduce = reinterpret_cast<NcclAllReduceFn>(allreduce);
    g_nccl_allgather = reinterpret_cast<NcclAllGatherFn>(allgather);
    g_nccl_reducescatter = reinterpret_cast<NcclReduceScatterFn>(reducescatter);
    g_nccl_broadcast = reinterpret_cast<NcclBroadcastFn>(broadcast);
    g_nccl_alltoall = reinterpret_cast<NcclAllToAllFn>(alltoall);
}

void OriginalCollectiveAPI::RegisterNcclP2P(void* send, void* recv, void* group_start,
                                            void* group_end, void* comm_count,
                                            void* comm_user_rank, void* reduce) {
    NcclP2PVCollectives::Register(
        reinterpret_cast<NcclP2PVCollectives::NcclSendFn>(send),
        reinterpret_cast<NcclP2PVCollectives::NcclRecvFn>(recv),
        reinterpret_cast<NcclP2PVCollectives::NcclGroupStartFn>(group_start),
        reinterpret_cast<NcclP2PVCollectives::NcclGroupEndFn>(group_end),
        reinterpret_cast<NcclP2PVCollectives::NcclCommCountFn>(comm_count),
        reinterpret_cast<NcclP2PVCollectives::NcclCommUserRankFn>(comm_user_rank),
        reinterpret_cast<NcclP2PVCollectives::NcclReduceFn>(reduce));
}

bool OriginalCollectiveAPI::HasNcclP2P() {
    return NcclP2PVCollectives::Available();
}

void OriginalCollectiveAPI::RegisterNcclNativeAllGatherV(void* allgatherv) {
    g_nccl_allgather_v = reinterpret_cast<NcclAllGatherVFn>(allgatherv);
}

bool OriginalCollectiveAPI::HasNcclNativeAllGatherV() {
    return g_nccl_allgather_v != nullptr;
}

bool OriginalCollectiveAPI::HasFastAllGatherV() {
    return Config::IsNcclVEnabled() && (HasNcclNativeAllGatherV() || HasNcclP2P());
}

bool OriginalCollectiveAPI::HasFastReduceScatterV() {
    return Config::IsNcclVEnabled() && NcclP2PVCollectives::ReduceScatterVAvailable();
}

bool OriginalCollectiveAPI::HasFastAllToAllV() {
    return Config::IsNcclVEnabled() && HasNcclP2P();
}

static BackendResult IntResultToBackend(int r) {
    if (r == 0) return BackendResult(BackendResult::Success, 0);
    AMPCCL_LOG(ERROR, "native collective call failed: code=%d", r);
    return BackendResult(BackendResult::UnhandledError, r);
}
BackendResult OriginalCollectiveAPI::Synchronize(void* stream) {
    if (!g_stream_synchronize) {
        return BackendResult::UnhandledError;
    }
    int r = g_stream_synchronize(stream);
    return IntResultToBackend(r);
}

BackendResult OriginalCollectiveAPI::SynchronizeEvent(void* event) {
    if (!g_event_synchronize || !event) {
        return BackendResult::UnhandledError;
    }
    int r = g_event_synchronize(event);
    return IntResultToBackend(r);
}




BackendResult OriginalCollectiveAPI::FastAllGatherV(const void* sendbuff, size_t sendcount,
                                                    void* recvbuff, const size_t* recvcounts,
                                                    const size_t* rdispls, int datatype,
                                                    void* comm, void* stream) {
    if (g_nccl_allgather_v) {
        int r = g_nccl_allgather_v(sendbuff, sendcount, recvbuff, recvcounts, rdispls, datatype,
                                   comm, stream);
        return IntResultToBackend(r);
    }
    return NcclAllGatherV(sendbuff, sendcount, recvbuff, recvcounts, rdispls, datatype, comm,
                          stream);
}

BackendResult OriginalCollectiveAPI::FastReduceScatterV(const void* sendbuff,
                                                        const size_t* sendcounts,
                                                        const size_t* sdispls, void* recvbuff,
                                                        size_t recvcount, int datatype, int op,
                                                        void* comm, void* stream) {
    return NcclReduceScatterV(sendbuff, sendcounts, sdispls, recvbuff, recvcount, datatype, op,
                              comm, stream);
}

BackendResult OriginalCollectiveAPI::FastAllToAllV(const void* sendbuff,
                                                   const size_t* sendcounts,
                                                   const size_t* sdispls, void* recvbuff,
                                                   const size_t* recvcounts,
                                                   const size_t* rdispls, int datatype,
                                                   void* comm, void* stream) {
    return NcclAllToAllV(sendbuff, sendcounts, sdispls, recvbuff, recvcounts, rdispls, datatype,
                         comm, stream);
}

BackendResult OriginalCollectiveAPI::NcclAllGatherV(const void* sendbuff, size_t sendcount,
                                                    void* recvbuff, const size_t* recvcounts,
                                                    const size_t* rdispls, int datatype,
                                                    void* comm, void* stream) {
    return NcclP2PVCollectives::AllGatherV(sendbuff, sendcount, recvbuff, recvcounts, rdispls,
                                          datatype, comm, stream);
}

BackendResult OriginalCollectiveAPI::NcclAllToAllV(const void* sendbuff, const size_t* sendcounts,
                                                   const size_t* sdispls, void* recvbuff,
                                                   const size_t* recvcounts, const size_t* rdispls,
                                                   int datatype, void* comm, void* stream) {
    return NcclP2PVCollectives::AllToAllV(sendbuff, sendcounts, sdispls, recvbuff, recvcounts,
                                         rdispls, datatype, comm, stream);
}

BackendResult OriginalCollectiveAPI::NcclReduceScatterV(const void* sendbuff,
                                                        const size_t* sendcounts,
                                                        const size_t* sdispls, void* recvbuff,
                                                        size_t recvcount, int datatype, int op,
                                                        void* comm, void* stream) {
    return NcclP2PVCollectives::ReduceScatterV(sendbuff, sendcounts, sdispls, recvbuff,
                                              recvcount, datatype, op, comm, stream);
}

BackendResult OriginalCollectiveAPI::AllReduce(
    const void* sendbuff, void* recvbuff, size_t count,
    int datatype, int op, void* comm, void* stream) {
    if (g_nccl_allreduce) {
        int r = g_nccl_allreduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
        return IntResultToBackend(r);
    }
    return BackendResult::UnhandledError;
}

BackendResult OriginalCollectiveAPI::AllGather(
    const void* sendbuff, void* recvbuff, size_t sendcount,
    int datatype, void* comm, void* stream) {
    if (g_nccl_allgather) {
        int r = g_nccl_allgather(sendbuff, recvbuff, sendcount, datatype, comm, stream);
        return IntResultToBackend(r);
    }
    return BackendResult::UnhandledError;
}

BackendResult OriginalCollectiveAPI::ReduceScatter(
    const void* sendbuff, void* recvbuff, size_t recvcount,
    int datatype, int op, void* comm, void* stream) {
    if (g_nccl_reducescatter) {
        int r = g_nccl_reducescatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
        return IntResultToBackend(r);
    }
    return BackendResult::UnhandledError;
}

BackendResult OriginalCollectiveAPI::Broadcast(
    const void* sendbuff, void* recvbuff, size_t count,
    int datatype, int root, void* comm, void* stream) {
    if (g_nccl_broadcast) {
        int r = g_nccl_broadcast(sendbuff, recvbuff, count, datatype, root, comm, stream);
        return IntResultToBackend(r);
    }
    return BackendResult::UnhandledError;
}

BackendResult OriginalCollectiveAPI::AllToAll(
    const void* sendbuff, void* recvbuff, size_t count,
    int datatype, void* comm, void* stream) {
    if (g_nccl_alltoall) {
        int r = g_nccl_alltoall(sendbuff, recvbuff, count, datatype, comm, stream);
        return IntResultToBackend(r);
    }
    return BackendResult::UnhandledError;
}

}  // namespace ampccl

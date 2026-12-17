#ifndef AMPCCL_BACKEND_ORIGINAL_COLLECTIVE_API_H_
#define AMPCCL_BACKEND_ORIGINAL_COLLECTIVE_API_H_

#include "backend_base.h"
#include <cstddef>
#include <cstdint>

namespace ampccl {

class OriginalCollectiveAPI {
public:
    // Register synchronize API (hook intercepts but does not re-export)
    static void RegisterSynchronize(void* sync_func);
    static void RegisterSynchronizeEvent(void* sync_event_func);

    static void RegisterNccl(
        void* allreduce,
        void* allgather,
        void* reducescatter,
        void* broadcast,
        void* alltoall);

    static void RegisterNcclP2P(
        void* send,
        void* recv,
        void* group_start,
        void* group_end,
        void* comm_count,
        void* comm_user_rank,
        void* reduce);

    // Native ncclAllGatherv (NCCL >= 2.28). Preferred over the send/recv
    // emulation when present -- avoids the extra D2D copy in end-to-end runs.
    static void RegisterNcclNativeAllGatherV(void* allgatherv);
    static bool HasNcclNativeAllGatherV();

    static bool HasNcclP2P();
    static bool HasFastAllGatherV();
    static bool HasFastReduceScatterV();
    static bool HasFastAllToAllV();

    static BackendResult Synchronize(void* stream);
    static BackendResult SynchronizeEvent(void* event);

    static BackendResult AllReduce(
        const void* sendbuff, void* recvbuff, size_t count,
        int datatype, int op, void* comm, void* stream);

    static BackendResult AllGather(
        const void* sendbuff, void* recvbuff, size_t sendcount,
        int datatype, void* comm, void* stream);

    static BackendResult ReduceScatter(
        const void* sendbuff, void* recvbuff, size_t recvcount,
        int datatype, int op, void* comm, void* stream);

    static BackendResult Broadcast(
        const void* sendbuff, void* recvbuff, size_t count,
        int datatype, int root, void* comm, void* stream);

    static BackendResult AllToAll(
        const void* sendbuff, void* recvbuff, size_t count,
        int datatype, void* comm, void* stream);

    static BackendResult FastAllGatherV(
        const void* sendbuff,
        size_t sendcount,
        void* recvbuff,
        const size_t* recvcounts,
        const size_t* rdispls,
        int datatype,
        void* comm,
        void* stream);

    static BackendResult FastReduceScatterV(
        const void* sendbuff,
        const size_t* sendcounts,
        const size_t* sdispls,
        void* recvbuff,
        size_t recvcount,
        int datatype,
        int op,
        void* comm,
        void* stream);

    static BackendResult FastAllToAllV(
        const void* sendbuff,
        const size_t* sendcounts,
        const size_t* sdispls,
        void* recvbuff,
        const size_t* recvcounts,
        const size_t* rdispls,
        int datatype,
        void* comm,
        void* stream);

    static BackendResult NcclAllGatherV(
        const void* sendbuff,
        size_t sendcount,
        void* recvbuff,
        const size_t* recvcounts,
        const size_t* rdispls,
        int datatype,
        void* comm,
        void* stream);

    static BackendResult NcclAllToAllV(
        const void* sendbuff,
        const size_t* sendcounts,
        const size_t* sdispls,
        void* recvbuff,
        const size_t* recvcounts,
        const size_t* rdispls,
        int datatype,
        void* comm,
        void* stream);

    static BackendResult NcclReduceScatterV(
        const void* sendbuff,
        const size_t* sendcounts,
        const size_t* sdispls,
        void* recvbuff,
        size_t recvcount,
        int datatype,
        int op,
        void* comm,
        void* stream);
};

}  // namespace ampccl

#endif  // AMPCCL_BACKEND_ORIGINAL_COLLECTIVE_API_H_

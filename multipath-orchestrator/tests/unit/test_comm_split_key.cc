#include "libampccl/core/comm_init.h"

#include <cassert>

int main() {
    auto parent = ampccl::BuildLogicalKeyFromBootstrap(4, "parent", 6, 0);

    uint32_t rank_ids_a[] = {0, 2};
    uint32_t rank_ids_b[] = {1, 3};
    auto hccl_child_a = ampccl::BuildLogicalKeyFromHcclSubComm(parent, 2, rank_ids_a, 1234);
    auto hccl_child_a_again = ampccl::BuildLogicalKeyFromHcclSubComm(parent, 2, rank_ids_a, 1234);
    auto hccl_child_different_ranks = ampccl::BuildLogicalKeyFromHcclSubComm(parent, 2, rank_ids_b, 1234);
    auto hccl_child_different_id = ampccl::BuildLogicalKeyFromHcclSubComm(parent, 2, rank_ids_a, 5678);
    assert(hccl_child_a == hccl_child_a_again);
    assert(!(hccl_child_a == parent));
    assert(!(hccl_child_a == hccl_child_different_ranks));
    assert(!(hccl_child_a == hccl_child_different_id));
    assert(hccl_child_a.world_size == 2);

    auto hccl_local_key = ampccl::BuildKeyFromHcclSubComm(parent, 2, rank_ids_a, 1234, 1);
    assert(hccl_local_key.world_size == 2);
    assert(hccl_local_key.ranks.size() == 1);
    assert(hccl_local_key.ranks[0] == 1);
    assert(hccl_local_key.topology_hash == hccl_child_a.comm_hash);

    return 0;
}

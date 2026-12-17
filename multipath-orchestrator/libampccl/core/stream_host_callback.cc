#include "stream_host_callback.h"
#include "stream_sync.h"
#include "common/log.h"

#if defined(AMPCCL_USE_ACL_TIMER)
#include <acl/acl_rt.h>
#endif

namespace ampccl {

namespace {

// `user_data` is the third argument to aclrtLaunchHostFunc (same as `stream`).
static void HostCompletionFn(void* user_data) {
    // AMPCCL_LOG(DEBUG, "HostCompletionFn begin");
    OnStreamSynchronized(user_data);
    // AMPCCL_LOG(DEBUG, "HostCompletionFn end");
}

}  // namespace

void EnqueueCollectiveCompletionCallback(void* stream) {
    if (!stream) {
        return;
    }
#if defined(AMPCCL_USE_ACL_TIMER)
    aclError st = aclrtLaunchHostFunc(static_cast<aclrtStream>(stream), HostCompletionFn, stream);
    if (st != ACL_SUCCESS) {
        AMPCCL_LOG(ERROR, "aclrtLaunchHostFunc failed: %d", static_cast<int>(st));
    }
#else
    (void)stream;
    AMPCCL_LOG(WARN, "EnqueueCollectiveCompletionCallback: no ACL timer backend; skipping host callback");
#endif
}

}  // namespace ampccl

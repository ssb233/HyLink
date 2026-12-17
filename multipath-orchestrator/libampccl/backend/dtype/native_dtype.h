#ifndef AMPCCL_BACKEND_DTYPE_NATIVE_DTYPE_H_
#define AMPCCL_BACKEND_DTYPE_NATIVE_DTYPE_H_

#include <cstddef>

#include "dtype_nccl.h"

namespace ampccl {

inline size_t NativeDataTypeElemSize(int datatype) {
    return ElemSizeNcclDataType(static_cast<NcclDataTypeAlias>(datatype));
}

}  // namespace ampccl

#endif  // AMPCCL_BACKEND_DTYPE_NATIVE_DTYPE_H_

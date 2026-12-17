#ifndef AMPCCL_BACKEND_DTYPE_NATIVE_DTYPE_H_
#define AMPCCL_BACKEND_DTYPE_NATIVE_DTYPE_H_

#include <cstddef>

#include "dtype_hccl.h"

namespace ampccl {

inline size_t NativeDataTypeElemSize(int datatype) {
    size_t s = ElemSizeHcclDataType(static_cast<HcclDataTypeAlias>(datatype));
    if (s != 0) {
        return s;
    }
    return ElemSizeHcclDataTypeFromInt(datatype);
}

}  // namespace ampccl

#endif  // AMPCCL_BACKEND_DTYPE_NATIVE_DTYPE_H_

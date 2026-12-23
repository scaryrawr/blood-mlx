#include <cstdint>
#include <cstring>
#include <iterator>
#include <type_traits>
#include <Metal/Metal.hpp>

#include "mlx/c/private/array.h"

extern "C" void prepare_mlx();

namespace mx = mlx::core;

static constexpr mx::Dtype types[] = {mx::float32, mx::float16, mx::bfloat16, mx::uint32};

static void* make_matrix(int rows, int cols, mx::Dtype dtype, const void* values) {
    if (rows <= 0 || cols <= 0 || size_t(rows) > PTRDIFF_MAX / dtype.size() / size_t(cols)) {
        return nullptr;
    }
    prepare_mlx();
    try {
        const size_t bytes = size_t(rows) * cols * dtype.size();
        auto data = mx::allocator::malloc(bytes);
        if (values) {
            std::memcpy(data.buffer().raw_ptr(), values, bytes);
        } else {
            std::memset(data.buffer().raw_ptr(), 0, bytes);
        }
        return mlx_array_new_(mx::array(std::move(data), {rows, cols}, dtype)).ctx;
    } catch (const std::exception&) {
        return nullptr;
    }
}

extern "C" void* blood_mlx_allocate_typed(int rows, int cols, uint8_t code) {
    return code < std::size(types) ? make_matrix(rows, cols, types[code], nullptr) : nullptr;
}

extern "C" void* blood_mlx_astype(void* handle, uint8_t code, uint8_t gpu) {
    if (code >= std::size(types)) {
        return nullptr;
    }
    try {
        auto device = mx::Device(gpu ? mx::Device::gpu : mx::Device::cpu);
        return mlx_array_new_(mx::astype(mlx_array_get_({handle}), types[code], device)).ctx;
    } catch (const std::exception&) {
        return nullptr;
    }
}

template <typename T>
static int transfer(void* handle, mx::Dtype dtype, size_t offset, T* slice, size_t count) {
    try {
        auto& a = mlx_array_get_({handle});
        if (a.dtype() != dtype || sizeof(T) != a.itemsize() || offset > a.size() ||
            count > a.size() - offset || (count && !slice)) {
            return 1;
        }
        if (!count) {
            return 0;
        }
        if constexpr (std::is_const_v<T>) {
            if (!a.is_available() || !a.flags().row_contiguous) {
                return 1;
            }
        } else {
            a.eval();
        }
        auto* base = a.data<char>();
        if constexpr (std::is_const_v<T>) {
            std::memcpy(base + offset * sizeof(T), slice, count * sizeof(T));
        } else if (a.flags().row_contiguous) {
            std::memcpy(slice, base + offset * sizeof(T), count * sizeof(T));
        } else {
            const size_t cols = a.shape(1);
            for (size_t i = 0; i < count; ++i) {
                const size_t pos = offset + i;
                const size_t index = pos / cols * a.strides()[0] + pos % cols * a.strides()[1];
                std::memcpy(slice + i, base + index * sizeof(T), sizeof(T));
            }
        }
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}

#define BULK_ACCESS(name, type, dtype)                                                    \
    extern "C" void* blood_mlx_from_##name(const type* p, size_t n, int r, int c) {       \
        if (!p || r <= 0 || c <= 0 || size_t(r) * c != n) return nullptr;                \
        return make_matrix(r, c, mx::dtype, p);                                          \
    }                                                                                    \
    extern "C" int blood_mlx_write_##name(void* h, size_t i, const type* p, size_t n) {   \
        return transfer(h, mx::dtype, i, p, n);                                          \
    }                                                                                    \
    extern "C" int blood_mlx_read_##name(void* h, size_t i, type* p, size_t n) {          \
        return transfer(h, mx::dtype, i, p, n);                                          \
    }

BULK_ACCESS(f32, float, float32)
BULK_ACCESS(f16, _Float16, float16)
BULK_ACCESS(bf16, uint16_t, bfloat16)
BULK_ACCESS(u32, uint32_t, uint32)
#undef BULK_ACCESS

extern "C" void* blood_mlx_share(void* handle) {
    try {
        auto& a = mlx_array_get_({handle});
        a.eval();
        if (!a.flags().row_contiguous) {
            return nullptr;
        }
        return mlx_array_new_(a).ctx;
    } catch (const std::exception&) {
        return nullptr;
    }
}

extern "C" uintptr_t blood_mlx_test_address(void* handle) {
    return reinterpret_cast<uintptr_t>(mlx_array_get_({handle}).data<char>());
}

extern "C" void* blood_mlx_metal_buffer(void* handle) {
    return mlx_array_get_({handle}).buffer().ptr();
}

extern "C" size_t blood_mlx_byte_offset(void* handle) {
    return mlx_array_get_({handle}).offset();
}

extern "C" uintptr_t blood_mlx_test_contents(MTL::Buffer* buffer) {
    return reinterpret_cast<uintptr_t>(buffer->contents());
}

extern "C" void* blood_mlx_test_slice(void* handle, int first_row, int first_col) {
    try {
        auto& a = mlx_array_get_({handle});
        return mlx_array_new_(mx::slice(a, {first_row, first_col}, a.shape(), {1, 1},
                                        mx::Device(mx::Device::cpu))).ctx;
    } catch (const std::exception&) {
        return nullptr;
    }
}

// Test producer on a queue independent of MLX's stream.
extern "C" int blood_mlx_test_blit(MTL::Buffer* src, size_t src_offset,
                                   MTL::Buffer* dst, size_t dst_offset, size_t bytes) {
    if (!src || !dst || src == dst || src->device() != dst->device() ||
        !bytes || (src_offset | dst_offset | bytes) % sizeof(float) != 0 ||
        src_offset > src->length() || bytes > src->length() - src_offset ||
        dst_offset > dst->length() || bytes > dst->length() - dst_offset) {
        return 1;
    }
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto queue = NS::TransferPtr(dst->device()->newCommandQueue());
    if (!queue) {
        return 2;
    }
    auto command = queue->commandBuffer();
    if (!command) {
        return 2;
    }
    auto blit = command->blitCommandEncoder();
    if (!blit) {
        return 2;
    }
    blit->copyFromBuffer(src, src_offset, dst, dst_offset, bytes);
    blit->endEncoding();
    command->commit();
    command->waitUntilCompleted();
    return command->status() == MTL::CommandBufferStatusCompleted ? 0 : 3;
}

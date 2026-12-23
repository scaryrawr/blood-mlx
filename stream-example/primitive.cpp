#include <nanobind/nanobind.h>
#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/ops.h>
#include <mlx/utils.h>
#include "dispatch.h"

namespace mx = mlx::core;
using Arrays = std::vector<mx::array>;
using Plan = decltype(&blood_gate);

struct Dispatch {
    mx::Stream stream;
    const Arrays& inputs;
    mx::array& output;
    const char* name;
    std::exception_ptr error;
};

// The context is borrowed for the synchronous encode callback only. MLX owns
// the stream and tracks dependency barriers through the array bindings.
extern "C" int32_t mlx_encode(const uint8_t* context, const uint8_t* source,
        size_t length, uint32_t width, uint32_t rows, uint32_t threads) noexcept {
    auto& call = *reinterpret_cast<Dispatch*>(const_cast<uint8_t*>(context));
    try {
        auto& device = mx::metal::device(call.stream.device);
        const bool bf = call.output.dtype() == mx::bfloat16;
        const auto key = std::string(call.name) + (bf ? "_bf16" : "_fp16");
        auto library = device.get_library(key, [=] {
            std::string code = "#include <metal_stdlib>\nusing namespace metal;\n";
            code += bf ? "using T = bfloat; using T4 = bfloat4;\n"
                         "#define magnitude_exp(x) bfloat(precise::exp(abs(float(x))))\n"
                       : "using T = half; using T4 = half4;\n"
                         "#define magnitude_exp(x) precise::exp(abs(x))\n";
            return code.append(reinterpret_cast<const char*>(source), length);
        });
        auto& encoder = mx::metal::get_command_encoder(call.stream);
        encoder.set_compute_pipeline_state(device.get_kernel("apply", library));
        int slot = 0;
        for (const auto& input : call.inputs) encoder.set_input_array(input, slot++);
        encoder.set_output_array(call.output, slot++);
        encoder.set_bytes(width, slot);
        encoder.dispatch_threads(MTL::Size(width, rows, 1), MTL::Size(threads, 1, 1));
        return 0;
    } catch (...) {
        call.error = std::current_exception();
        return -2;
    }
}

class BloodKernel final : public mx::Primitive {
    const char* label;
    Plan plan;
public:
    BloodKernel(mx::Stream stream, const char* label, Plan plan)
        : Primitive(stream), label(label), plan(plan) {}
    const char* name() const override { return label; }
    void eval_cpu(const Arrays&, Arrays&) override {
        throw std::invalid_argument("Blood kernels require a Metal stream");
    }
    void eval_gpu(const Arrays& inputs, Arrays& outputs) override {
        auto& out = outputs.front();
        out.set_data(mx::allocator::malloc(out.nbytes()));
        Dispatch call{stream(), inputs, out, label, {}};
        auto cols = out.shape(-1);
        auto status = plan(reinterpret_cast<const uint8_t*>(&call), cols, out.size() / cols);
        if (call.error) std::rethrow_exception(call.error);
        if (blood_last_trap_code()) throw std::runtime_error(blood_last_trap_msg());
        if (status) throw std::invalid_argument("Invalid dispatch geometry");
    }
};

static void check_vector(const mx::array& x) {
    if (x.ndim() == 0 || !x.size() || x.shape(-1) % 4 || x.size() > UINT32_MAX ||
        (x.dtype() != mx::float16 && x.dtype() != mx::bfloat16)) {
        throw std::invalid_argument("Expected nonempty FP16 or BF16 rows, width divisible by four");
    }
}

static mx::array make_kernel(const char* label, Plan plan, mx::Shape shape, Arrays args) {
    for (const auto& x : args) {
        if (!x.flags().row_contiguous || x.offset() % (x.itemsize() == 2 ? 8 : 4)) {
            throw std::invalid_argument("Expected aligned row-contiguous arrays");
        }
    }
    const auto dtype = args[0].dtype();
    return mx::array(std::move(shape), dtype,
        std::make_shared<BloodKernel>(mx::to_stream({}), label, plan), std::move(args));
}

NB_MODULE(blood_ops, m) {
    m.def("combine", [](const mx::array& x, const mx::array& order, const mx::array& scores) {
        check_vector(x);
        if (x.ndim() != 3 || x.shape(1) != 1 || order.ndim() != 1 || order.dtype() != mx::uint32 ||
            scores.ndim() < 2 || scores.shape(-1) != 8 || scores.dtype() != mx::float32 ||
            order.size() != x.shape(0) || scores.size() != order.size()) {
            throw std::invalid_argument("Expected [8*T,1,D] experts, [8*T] indices and [...,T,8] weights");
        }
        auto shape = scores.shape();
        shape.back() = x.shape(-1);
        return make_kernel("blood_moe8", blood_combine, shape, {x, order, scores});
    });
    m.def("reduce9", [](const mx::array& residual, const mx::array& contrib, const mx::array& order) {
        check_vector(residual);
        if (residual.ndim() != 2 || contrib.ndim() != 2 || contrib.dtype() != mx::bfloat16 ||
            contrib.shape(1) != residual.shape(1) || order.ndim() != 1 || order.dtype() != mx::uint32 ||
            order.size() != contrib.shape(0) || order.size() != 9ULL * residual.shape(0)) {
            throw std::invalid_argument("Expected [T,D] residual, [9*T,D] BF16 rows and [9*T] indices");
        }
        return make_kernel("blood_reduce9", blood_reduce9, residual.shape(), {residual, contrib, order});
    });
    m.def("gate", [](const mx::array& gate, const mx::array& up) {
        check_vector(gate);
        if (up.shape() != gate.shape() || up.dtype() != gate.dtype()) {
            throw std::invalid_argument("SwiGLU operands must match");
        }
        return make_kernel("blood_swiglu", blood_gate, gate.shape(), {gate, up});
    });
}

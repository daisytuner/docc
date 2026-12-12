#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/scheduling/sdfg/passthrough_scheduler.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg::test {

/// Every MatMul node under @p node, while loops included.
inline std::vector<math::tensor::MatMulNode*> matmuls(structured_control_flow::ControlFlowNode& node) {
    std::vector<math::tensor::MatMulNode*> found;
    visitor::for_each_block(
        node,
        [&](structured_control_flow::Block& block) {
            for (auto* library_node : block.dataflow().library_nodes()) {
                if (auto* matmul = dynamic_cast<math::tensor::MatMulNode*>(library_node)) {
                    found.push_back(matmul);
                }
            }
        },
        true
    );
    return found;
}

/// The MatMul nodes under @p node that multiply Int8 operands, as contraction precisions emulate float ones with.
inline size_t int8_products(structured_control_flow::ControlFlowNode& node) {
    auto found = matmuls(node);
    return std::count_if(found.begin(), found.end(), [](auto* matmul) {
        return matmul->input_type() == types::PrimitiveType::Int8;
    });
}

template<typename T>
long double widen(T value) {
    // Neither _Float16 nor __bf16 converts to long double directly on every compiler.
    if constexpr (sizeof(T) <= 2) {
        return static_cast<long double>(static_cast<float>(value));
    } else {
        return static_cast<long double>(value);
    }
}

/**
 * Row-major operands of an @p m x @p k by @p k x @p n contraction: full-precision significands, rows of A apart by
 * 2^@p row_step in magnitude, columns of B by 2^@p column_step in a cycle of four, negative values, and an all-zero
 * row 1 of A. Narrow types need small steps to stay in range.
 */
template<typename T>
void fill(std::vector<T>& a, std::vector<T>& b, int64_t m, int64_t n, int64_t k, int row_step = 7, int column_step = 5) {
    std::mt19937_64 random(12345);
    auto next = [&]() {
        return std::ldexp(static_cast<double>(random() >> 11), -52) - 1.0;
    };
    a.resize(m * k);
    b.resize(k * n);
    for (int64_t i = 0; i < m; i++) {
        for (int64_t l = 0; l < k; l++) {
            a[i * k + l] = i == 1 ? T(0) : static_cast<T>(std::ldexp(next(), static_cast<int>(i) * row_step - 12));
        }
    }
    for (int64_t l = 0; l < k; l++) {
        for (int64_t j = 0; j < n; j++) {
            b[l * n + j] = static_cast<T>(std::ldexp(next(), static_cast<int>(j % 4) * column_step - 3));
        }
    }
}

/// Largest error of the row-major @p y = @p a @ @p b relative to sum_k |A[i, k] B[k, j]|; expects finite results and
/// exact zeros where every product is zero.
template<typename T, typename R = T>
double relative_error(
    const std::vector<T>& a, const std::vector<T>& b, const std::vector<R>& y, int64_t m, int64_t n, int64_t k
) {
    double worst = 0;
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            long double exact = 0, magnitude = 0;
            for (int64_t l = 0; l < k; l++) {
                auto product = widen(a[i * k + l]) * widen(b[l * n + j]);
                exact += product;
                magnitude += std::fabs(product);
            }
            auto result = widen(y[i * n + j]);
            // A NaN would slip through the maximum below.
            EXPECT_TRUE(std::isfinite(result)) << "row " << i << ", column " << j;
            if (magnitude == 0) {
                EXPECT_EQ(result, 0) << "row " << i << ", column " << j;
            } else {
                worst = std::max(worst, static_cast<double>(std::fabs(result - exact) / magnitude));
            }
        }
    }
    return worst;
}

/**
 * Artificial targets that differ only in their TargetPrecision, for testing the precision a frontend computes in
 * without the hardware. They schedule nothing.
 */
struct PrecisionTestTargets {
    /// A CPU: computes every type natively.
    static constexpr const char* CPU = "precision_test_cpu";
    /// A unit that multiplies only integers: Ozaki by default, with exponent rescaling.
    static constexpr const char* INT8 = "precision_test_int8";
    /// A unit that multiplies only integers and computes in a float of 11 significand bits and 7 exponent bits, without
    /// Double, floor or exact powers of two, and stores neither Half nor BFloat: slicing Ozaki with direct rescaling.
    static constexpr const char* LOW_PRECISION = "precision_test_low_precision";

    static docc::target::TargetPrecision precision(const std::string& name) {
        docc::target::TargetPrecision precision;
        if (name == INT8) {
            precision.default_contraction = "ozaki";
        } else if (name == LOW_PRECISION) {
            precision.default_contraction = "ozaki1";
            precision.direct_rescaling = true;
            precision.contraction_bits = 13;
            precision.contraction_min_normal = std::ldexp(1.0, -62);
            precision.widened_float_types = {types::PrimitiveType::Half, types::PrimitiveType::BFloat};
        }
        return precision;
    }

    /// Adds the targets to @p context; they live for the rest of the process.
    static void register_in(plugins::Context& context) {
        static std::vector<std::unique_ptr<docc::target::DoccTarget>> targets;
        if (targets.empty()) {
            for (auto* name : {CPU, INT8, LOW_PRECISION}) {
                auto target = std::make_unique<docc::target::DoccTarget>();
                target->short_name = name;
                target->precision = precision(name);
                target->scheduling.create_sdfg_scheduler = [](const docc::target::TargetOptions&) {
                    return std::unique_ptr<
                        passes::scheduler::SDFGScheduler>(std::make_unique<scheduling::sdfg::PassthroughScheduler>());
                };
                target->scheduling.create_loop_schedulers = [](const docc::target::TargetOptions&) {
                    return std::vector<std::shared_ptr<passes::scheduler::LoopScheduler>>{};
                };
                targets.push_back(std::move(target));
            }
        }
        for (auto& target : targets) {
            context.add_target(target.get());
        }
    }
};

} // namespace sdfg::test

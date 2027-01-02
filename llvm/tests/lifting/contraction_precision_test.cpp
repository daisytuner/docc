#include <gtest/gtest.h>

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Passes/PassBuilder.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "compile_and_load.h"
#include "docc/analysis/sdfg_registry.h"
#include "docc/cmd_args.h"
#include "docc/docc.h"
#include "docc/passes/lifting_pipeline.h"
#include "lifting/test_utils.h"
#include "precision_testing.h"
#include "sdfg/analysis/type_analysis.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/fp_math/passes/contraction_precision.h"
#include "sdfg/visitor/for_each.h"

using namespace docc;
using sdfg::test::PrecisionTestTargets;
using sdfg::types::PrimitiveType;

namespace {

/// Sets a command-line option for the scope.
class OptionScope {
    llvm::cl::opt<std::string>& option_;
    std::string old_;

public:
    OptionScope(llvm::cl::opt<std::string>& option, const std::string& value)
        : option_(option), old_(option.getValue()) {
        option_ = value;
    }
    ~OptionScope() {
        option_ = old_;
    }
};

/// What the C frontend makes of a translation unit: its SDFGs after lifting and the contraction precision.
struct Lowered {
    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> module;
    analysis::AnalysisManager am;

    std::vector<sdfg::StructuredSDFG*> sdfgs() {
        std::vector<sdfg::StructuredSDFG*> found;
        am.get<analysis::SDFGRegistry>().for_each_sdfg_modifiable(*module, [&](sdfg::StructuredSDFG& sdfg) {
            found.push_back(&sdfg);
        });
        return found;
    }
};

/// LLVM IR of the C @p source as clang hands it to the pipeline's start, where docc's passes run.
std::unique_ptr<llvm::Module> compile_c(const std::string& source, llvm::LLVMContext& context) {
    static int sources = 0;
    auto folder = std::filesystem::temp_directory_path() / ("docc_llvm_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(folder);
    auto c = folder / ("source_" + std::to_string(sources) + ".c");
    auto ir = folder / ("source_" + std::to_string(sources++) + ".ll");
    std::ofstream(c) << source;
    std::string command = std::string(DOCC_TEST_CXX_COMPILER) +
                          " -x c -O1 -Xclang -disable-llvm-passes -S -emit-llvm " + c.string() + " -o " + ir.string() +
                          " 2>&1";
    if (std::system(command.c_str()) != 0) {
        throw std::runtime_error("Compiling " + c.string() + " failed: " + command);
    }
    std::stringstream text;
    text << std::ifstream(ir).rdbuf();
    return loadModuleFromIR(text.str(), context);
}

/// Runs the C frontend's passes up to the contraction precision on @p source for @p target with @p spec, the target's
/// default if empty.
std::unique_ptr<Lowered>
lower(const std::string& source, const std::string& target, const std::string& spec = "", bool einsum = false) {
    register_sdfg_dispatchers();
    PrecisionTestTargets::register_in(docc_context());
    OptionScope tune(DOCC_TUNE, target);
    OptionScope precision(DOCC_CONTRACTION_PRECISION, spec);

    auto lowered = std::make_unique<Lowered>();
    lowered->module = compile_c(source, lowered->context);
    if (!lowered->module) {
        throw std::runtime_error("Cannot parse the IR of:\n" + source);
    }
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder builder;
    builder.registerModuleAnalyses(mam);
    builder.registerCGSCCAnalyses(cgam);
    builder.registerFunctionAnalyses(fam);
    builder.registerLoopAnalyses(lam);
    builder.crossRegisterProxies(lam, fam, cgam, mam);
    llvm::ModulePassManager mpm;
    passes::add_lifting_passes(mpm, lowered->am, einsum, false);
    mpm.run(*lowered->module, mam);
    return lowered;
}

std::multiset<std::string> library_codes(sdfg::StructuredSDFG& sdfg) {
    std::multiset<std::string> codes;
    sdfg::visitor::for_each_block(
        sdfg.root(),
        [&](sdfg::structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                codes.insert(node->code().value());
            }
        },
        true
    );
    return codes;
}

/// The containers whose names start with @p prefix: "_oz_" for Ozaki's buffers, "_q_" for quantization's.
size_t containers_with(sdfg::StructuredSDFG& sdfg, const std::string& prefix) {
    return std::count_if(sdfg.containers().begin(), sdfg.containers().end(), [&](const std::string& name) {
        return name.starts_with(prefix);
    });
}

/// The CMath nodes computing with exponents, which direct rescaling avoids.
size_t exponent_operations(sdfg::StructuredSDFG& sdfg) {
    size_t count = 0;
    sdfg::visitor::for_each_block(
        sdfg.root(),
        [&](sdfg::structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                if (auto* cmath = dynamic_cast<sdfg::math::cmath::CMathNode*>(node)) {
                    using sdfg::math::cmath::CMathFunction;
                    auto function = cmath->function();
                    count += function == CMathFunction::floor || function == CMathFunction::trunc ||
                             function == CMathFunction::exp2 || function == CMathFunction::log2;
                }
            }
        },
        true
    );
    return count;
}

bool holds_double(sdfg::StructuredSDFG& sdfg) {
    ::sdfg::analysis::AnalysisManager analysis_manager(sdfg);
    auto& type_analysis = analysis_manager.get<::sdfg::analysis::TypeAnalysis>();
    for (auto& name : sdfg.containers()) {
        if (type_analysis.declaration(name).primitive_type() == PrimitiveType::Double) {
            return true;
        }
    }
    return false;
}

/// A known gap of the C frontend: skips the test while @p holds is false, and fails once it holds, so that the test
/// becomes a regular one.
void known_gap(bool holds, const std::string& gap) {
    if (holds) {
        FAIL() << "Fixed: " << gap << ". Turn this test into a regular one.";
    }
    GTEST_SKIP() << "Known gap: " << gap;
}

constexpr int64_t M = 6, N = 9, K = 33;

std::string blas_prefix(const std::string& type) {
    return type == "double" ? "d" : "s";
}

/// f(a, b, y): y = a @ b of @p type ("double" or "float") by a CBLAS call, with constant coefficients.
std::string gemm_call(const std::string& type) {
    return "void cblas_" + blas_prefix(type) + "gemm(int, int, int, int, int, int, " + type + ", const " + type +
           "*, int, const " + type + "*, int, " + type + ", " + type + "*, int);\n" + "void f(" + type + "* a, " +
           type + "* b, " + type + "* y) { cblas_" + blas_prefix(type) +
           "gemm(101, 111, 111, 6, 9, 33, 1.0, a, 33, b, 9, 0.0, y, 9); }\n";
}

/// f(a, b, y): y += a @ b of @p type by loops over arrays, which einsum lifts.
std::string gemm_loops(const std::string& type) {
    return "void f(" + type + " a[6][33], " + type + " b[33][9], " + type + " y[6][9]) {\n" +
           "  for (int i = 0; i < 6; i++) for (int j = 0; j < 9; j++)\n" +
           "    for (int k = 0; k < 33; k++) y[i][j] += a[i][k] * b[k][j]; }\n";
}

/// f(a, b, y): y += a @ b of @p type by loops over pointers, indexed by hand.
std::string gemm_flat_loops(const std::string& type) {
    return "void f(" + type + "* restrict a, " + type + "* restrict b, " + type + "* restrict y) {\n" +
           "  for (int i = 0; i < 6; i++) for (int j = 0; j < 9; j++)\n" +
           "    for (int k = 0; k < 33; k++) y[i * 9 + j] += a[i * 33 + k] * b[k * 9 + j]; }\n";
}

enum class Form { Call, Loops };

/// The C function f computing y = a @ b of @p type in @p form, and whether it needs einsum lifting.
std::pair<std::string, bool> gemm(Form form, const std::string& type) {
    return form == Form::Call ? std::pair{gemm_call(type), false} : std::pair{gemm_loops(type), true};
}

} // namespace

// Base cases: one contraction per C form and element type, lowered for each artificial target with its default
// precision. lower_precision asserts check_precision for each; these tests check that the frontend gets there, by the
// target's own precision.

class CContractionPrecisionTest : public ::testing::TestWithParam<std::tuple<Form, std::string, std::string>> {};

TEST_P(CContractionPrecisionTest, ComputesInTheTargetsPrecision) {
    auto [form, type, target] = GetParam();
    auto [source, einsum] = gemm(form, type);
    auto lowered = lower(source, target, "", einsum);
    auto& sdfg = *lowered->sdfgs().at(0);
    auto precision = PrecisionTestTargets::precision(target);
    auto spec = sdfg::fp_math::ContractionPrecision::parse(precision.default_contraction);

    sdfg::analysis::AnalysisManager analysis_manager(sdfg);
    EXPECT_TRUE(sdfg::fp_math::check_precision(sdfg, analysis_manager, precision, spec).empty());
    if (spec.kind == sdfg::fp_math::ContractionPrecision::Kind::Native) {
        // A CBLAS call stays a GEMM; loops lift into a MatMul, which this target, mapping nothing to BLAS, expands
        // into loops again before code generation.
        if (form == Form::Call) {
            EXPECT_EQ(library_codes(sdfg).count("GEMM"), 1);
        } else {
            EXPECT_EQ(library_codes(sdfg).count("ml::MatMul"), 0);
        }
        EXPECT_EQ(containers_with(sdfg, "_oz_"), 0);
        return;
    }
    EXPECT_EQ(library_codes(sdfg).count("GEMM"), 0);
    EXPECT_GT(containers_with(sdfg, "_oz_"), 0);
    if (precision.direct_rescaling) {
        EXPECT_EQ(exponent_operations(sdfg), 0);
        EXPECT_EQ(holds_double(sdfg), type == "double");
    } else {
        EXPECT_GT(exponent_operations(sdfg), 0);
    }
}

INSTANTIATE_TEST_SUITE_P(
    FormsTypesAndTargets,
    CContractionPrecisionTest,
    ::testing::Combine(
        ::testing::Values(Form::Call, Form::Loops),
        ::testing::Values(std::string("double"), std::string("float")),
        ::testing::Values(
            std::string(PrecisionTestTargets::CPU),
            std::string(PrecisionTestTargets::INT8),
            std::string(PrecisionTestTargets::LOW_PRECISION)
        )
    ),
    [](const auto& info) {
        return std::string(std::get<0>(info.param) == Form::Call ? "call_" : "loops_") + std::get<1>(info.param) + "_" +
               std::get<2>(info.param).substr(std::string("precision_test_").size());
    }
);

TEST(CContractionPrecisionTest, AppliesEverySpec) {
    for (auto [spec, prefix] :
         {std::pair{"int2", "_q_"},
          {"int8", "_q_"},
          {"ozaki", "_oz_"},
          {"ozaki1", "_oz_"},
          {"ozaki1:2", "_oz_"},
          {"ozaki2", "_oz_"},
          {"ozaki2:3", "_oz_"}}) {
        auto lowered = lower(gemm_call("double"), PrecisionTestTargets::CPU, spec);
        auto& sdfg = *lowered->sdfgs().at(0);
        EXPECT_EQ(library_codes(sdfg).count("GEMM"), 0) << spec;
        EXPECT_GT(containers_with(sdfg, prefix), 0) << spec;
    }
}

TEST(CContractionPrecisionTest, RejectsMalformedAndUnsupportedSpecs) {
    EXPECT_THROW(lower(gemm_call("double"), PrecisionTestTargets::CPU, "ozaki3"), std::invalid_argument);
    // Exponent rescaling, which ozaki2 needs, is what the low-precision unit lacks.
    EXPECT_THROW(lower(gemm_call("double"), PrecisionTestTargets::LOW_PRECISION, "ozaki2"), std::invalid_argument);
}

TEST(CContractionPrecisionTest, RejectsContractionsItCannotEmulate) {
    std::string dot =
        "double cblas_ddot(int, const double*, int, const double*, int);\n"
        "double f(double* x, double* y) { return cblas_ddot(33, x, 1, y, 1); }\n";
    std::string runtime_alpha =
        "void cblas_dgemm(int, int, int, int, int, int, double, const double*, int, const double*, int, double, "
        "double*, int);\n"
        "void f(double alpha, double* a, double* b, double* y) {\n"
        "  cblas_dgemm(101, 111, 111, 6, 9, 33, alpha, a, 33, b, 9, 0.0, y, 9); }\n";
    for (auto& source : {dot, runtime_alpha}) {
        EXPECT_NO_THROW(lower(source, PrecisionTestTargets::CPU));
        EXPECT_THROW(lower(source, PrecisionTestTargets::INT8), std::runtime_error);
    }
}

TEST(CContractionPrecisionTest, RejectsFloatTypesTheTargetDoesNotStore) {
    // A C caller passes its own _Float16 and __bf16 buffers, which nothing converts.
    for (auto type : {"_Float16", "__bf16"}) {
        std::string source = std::string("void f(") + type + "* a, " + type +
                             "* y) { for (int i = 0; i < 8; i++) y[i] = a[i] * a[i]; }\n";
        EXPECT_NO_THROW(lower(source, PrecisionTestTargets::CPU)) << type;
        try {
            lower(source, PrecisionTestTargets::LOW_PRECISION);
            ADD_FAILURE() << type << " was accepted";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string(error.what()).find("does not widen"), std::string::npos) << error.what();
        }
    }
}

TEST(CContractionPrecisionTest, LeavesIntegerContractions) {
    std::string source =
        "void f(signed char a[6][33], signed char b[33][9], int y[6][9]) {\n"
        "  for (int i = 0; i < 6; i++) for (int j = 0; j < 9; j++)\n"
        "    for (int k = 0; k < 33; k++) y[i][j] += a[i][k] * b[k][j]; }\n";
    for (auto target : {PrecisionTestTargets::INT8, PrecisionTestTargets::LOW_PRECISION}) {
        auto lowered = lower(source, target, "", true);
        auto& sdfg = *lowered->sdfgs().at(0);
        EXPECT_EQ(containers_with(sdfg, "_oz_") + containers_with(sdfg, "_q_"), 0) << target;
    }
}

// Inductive steps: what holds for one contraction holds for several in a translation unit, and under loops.

TEST(CContractionPrecisionTest, LowersEveryFunction) {
    std::string source = gemm_call("double");
    std::string loops = gemm_loops("float");
    loops.replace(loops.find("void f("), 7, "void g(");
    auto lowered = lower(source + loops, PrecisionTestTargets::INT8, "", true);
    auto sdfgs = lowered->sdfgs();
    ASSERT_EQ(sdfgs.size(), 2);
    for (auto* sdfg : sdfgs) {
        EXPECT_EQ(library_codes(*sdfg).count("GEMM"), 0) << sdfg->name();
        EXPECT_GT(containers_with(*sdfg, "_oz_"), 0) << sdfg->name();
    }
}

TEST(CContractionPrecisionTest, LowersContractionsInLoops) {
    std::string source =
        "void cblas_dgemm(int, int, int, int, int, int, double, const double*, int, const double*, int, double, "
        "double*, int);\n"
        "void f(int n, double* a, double* b, double* y) {\n"
        "  for (int r = 0; r < n; r++) cblas_dgemm(101, 111, 111, 6, 9, 33, 1.0, a + r * 198, 33, b, 9, 0.0, "
        "y + r * 54, 9); }\n";
    auto lowered = lower(source, PrecisionTestTargets::INT8);
    auto& sdfg = *lowered->sdfgs().at(0);
    EXPECT_EQ(library_codes(sdfg).count("GEMM"), 0);
    EXPECT_GT(containers_with(sdfg, "_oz_"), 0);
}

// Known gaps of the C frontend: contractions it does not lift compute natively, whatever the precision.

TEST(CContractionPrecisionTest, KnownGap_LiftsHandIndexedLoops) {
    auto lowered = lower(gemm_flat_loops("double"), PrecisionTestTargets::INT8, "", true);
    known_gap(containers_with(*lowered->sdfgs().at(0), "_oz_") > 0, "loops indexing pointers by hand are not lifted");
}

TEST(CContractionPrecisionTest, KnownGap_LiftsNarrowFloatLoops) {
    // Clang computes _Float16 and __bf16 in float, so the loops multiply widened loads, which einsum does not lift.
    bool lifted = true;
    for (auto type : {"_Float16", "__bf16"}) {
        auto lowered = lower(gemm_loops(type), PrecisionTestTargets::CPU, "ozaki1", true);
        lifted &= containers_with(*lowered->sdfgs().at(0), "_oz_") > 0;
    }
    known_gap(lifted, "contractions of _Float16 and __bf16 loops are not lifted");
}

namespace {

/// The largest relative error of f, lowered from @p source for @p target with @p spec, compiled and run.
template<typename T>
double lowered_error(const std::string& source, bool einsum, const std::string& target, const std::string& spec) {
    auto lowered = lower(source, target, spec, einsum);
    sdfg::builder::StructuredSDFGBuilder builder(*lowered->sdfgs().at(0));
    auto function = reinterpret_cast<void (*)(void*, void*, void*)>(sdfg::test::compile_and_load(builder));
    std::vector<T> a, b, y(M * N, T(0));
    sdfg::test::fill(a, b, M, N, K);
    function(a.data(), b.data(), y.data());
    return sdfg::test::relative_error(a, b, y, M, N, K);
}

} // namespace

/// Twice the unit roundoff of @p type: Ozaki at full precision errs no more than native arithmetic does.
double full_precision(PrimitiveType type) {
    return std::ldexp(1.0, 1 - sdfg::types::significand_bits(type));
}

TEST(CContractionPrecisionNumericTest, OzakiComputesAtTheTypesPrecision) {
    for (auto [target, spec] :
         {std::pair{PrecisionTestTargets::CPU, "ozaki"},
          {PrecisionTestTargets::CPU, "ozaki1"},
          {PrecisionTestTargets::CPU, "ozaki2"},
          {PrecisionTestTargets::INT8, ""}}) {
        EXPECT_LE(lowered_error<double>(gemm_call("double"), false, target, spec), full_precision(PrimitiveType::Double))
            << target << " " << spec;
        EXPECT_LE(lowered_error<float>(gemm_call("float"), false, target, spec), full_precision(PrimitiveType::Float))
            << target << " " << spec;
    }
}

TEST(CContractionPrecisionNumericTest, FewerSlicesAndBitsLoseAccuracy) {
    auto one_slice = lowered_error<double>(gemm_call("double"), false, PrecisionTestTargets::CPU, "ozaki1:1");
    // One slice keeps 7 bits of each operand.
    EXPECT_GT(one_slice, 1e-3);
    EXPECT_LE(one_slice, std::ldexp(1.0, -6));
    double previous = 0;
    for (int bits : {8, 6, 4}) {
        auto error =
            lowered_error<float>(gemm_call("float"), false, PrecisionTestTargets::CPU, "int" + std::to_string(bits));
        // Within a quantization step of the largest magnitude, which int<bits> represents as 2^(bits - 1) - 1.
        EXPECT_LE(error, 1.0 / ((1 << (bits - 1)) - 1)) << bits;
        EXPECT_GT(error, previous) << bits;
        previous = error;
    }
}

TEST(CContractionPrecisionNumericTest, LowPrecisionTargetComputesAtItsOwnPrecision) {
    // The unit computes in 13 bits, so either type's result is that precise, and no more.
    for (auto error :
         {lowered_error<double>(gemm_call("double"), false, PrecisionTestTargets::LOW_PRECISION, ""),
          lowered_error<float>(gemm_call("float"), false, PrecisionTestTargets::LOW_PRECISION, "")}) {
        EXPECT_LE(error, std::ldexp(1.0, -13));
        EXPECT_GT(error, full_precision(PrimitiveType::Float));
    }
}

TEST(CContractionPrecisionNumericTest, RunsLiftedLoops) {
    EXPECT_LE(
        lowered_error<double>(gemm_loops("double"), true, PrecisionTestTargets::INT8, ""),
        full_precision(PrimitiveType::Double)
    );
}

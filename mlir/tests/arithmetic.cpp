#include <gtest/gtest.h>

#include "helpers.h"

#define binary_float_test(op)                                                           \
    TEST(ArithmeticTest, BinaryFloat_##op) {                                            \
        check<ScalarF32, ScalarF32, ScalarF32>(                                         \
            "func.func @test_" #op "(%a : f32, %b : f32) -> f32 {\n    %c = arith." #op \
            " %a, %b : f32\n    func.return %c : f32\n}\n",                             \
            "test_" #op,                                                                \
            {},                                                                         \
            []() -> ScalarF32 {                                                         \
                return ScalarF32::empty();                                              \
            },                                                                          \
            ScalarF32::value(1.0f),                                                     \
            ScalarF32::value(3.0f)                                                      \
        );                                                                              \
    }
binary_float_test(addf);
binary_float_test(divf);
binary_float_test(mulf);
binary_float_test(remf);
binary_float_test(subf);

#define binary_int_test(op)                                                             \
    TEST(ArithmeticTest, BinaryInt_##op) {                                              \
        check<ScalarSI32, ScalarSI32, ScalarSI32>(                                      \
            "func.func @test_" #op "(%a : i32, %b : i32) -> i32 {\n    %c = arith." #op \
            " %a, %b : i32\n    func.return %c : i32\n}\n",                             \
            "test_" #op,                                                                \
            {},                                                                         \
            []() -> ScalarSI32 {                                                        \
                return ScalarSI32::empty();                                             \
            },                                                                          \
            ScalarSI32::value(4),                                                       \
            ScalarSI32::value(2)                                                        \
        );                                                                              \
    }
binary_int_test(addi);
binary_int_test(andi);
binary_int_test(divsi);
binary_int_test(divui);
binary_int_test(maxsi);
binary_int_test(maxui);
binary_int_test(minsi);
binary_int_test(minui);
binary_int_test(muli);
binary_int_test(ori);
binary_int_test(remsi);
binary_int_test(remui);
binary_int_test(shli);
binary_int_test(shrsi);
binary_int_test(shrui);
binary_int_test(subi);
binary_int_test(xori);

TEST(ArithmeticTest, Single_bitcast) {
    check_static<ScalarF32, ScalarSI32>(
        R"(
func.func @test_bitcast(%a : i32) -> f32 {
    %b = arith.bitcast %a : i32 to f32
    func.return %b : f32
}
)",
        "test_bitcast",
        {},
        ScalarF32::value(3.0f),
        []() -> ScalarF32 {
            return ScalarF32::empty();
        },
        ScalarSI32::value(3)
    );
}

#define compare_float_test(predicate)                                                                          \
    TEST(ArithmeticTest, Multi_cmpf_##predicate) {                                                             \
        check<ScalarI1, ScalarF32, ScalarF32>(                                                                 \
            "func.func @test_cmpf_" #predicate "(%a : f32, %b : f32) -> i1 {\n    %c = arith.cmpf " #predicate \
            ", %a, %b : f32\n    func.return %c : i1\n}\n",                                                    \
            "test_cmpf_" #predicate,                                                                           \
            {},                                                                                                \
            []() -> ScalarI1 {                                                                                 \
                return ScalarI1::empty();                                                                      \
            },                                                                                                 \
            ScalarF32::value(1.5f),                                                                            \
            ScalarF32::value(3.2f)                                                                             \
        );                                                                                                     \
    }
compare_float_test(false);
compare_float_test(oeq);
compare_float_test(oge);
compare_float_test(ogt);
compare_float_test(ole);
compare_float_test(olt);
compare_float_test(one);
compare_float_test(ord);
compare_float_test(true);
compare_float_test(ueq);
compare_float_test(uge);
compare_float_test(ugt);
compare_float_test(ule);
compare_float_test(ult);
compare_float_test(une);
compare_float_test(uno);

#define compare_int_test(predicate)                                                                            \
    TEST(ArithmeticTest, Multi_cmpi_##predicate) {                                                             \
        check<ScalarI1, ScalarSI32, ScalarSI32>(                                                               \
            "func.func @test_cmpi_" #predicate "(%a : i32, %b : i32) -> i1 {\n    %c = arith.cmpi " #predicate \
            ", %a, %b : i32\n    func.return %c : i1\n}\n",                                                    \
            "test_cmpi_" #predicate,                                                                           \
            {},                                                                                                \
            []() -> ScalarI1 {                                                                                 \
                return ScalarI1::empty();                                                                      \
            },                                                                                                 \
            ScalarSI32::value(8),                                                                              \
            ScalarSI32::value(7)                                                                               \
        );                                                                                                     \
    }
compare_int_test(eq);
compare_int_test(ne);
compare_int_test(sge);
compare_int_test(sgt);
compare_int_test(sle);
compare_int_test(slt);
compare_int_test(uge);
compare_int_test(ugt);
compare_int_test(ule);
compare_int_test(ult);


TEST(ArithmeticTest, Single_constant) {
    check<ScalarSI32>(
        R"(
func.func @test_constant() -> i32 {
    %a = arith.constant 42 : i32
    func.return %a : i32
}
)",
        "test_constant",
        {},
        []() -> ScalarSI32 {
            return ScalarSI32::empty();
        }
    );
}

#define cast_test(op, in_type, in_buffer, in_value, out_type, out_buffer)                                       \
    TEST(ArithmeticTest, Cast_##op) {                                                                           \
        check<out_buffer, in_buffer>(                                                                           \
            "func.func @test_" #op "(%a : " in_type ") -> " out_type " {\n    %b = arith." #op " %a : " in_type \
            " to " out_type "\n    func.return %b : " out_type "\n}\n",                                         \
            "test_" #op,                                                                                        \
            {},                                                                                                 \
            []() -> out_buffer {                                                                                \
                return out_buffer::empty();                                                                     \
            },                                                                                                  \
            in_buffer::value(in_value)                                                                          \
        );                                                                                                      \
    }
cast_test(extf, "f32", ScalarF32, 8.65f, "f64", ScalarF64);
cast_test(extsi, "i32", ScalarSI32, 10, "i64", ScalarSI64);
cast_test(extui, "i32", ScalarSI32, 10, "i64", ScalarSI64);
cast_test(fptosi, "f32", ScalarF32, 3.2f, "i32", ScalarSI32);
cast_test(fptoui, "f32", ScalarF32, 3.2f, "i32", ScalarSI32);
cast_test(sitofp, "i32", ScalarSI32, 3, "f32", ScalarF32);
cast_test(truncf, "f64", ScalarF64, 1.26, "f32", ScalarF32);
cast_test(trunci, "i32", ScalarSI32, 4, "i16", ScalarSI16);
cast_test(uitofp, "i32", ScalarSI32, 34, "f32", ScalarF32);

TEST(ArithmeticTest, Single_int_fma) {
    check<ScalarSI32, ScalarSI32, ScalarSI32, ScalarSI32>(
        R"(
func.func @test_int_fma(%a : i32, %b : i32, %c : i32) -> i32 {
    %tmp = arith.muli %a, %b : i32
    %d = arith.addi %tmp, %c : i32
    func.return %d : i32
}
)",
        "test_int_fma",
        {},
        []() -> ScalarSI32 {
            return ScalarSI32::empty();
        },
        ScalarSI32::value(3),
        ScalarSI32::value(4),
        ScalarSI32::value(6)
    );
}

TEST(ArithmeticTest, Single_negf) {
    check<ScalarF32, ScalarF32>(
        R"(
func.func @test_negf(%a : f32) -> f32 {
    %b = arith.negf %a : f32
    func.return %b : f32
}
)",
        "test_negf",
        {},
        []() -> ScalarF32 {
            return ScalarF32::empty();
        },
        ScalarF32::value(3.45f)
    );
}

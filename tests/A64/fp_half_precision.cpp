/* This file is part of the dynarmic project.
 * Copyright (c) 2026 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "./testenv.h"

using namespace Dynarmic;

namespace {

using Elements = std::array<u16, 8>;

Vector Pack(const Elements& elements) {
    Vector result{};
    for (size_t i = 0; i < elements.size(); ++i) {
        result[i / 4] |= u64{elements[i]} << (i % 4 * 16);
    }
    return result;
}

struct TestCase {
    u32 instruction;  // of v0, v1, v2 and v3
    const char* name;
    Elements expected;
    Vector accumulator{~u64{0}, ~u64{0}};  // what v0 has before
};

//                       1.0     1.5     +Inf    SNaN    denorm  maximum -2.0    0.0
constexpr Elements n1{0x3c00, 0x3e00, 0x7c00, 0x7c01, 0x0001, 0x7bff, 0xc000, 0x0000};
//                       2.0     0.5     -Inf    1.0     denorm  maximum 3.0     0.0
constexpr Elements n2{0x4000, 0x3800, 0xfc00, 0x3c00, 0x0001, 0x7bff, 0x4200, 0x0000};
//                       -2.0
constexpr Elements n3{0xc000, 0, 0, 0, 0, 0, 0, 0};

const std::vector test_cases{
    TestCase{0x4e421420, "FADD V0.8H, V1.8H, V2.8H", {0x4200, 0x4000, 0x7e00, 0x7e01, 0x0002, 0x7c00, 0x3c00, 0x0000}},
    TestCase{0x0e421420, "FADD V0.4H, V1.4H, V2.4H", {0x4200, 0x4000, 0x7e00, 0x7e01}},
    TestCase{0x6e421c20, "FMUL V0.8H, V1.8H, V2.8H", {0x4000, 0x3a00, 0xfc00, 0x7e01, 0x0000, 0x7c00, 0xc600, 0x0000}},
    TestCase{0x6e423c20, "FDIV V0.8H, V1.8H, V2.8H", {0x3800, 0x4200, 0x7e00, 0x7e01, 0x3c00, 0x3c00, 0xb955, 0x7e00}},
    TestCase{0x6ec22420, "FCMGT V0.8H, V1.8H, V2.8H", {0x0000, 0xffff, 0xffff, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000}},
    TestCase{0x6e421420, "FADDP V0.8H, V1.8H, V2.8H", {0x4100, 0x7e01, 0x7bff, 0xc000, 0x4100, 0xfc00, 0x7bff, 0x4200}},
    TestCase{0x4e30f820, "FMAXV H0, V1.8H", {0x7e01}},
    TestCase{0x1ee22820, "FADD H0, H1, H2", {0x4200}},
    TestCase{0x1fc20c20, "FMADD H0, H1, H2, H3", {0x0000}},
    TestCase{0x1ee1c040, "FSQRT H0, H2", {0x3da8}},
    TestCase{0x4f1ffc20, "FCVTZS V0.8H, V1.8H, #1", {0x0002, 0x0003, 0x7fff, 0x0000, 0x0000, 0x7fff, 0xfffc, 0x0000}},
    TestCase{0x2f1ffc20, "FCVTZU V0.4H, V1.4H, #1", {0x0002, 0x0003, 0xffff, 0x0000}},
    TestCase{0x4f1ce420, "SCVTF V0.8H, V1.8H, #4", {0x6380, 0x63c0, 0x67c0, 0x67c0, 0x2c00, 0x67c0, 0xe400, 0x0000}},
    TestCase{0x7f1ce440, "UCVTF H0, H2, #4", {0x6400}},
    TestCase{0x4e22ec20, "FMLAL V0.4S, V1.4H, V2.4H", {0x0000, 0x4000, 0x0000, 0x3f40, 0x0000, 0xff80, 0x2000, 0x7fc0}, {}},
    TestCase{0x2e22cc20, "FMLAL2 V0.2S, V1.2H, V2.2H, whose second product has a signaling NaN in V1", {0x0000, 0xff80, 0x2000, 0x7fc0}, {0x7fc00000'00000000, 0}},
    TestCase{0x2ea2cc20, "FMLSL2 V0.2S, V1.2H, V2.2H", {0x0000, 0x7f80, 0x2000, 0xffc0}, {}},
    TestCase{0x4f920020, "FMLAL V0.4S, V1.4H, V2.H[1]", {0x0000, 0x3f00, 0x0000, 0x3f40, 0x0000, 0x7f80, 0x2000, 0x7fc0}, {}},
};

}  // namespace

TEST_CASE("A64: Half precision", "[a64]") {
    A64TestEnv env;
    A64::Jit jit{A64::UserConfig{&env}};

    for (const auto& test_case : test_cases) {
        INFO(test_case.name);
        env.code_mem_start_address = env.code_mem_start_address + env.code_mem.size() * 4;
        env.code_mem = {test_case.instruction, 0x14000000};  // B .

        jit.SetVector(0, test_case.accumulator);
        jit.SetVector(1, Pack(n1));
        jit.SetVector(2, Pack(n2));
        jit.SetVector(3, Pack(n3));
        jit.SetPC(env.code_mem_start_address);

        env.ticks_left = 2;
        jit.Run();

        REQUIRE(jit.GetVector(0) == Pack(test_case.expected));
    }
}

TEST_CASE("A64: Half precision from a doubleword that double precision rounds", "[a64]") {
    A64TestEnv env;
    A64::Jit jit{A64::UserConfig{&env}};

    env.code_mem.emplace_back(0x9ec24020);  // SCVTF H0, X1, #48
    env.code_mem.emplace_back(0x9ec34022);  // UCVTF H2, X1, #48
    env.code_mem.emplace_back(0x14000000);  // B .

    //                      X1                  H0      H2
    const std::vector<std::array<u64, 3>> cases{
        {0x4008'0000'0000'0000, 0x7400, 0x7400},  // half way to the next, which is odd
        {0x4008'0000'0000'0001, 0x7401, 0x7401},
        {0xbff7'ffff'ffff'ffff, 0xf401, 0x7a00},
        {0xbff8'0000'0000'0000, 0xf400, 0x7a00},
        {0x0000'0000'0000'0001, 0x0000, 0x0000},
        {0xffff'ffff'ffff'ffff, 0x8000, 0x7c00},
    };
    for (const auto& [integer, from_signed, from_unsigned] : cases) {
        INFO(integer);

        jit.SetRegister(1, integer);
        jit.SetPC(0);

        env.ticks_left = 3;
        jit.Run();

        REQUIRE(jit.GetVector(0) == Vector{from_signed, 0});
        REQUIRE(jit.GetVector(2) == Vector{from_unsigned, 0});
    }
}

TEST_CASE("A64: Half precision from and to integers", "[a64]") {
    A64TestEnv env;
    A64::Jit jit{A64::UserConfig{&env}};

    env.code_mem.emplace_back(0x1ee20020);  // SCVTF H0, W1
    env.code_mem.emplace_back(0x1ef80002);  // FCVTZS W2, H0
    env.code_mem.emplace_back(0x1ee02008);  // FCMP H0, #0.0
    env.code_mem.emplace_back(0x14000000);  // B .

    //                      W1          H0      W2          NZCV
    const std::vector<std::array<u32, 4>> cases{
        {0x00000003, 0x4200, 0x00000003, 0x20000000},
        {0xffffffff, 0xbc00, 0xffffffff, 0x80000000},
        {0x0000ffef, 0x7bff, 0x0000ffe0, 0x20000000},  // 65519 rounds down
        {0x0000fff0, 0x7c00, 0x7fffffff, 0x20000000},  // 65520 is out of range
        {0x00000000, 0x0000, 0x00000000, 0x60000000},
    };
    for (const auto& [integer, half, converted, nzcv] : cases) {
        INFO(integer);

        jit.SetRegister(1, integer);
        jit.SetPC(0);

        env.ticks_left = 4;
        jit.Run();

        REQUIRE(jit.GetVector(0) == Vector{half, 0});
        REQUIRE(jit.GetRegister(2) == converted);
        REQUIRE((jit.GetPstate() & 0xf0000000) == nzcv);
    }
}

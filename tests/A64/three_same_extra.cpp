/* This file is part of the dynarmic project.
 * Copyright (c) 2026 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "./testenv.h"

using namespace Dynarmic;

namespace {

struct Operands {
    Vector v0;
    Vector v1;
    Vector v2;
};

struct TestCase {
    u32 instruction;  // of v0, v1 and v2
    const char* name;
    Operands operands;
    Vector expected;  // what an Apple M5 makes
    u32 fpsr;
};

constexpr Operands halfwords{{0x7fff000180008000, 0x1234ffff40007fff}, {0x8000000280007fff, 0x4321000140008000}, {0x80007fff80007fff, 0x7fffc00080000001}};
constexpr Operands words{{0x8000000080000000, 0x000000017fffffff}, {0x7fffffff80000000, 0x1234567840000000}, {0x8000000080000000, 0x7fffffff80000001}};
constexpr Operands half_precision{{0x3c00420000008000, 0x7bff000140003800}, {0x7c003e003c00c000, 0x03ff7bff4200bc00}, {0x7c01380040003c00, 0x000100003c004500}};
constexpr Operands infinity{{0x3c003c003c003c00, 0x7c017c017c017c01}, {0x4000400040004000, 0x7c017c017c017c01}, {0x000000007c003c00, 0x0000000000000000}};
constexpr Operands single_precision{{0x3f80000040000000, 0x7f7fffff00000000}, {0x7f800000c0400000, 0x40000000bf800000}, {0x3f0000007fc00000, 0x4000000040400000}};
constexpr Operands double_precision{{0x3ff0000000000000, 0x4000000000000000}, {0xc008000000000000, 0x3fe0000000000000}, {0x4014000000000000, 0xbff8000000000000}};

// The other exceptions are those of the host
constexpr u32 qc_and_ioc = 1 << 27 | 1;

const std::vector test_cases{
    TestCase{0x6e428420, "SQRDMLAH V0.8H, V1.8H, V2.8H", halfwords, {0x7fff00030000fffe, 0x5554ffff00007ffe}, 0x8000000},
    TestCase{0x2e428420, "SQRDMLAH V0.4H, V1.4H, V2.4H", halfwords, {0x7fff00030000fffe, 0x0000000000000000}, 0x8000000},
    TestCase{0x6e428c20, "SQRDMLSH V0.8H, V1.8H, V2.8H", halfwords, {0xffffffff80008000, 0xcf1400007fff7fff}, 0x8000000},
    TestCase{0x6f52d820, "SQRDMLAH V0.8H, V1.8H, V2.H[5]", halfwords, {0x7fffffff00008000, 0xcf13fffe00007fff}, 0x8000000},
    TestCase{0x7e428c20, "SQRDMLSH H0, H1, H2", halfwords, {0x0000000000008000, 0x0000000000000000}, 0x8000000},
    TestCase{0x7f72d820, "SQRDMLAH H0, H1, V2.H[7]", halfwords, {0x000000000000fffe, 0x0000000000000000}, 0x0},
    TestCase{0x6e828420, "SQRDMLAH V0.4S, V1.4S, V2.4S", words, {0x8000000000000000, 0x1234567940000000}, 0x8000000},
    TestCase{0x6e828c20, "SQRDMLSH V0.4S, V1.4S, V2.4S", words, {0xffffffff80000000, 0xedcba9897fffffff}, 0x8000000},
    TestCase{0x2fa2f820, "SQRDMLSH V0.2S, V1.2S, V2.S[3]", words, {0x80000000ffffffff, 0x0000000000000000}, 0x8000000},
    TestCase{0x7e828420, "SQRDMLAH S0, S1, S2", words, {0x0000000000000000, 0x0000000000000000}, 0x0},
    TestCase{0x7fa2f020, "SQRDMLSH S0, S1, V2.S[1]", words, {0x0000000080000000, 0x0000000000000000}, 0x8000000},
    TestCase{0x6e42c420, "FCMLA V0.8H, V1.8H, V2.8H, #0", half_precision, {0x7e014380c400c000, 0x7bff00013c00c480}, 0x11},
    TestCase{0x2e42cc20, "FCMLA V0.4H, V1.4H, V2.4H, #90", half_precision, {0x7c00fe013c00c000, 0x0000000000000000}, 0x1},
    TestCase{0x6f425820, "FCMLA V0.8H, V1.8H, V2.H[2], #180", half_precision, {0xb800c48040004900, 0x0000fc0042004580}, 0x14},
    TestCase{0x2f427020, "FCMLA V0.4H, V1.4H, V2.H[0], #270", infinity, {0xbc007c00bc007c00, 0x0000000000000000}, 0x0},
    TestCase{0x6e42f420, "FCADD V0.8H, V1.8H, V2.8H, #270", half_precision, {0x7c007e0100000000, 0x03ff7bffc0000000}, 0x11},
    TestCase{0x6e82dc20, "FCMLA V0.4S, V1.4S, V2.4S, #270", single_precision, {0xffc000007f800000, 0x7f7fffff40800000}, 0x10},
    TestCase{0x6f823020, "FCMLA V0.4S, V1.4S, V2.S[0], #90", single_precision, {0x7fc00000ff800000, 0x7fc00000bf800000}, 0x0},
    TestCase{0x2e82e420, "FCADD V0.2S, V1.2S, V2.2S, #90", single_precision, {0x7fc00000c0600000, 0x0000000000000000}, 0x0},
    TestCase{0x6ec2d420, "FCMLA V0.2D, V1.2D, V2.2D, #180", double_precision, {0x4030000000000000, 0xc004000000000000}, 0x0},
    TestCase{0x6ec2f420, "FCADD V0.2D, V1.2D, V2.2D, #270", double_precision, {0xc012000000000000, 0xc012000000000000}, 0x0},
};

}  // namespace

TEST_CASE("A64: SQRDMLAH, SQRDMLSH, FCMLA and FCADD", "[a64]") {
    A64TestEnv env;
    A64::Jit jit{A64::UserConfig{&env}};

    for (const auto& test_case : test_cases) {
        INFO(test_case.name);
        env.code_mem_start_address = env.code_mem_start_address + env.code_mem.size() * 4;
        env.code_mem = {test_case.instruction, 0x14000000};  // B .

        jit.SetVector(0, test_case.operands.v0);
        jit.SetVector(1, test_case.operands.v1);
        jit.SetVector(2, test_case.operands.v2);
        jit.SetFpsr(0);
        jit.SetPC(env.code_mem_start_address);

        env.ticks_left = 2;
        jit.Run();

        REQUIRE(jit.GetVector(0) == test_case.expected);
        REQUIRE((jit.GetFpsr() & qc_and_ioc) == (test_case.fpsr & qc_and_ioc));
    }
}

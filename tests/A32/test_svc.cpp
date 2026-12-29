/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <optional>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "./testenv.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

class ArmSvcTestEnv : public ArmTestEnv {
public:
    std::optional<u32> svc_called = std::nullopt;
    void CallSVC(u32 swi) override {
        svc_called = swi;
    }

    bool MemoryWriteExclusive32(u32 vaddr, std::uint32_t value, std::uint32_t) override {
        MemoryWrite32(vaddr, value);
        return true;
    }
};

TEST_CASE("arm: svc", "[arm][A32]") {
    ArmSvcTestEnv test_env;
    A32::Jit jit{A32::UserConfig{&test_env}};
    test_env.code_mem = {
        0xef0001ee,  // svc #0x1ee
        0xe30a0071,  // mov r0, #41073
        0xeafffffe,  // b +#0
    };

    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 3;
    jit.Run();

    REQUIRE(test_env.svc_called == 0x1ee);
    REQUIRE(jit.Regs()[15] == 0x00000008);
    REQUIRE(jit.Regs()[0] == 41073);
}

TEST_CASE("arm: svc ends an exclusive access", "[arm][A32]") {
    ArmSvcTestEnv test_env;
    ExclusiveMonitor monitor{1};
    A32::UserConfig conf{&test_env};
    conf.global_monitor = &monitor;
    A32::Jit jit{conf};

    const bool with_svc = GENERATE(false, true);
    test_env.code_mem = {
        0xe3a01a01,                          // mov r1, #0x1000
        0xe1912f9f,                          // ldrex r2, [r1]
        with_svc ? 0xef000001 : 0xe320f000,  // svc #1 or nop
        0xe1813f92,                          // strex r3, r2, [r1]
        0xeafffffe,                          // b +#0
    };

    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 5;
    jit.Run();

    REQUIRE(test_env.svc_called.has_value() == with_svc);
    REQUIRE(jit.Regs()[3] == (with_svc ? 1 : 0));
}

/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "./testenv.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

class SvcTestEnv final : public A64TestEnv {
public:
    size_t svc_calls = 0;

    void CallSVC(u32) override {
        svc_calls++;
    }
};

}  // namespace

TEST_CASE("A64: SVC ends an exclusive access", "[a64]") {
    SvcTestEnv env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig conf{&env};
    conf.global_monitor = &monitor;
    A64::Jit jit{conf};

    const bool with_svc = GENERATE(false, true);
    env.code_mem = {
        0xd2820001,                          // MOV X1, #0x1000
        0xc85f7c22,                          // LDXR X2, [X1]
        with_svc ? 0xd4000021 : 0xd503201f,  // SVC #1 or NOP
        0xc8037c22,                          // STXR W3, X2, [X1]
        0x14000000,                          // B .
    };

    env.ticks_left = 5;
    jit.Run();

    REQUIRE(env.svc_calls == (with_svc ? 1 : 0));
    REQUIRE(jit.GetRegister(3) == (with_svc ? 1 : 0));
}

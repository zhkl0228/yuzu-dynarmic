/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <functional>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <oaknut/oaknut.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;
using namespace oaknut::util;

namespace {

constexpr u64 stack = 0x5000;
constexpr u64 not_mapped = 0x9000;
constexpr size_t table_size = size_t(1) << (24 - 12);

using Page = std::array<u64, 512>;

/// The first table is for the reads, the second one for the writes
struct StackEnv final : A64TestEnv {
    std::vector<void*> page_tables = std::vector<void*>(2 * table_size);
    alignas(4096) std::array<Page, 2> pages{};
    Page other_page{};
    std::function<void()> callback = [] {};

    StackEnv() {
        Map(stack, pages[0].data(), pages[0].data());
        Map(stack + 0x1000, pages[1].data(), pages[1].data());
    }

    void Map(u64 address, void* for_reads, void* for_writes) {
        page_tables[address >> 12] = for_reads;
        page_tables[table_size + (address >> 12)] = for_writes;
    }

    A64::UserConfig Config() {
        A64::UserConfig conf{this};
        conf.page_table = page_tables.data();
        conf.page_table_address_space_bits = 24;
        conf.separate_page_table_for_writes = true;
        conf.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
        conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
        return conf;
    }

    void Run(A64::Jit& jit) {
        jit.SetPC(0);
        ticks_left = code_mem.size();
        jit.Run();
    }

    std::uint64_t MemoryRead64(u64 vaddr) override {
        callback();
        return A64TestEnv::MemoryRead64(vaddr);
    }
    void MemoryWrite64(u64 vaddr, std::uint64_t value) override {
        callback();
        A64TestEnv::MemoryWrite64(vaddr, value);
    }
    void CallSVC(std::uint32_t) override {
        callback();
    }
};

}  // namespace

TEST_CASE("A64: The page of the stack changes in a callback", "[a64]") {
    const bool by_call = GENERATE(true, false);
    CAPTURE(by_call);

    StackEnv env;
    A64::Jit jit{env.Config()};
    oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
    code.STR(X0, SP, 8);
    if (by_call) {
        code.SVC(0);
    } else {
        code.LDR(X3, X2);
    }
    code.STR(X1, SP, 8);
    code.LDR(X4, SP, 16);
    code.dw(0x1400'0000);  // B .

    env.callback = [&] { env.Map(stack, env.other_page.data(), env.other_page.data()); };
    env.pages[0][2] = 111;
    env.other_page[2] = 222;
    jit.SetRegister(0, 1);
    jit.SetRegister(1, 2);
    jit.SetRegister(2, not_mapped);
    jit.SetSP(stack);

    env.Run(jit);

    REQUIRE(env.pages[0][1] == 1);
    REQUIRE(env.other_page[1] == 2);
    REQUIRE(jit.GetRegister(4) == 222);
}

TEST_CASE("A64: The page of the stack changes between two runs", "[a64]") {
    StackEnv env;
    A64::Jit jit{env.Config()};
    oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
    code.STP(X0, X1, SP, 32);
    code.dw(0x1400'0000);  // B .

    jit.SetRegister(0, 1);
    jit.SetRegister(1, 2);
    jit.SetSP(stack);
    env.Run(jit);
    REQUIRE((env.pages[0][4] == 1 && env.pages[0][5] == 2));

    env.Map(stack, env.other_page.data(), env.other_page.data());
    env.pages[0].fill(0);
    env.Run(jit);
    REQUIRE((env.other_page[4] == 1 && env.other_page[5] == 2));
    REQUIRE(env.pages[0] == Page{});

    // Not mapped any more: this goes to the callbacks
    env.Map(stack, nullptr, nullptr);
    env.other_page.fill(0);
    env.Run(jit);
    REQUIRE(env.other_page == Page{});
    REQUIRE((env.A64TestEnv::MemoryRead64(stack + 32) == 1 && env.A64TestEnv::MemoryRead64(stack + 40) == 2));
}

TEST_CASE("A64: The writes to the stack go to the callbacks", "[a64]") {
    StackEnv env;
    A64::Jit jit{env.Config()};
    oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
    code.LDR(X3, SP, 24);
    code.STR(X0, SP, 24);
    code.LDR(X4, SP, 24);
    code.STR(X0, SP, X5);
    code.LDR(X6, SP, X5);
    code.dw(0x1400'0000);  // B .

    env.Map(stack, env.pages[0].data(), nullptr);
    env.pages[0][3] = 333;
    int callbacks = 0;
    env.callback = [&] { callbacks++; };
    jit.SetRegister(0, 7);
    jit.SetRegister(5, 0x1000);
    jit.SetSP(stack);

    env.Run(jit);

    REQUIRE(jit.GetRegister(3) == 333);
    REQUIRE(jit.GetRegister(4) == 333);
    REQUIRE(env.A64TestEnv::MemoryRead64(stack + 24) == 7);
    REQUIRE(callbacks == 1);
    REQUIRE(jit.GetRegister(6) == 7);
    REQUIRE(env.pages[1][0] == 7);
}

TEST_CASE("A64: The pages of the stack are not next to each other in the host", "[a64]") {
    StackEnv env;
    A64::Jit jit{env.Config()};
    oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
    code.STP(X0, X1, SP, -16);
    code.STP(X0, X1, SP);
    code.STP(X0, X1, SP, -8);  // on both pages
    code.LDP(X2, X3, SP, -8);
    code.dw(0x1400'0000);  // B .

    env.Map(stack + 0x1000, env.other_page.data(), env.other_page.data());
    jit.SetRegister(0, 1);
    jit.SetRegister(1, 2);
    jit.SetSP(stack + 0x1000);

    env.Run(jit);

    REQUIRE((env.pages[0][510] == 1 && env.pages[0][511] == 1));
    REQUIRE((env.other_page[0] == 2 && env.other_page[1] == 2));
    REQUIRE(env.pages[1] == Page{});
    REQUIRE((jit.GetRegister(2) == 1 && jit.GetRegister(3) == 2));
}

TEST_CASE("A64: MSR NZCV takes the flags only", "[a64]") {
    StackEnv env;
    A64::Jit jit{env.Config()};
    oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
    code.MSR(oaknut::SystemReg::NZCV, X0);
    code.MRS(X1, oaknut::SystemReg::NZCV);
    code.dw(0x1400'0000);  // B .

    jit.SetRegister(0, 0x1234'5678'9F4E'8618);
    env.Run(jit);

    REQUIRE(jit.GetRegister(1) == 0x9000'0000);
    REQUIRE(jit.GetPstate() == 0x9000'0000);
}

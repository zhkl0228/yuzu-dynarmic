/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace {

constexpr u64 tag = 0xb400000000000000;
constexpr u64 mapped = 0x5010;

struct TaggedEnv {
    A64TestEnv env;
    Dynarmic::ExclusiveMonitor monitor{1};
    std::vector<void*> page_table = std::vector<void*>(size_t(1) << (24 - 12));
    alignas(8) std::array<u8, 4096> page{};

    std::unique_ptr<Dynarmic::A64::Jit> Make(bool ignore_top_byte) {
        Dynarmic::A64::UserConfig conf{&env};
        conf.global_monitor = &monitor;
        conf.page_table = page_table.data();
        conf.page_table_address_space_bits = 24;
        conf.silently_mirror_page_table = false;
        conf.ignore_top_byte = ignore_top_byte;
        page_table[mapped >> 12] = page.data();
        return std::make_unique<Dynarmic::A64::Jit>(conf);
    }
};

}  // namespace

TEST_CASE("A64: the page table is looked up without the top byte with ignore_top_byte", "[a64]") {
    for (const bool ignore : {false, true}) {
        TaggedEnv test;
        auto jit = test.Make(ignore);
        test.env.code_mem.emplace_back(0xf9000001);  // STR X1, [X0]
        test.env.code_mem.emplace_back(0xf9400002);  // LDR X2, [X0]
        test.env.code_mem.emplace_back(0x14000000);  // B .

        jit->SetPC(0);
        jit->SetRegister(0, tag | mapped);
        jit->SetRegister(1, 0x1122334455667788);
        test.env.ticks_left = 3;
        jit->Run();

        REQUIRE(jit->GetRegister(2) == 0x1122334455667788);
        REQUIRE(jit->GetRegister(0) == (tag | mapped));
        REQUIRE(test.page[mapped & 0xfff] == (ignore ? 0x88 : 0));
        REQUIRE(test.env.modified_memory.empty() == ignore);
    }
}

TEST_CASE("A64: the bits below the top byte still count with ignore_top_byte", "[a64]") {
    TaggedEnv test;
    auto jit = test.Make(true);
    test.env.code_mem.emplace_back(0x39000001);  // STRB W1, [X0]
    test.env.code_mem.emplace_back(0x14000000);  // B .

    for (const u64 bit : {24, 36, 47, 55}) {
        const u64 address = tag | u64(1) << bit | mapped;
        test.env.modified_memory.clear();
        jit->SetPC(0);
        jit->SetRegister(0, address);
        jit->SetRegister(1, 0x5a);
        test.env.ticks_left = 2;
        jit->Run();

        REQUIRE(test.env.modified_memory == std::map<u64, u8>{{address, 0x5a}});
        REQUIRE(test.page[mapped & 0xfff] == 0);
    }
}

TEST_CASE("A64: the exclusive monitor ignores the top byte with ignore_top_byte", "[a64]") {
    for (const bool ignore : {false, true}) {
        TaggedEnv test;
        auto jit = test.Make(ignore);
        test.env.code_mem.emplace_back(0xc85f7c03);  // LDXR X3, [X0]
        test.env.code_mem.emplace_back(0xc8057c22);  // STXR W5, X2, [X1]
        test.env.code_mem.emplace_back(0x14000000);  // B .

        jit->SetPC(0);
        jit->SetRegister(0, tag | mapped);
        jit->SetRegister(1, mapped);
        jit->SetRegister(5, 7);
        test.env.ticks_left = 3;
        jit->Run();

        REQUIRE(jit->GetRegister(5) == (ignore ? 0 : 1));
    }
}

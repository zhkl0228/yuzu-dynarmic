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

using namespace Dynarmic;

namespace {

constexpr u64 mapped = 0x5000;
constexpr u64 mapped_for_reads = 0x6000;
constexpr u64 not_mapped = 0x7000;
constexpr size_t table_size = size_t(1) << (24 - 12);

/// Every byte of memory is the low byte of its address, in the pages of the table as in those of the callbacks.
struct ExclusiveEnv {
    A64TestEnv env;
    ExclusiveMonitor monitor;
    std::vector<void*> page_table = std::vector<void*>(2 * table_size);
    alignas(16) std::array<u8, 4096> page{};
    std::vector<std::unique_ptr<A64::Jit>> jits;

    explicit ExclusiveEnv(size_t processor_count = 1)
            : monitor{processor_count} {
        for (size_t i = 0; i < page.size(); i++) {
            page[i] = static_cast<u8>(i);
        }
        page_table[mapped >> 12] = page.data();
        page_table[table_size + (mapped >> 12)] = page.data();
        page_table[mapped_for_reads >> 12] = page.data();
        for (size_t i = 0; i < processor_count; i++) {
            A64::UserConfig conf{&env};
            conf.processor_id = i;
            conf.global_monitor = &monitor;
            conf.page_table = page_table.data();
            conf.separate_page_table_for_writes = true;
            conf.page_table_address_space_bits = 24;
            conf.silently_mirror_page_table = false;
            conf.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
            conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
            jits.push_back(std::make_unique<A64::Jit>(conf));
        }
    }

    void Run(std::vector<u32> code, size_t processor = 0) {
        env.ticks_left = code.size() + 1;
        env.code_mem = std::move(code);
        env.code_mem.emplace_back(0x14000000);  // B .
        for (auto& jit : jits) {
            jit->ClearCache();
        }
        jits[processor]->SetPC(0);
        jits[processor]->Run();
    }

    u64 Get(int reg, size_t processor = 0) { return jits[processor]->GetRegister(reg); }

    void Set(int reg, u64 value) {
        for (auto& jit : jits) {
            jit->SetRegister(reg, value);
        }
    }

    u8 Read(u64 address) {
        const auto written = env.modified_memory.find(address);
        return written != env.modified_memory.end() ? written->second : page[address & 0xfff];
    }

    bool IsUnchanged() {
        for (size_t i = 0; i < page.size(); i++) {
            if (page[i] != static_cast<u8>(i)) {
                return false;
            }
        }
        return env.modified_memory.empty();
    }
};

constexpr u64 first_value = 0x1122334455667788, second_value = 0x99aabbccddeeff01;
constexpr u32 LDXR_X3_X0 = 0xc85f7c03, STXR_W5_X2_X0 = 0xc8057c02, STXR_W5_X2_X1 = 0xc8057c22, STXR_W7_X2_X0 = 0xc8077c02, CLREX = 0xd5033f5f;

}  // namespace

TEST_CASE("A64: Exclusive accesses of all sizes with a page table", "[a64]") {
    for (const u64 base : {mapped, mapped_for_reads, not_mapped}) {
        for (const size_t size : {1, 2, 4, 8, 16}) {
            for (const u32 ordered : {0u, 0x8000u}) {
                CAPTURE(base, size, ordered);
                ExclusiveEnv test;
                const u64 address = base + 0x230;
                const u32 sf = size == 16 ? 0xc0000000 : size == 8 ? 0xc0000000 : size == 4 ? 0x80000000 : size == 2 ? 0x40000000 : 0;
                const u32 load = size == 16 ? 0x087f1003 : 0x085f7c03;         // LDXP X3, X4, [X0] or LDXR X3, [X0]
                const u32 store = size == 16 ? 0x08251802 : 0x08057c02;        // STXP W5, X2, X6, [X0] or STXR W5, X2, [X0]
                const u32 store_again = size == 16 ? 0x08271806 : 0x08077c06;  // with X6 and W7
                test.Set(0, address);
                test.Set(2, first_value);
                test.Set(3, ~u64(0));
                test.Set(5, 5);
                test.Set(6, second_value);
                test.Set(7, 7);
                test.Run({sf | ordered | load, sf | ordered | store, sf | ordered | store_again});

                u64 low = 0x3736353433323130, high = 0x3f3e3d3c3b3a3938;
                if (size < 8) {
                    low &= (u64(1) << size * 8) - 1;
                }
                REQUIRE(test.Get(3) == low);
                if (size == 16) {
                    REQUIRE(test.Get(4) == high);
                }
                REQUIRE(test.Get(5) == 0);
                REQUIRE(test.Get(7) == 1);
                for (size_t i = 0; i < 16; i++) {
                    const u8 written = static_cast<u8>((i < 8 ? first_value : second_value) >> (i % 8 * 8));
                    REQUIRE(test.Read(address + i) == (i < size ? written : 0x30 + i));
                }
                REQUIRE(test.Read(address - 1) == 0x2f);
                REQUIRE(test.env.modified_memory.size() == (base == mapped ? 0 : size));
            }
        }
    }
}

TEST_CASE("A64: An exclusive store fails without a reservation of its address", "[a64]") {
    for (const u64 base : {mapped, mapped_for_reads, not_mapped}) {
        CAPTURE(base);
        ExclusiveEnv test;
        test.Set(0, base);
        test.Set(1, base + 8);
        test.Set(2, first_value);

        test.Run({STXR_W5_X2_X1});  // nothing loaded yet
        REQUIRE(test.Get(5) == 1);
        test.Run({LDXR_X3_X0, STXR_W5_X2_X1, STXR_W7_X2_X0});  // another address, after which there is no reservation left
        REQUIRE(test.Get(5) == 1);
        REQUIRE(test.Get(7) == 1);
        test.Run({LDXR_X3_X0, CLREX, STXR_W7_X2_X0});
        REQUIRE(test.Get(7) == 1);

        test.Run({LDXR_X3_X0});
        test.jits[0]->ClearExclusiveState();
        test.Run({STXR_W7_X2_X0});
        REQUIRE(test.Get(7) == 1);
        test.Run({LDXR_X3_X0});
        test.monitor.ClearProcessor(0);
        test.Run({STXR_W7_X2_X0});
        REQUIRE(test.Get(7) == 1);
        REQUIRE(test.IsUnchanged());

        test.Run({LDXR_X3_X0});
        test.Run({STXR_W7_X2_X0});
        REQUIRE(test.Get(7) == 0);
        REQUIRE(test.Read(base) == 0x88);
    }
}

TEST_CASE("A64: An exclusive store fails when the memory has changed", "[a64]") {
    struct Access {
        u32 load, store;  // from [X0] to X3 (and X4), and of X2 (and X6) with W5
        u64 mask;
    };
    constexpr std::array<Access, 5> accesses{{
        {0x085f7c03, 0x08057c02, 0xff},
        {0x485f7c03, 0x48057c02, 0xffff},
        {0x885f7c03, 0x88057c02, 0xffffffff},
        {0xc85f7c03, 0xc8057c02, ~u64(0)},
        {0xc87f1003, 0xc8251802, ~u64(0)},
    }};
    constexpr u32 STR_X8_X0 = 0xf9000008, STR_X8_X0_8 = 0xf9000408, STR_X3_X0 = 0xf9000003;
    constexpr u64 before = 0x0706050403020100, after = 0x0f0e0d0c0b0a0908;

    for (const auto& access : accesses) {
        CAPTURE(access.load);
        ExclusiveEnv test;
        test.Set(0, mapped);
        test.Set(2, first_value);
        test.Set(6, second_value);

        test.Set(8, ~before);
        test.Run({access.load, STR_X8_X0, access.store});
        REQUIRE(test.Get(5) == 1);
        REQUIRE(test.Read(mapped) == 0xff);

        // Only what the exclusive load read counts
        test.Run({access.load});
        test.Set(8, (~before & access.mask) | (before & ~access.mask));
        test.Run({STR_X8_X0, access.store});
        REQUIRE(test.Get(5) == 0);
        REQUIRE(test.Read(mapped) == 0x88);

        test.Run({access.load});
        test.Set(8, ~after);
        test.Run({STR_X8_X0_8, access.store});
        REQUIRE(test.Get(5) == (access.load == 0xc87f1003 ? 1 : 0));

        // The value that was there is no change
        test.Run({LDXR_X3_X0, STR_X3_X0, STXR_W5_X2_X0});
        REQUIRE(test.Get(5) == 0);
        REQUIRE(test.env.modified_memory.empty());
    }
}

TEST_CASE("A64: An exclusive store reads as well", "[a64]") {
    ExclusiveEnv test;
    test.page_table[mapped >> 12] = nullptr;  // the reads go by the callbacks, the writes do not
    test.Set(0, mapped);
    test.Set(2, first_value);
    test.Run({LDXR_X3_X0, STXR_W5_X2_X0});
    REQUIRE(test.Get(5) == 0);
    REQUIRE(test.env.modified_memory.size() == 8);
}

TEST_CASE("A64: An exclusive store ends the reservation of another processor", "[a64]") {
    for (const u64 base : {mapped, not_mapped}) {
        CAPTURE(base);
        ExclusiveEnv test{2};
        test.Set(0, base);
        test.Set(2, first_value);

        test.Run({LDXR_X3_X0}, 0);
        test.Run({LDXR_X3_X0, STXR_W7_X2_X0}, 1);
        REQUIRE(test.Get(7, 1) == 0);
        test.Run({STXR_W7_X2_X0}, 0);
        REQUIRE(test.Get(7, 0) == 1);
    }
}

/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

struct ExclusiveEnv final : ArmTestEnv {
    bool MemoryWriteExclusive8(u32 vaddr, std::uint8_t value, std::uint8_t) override {
        MemoryWrite8(vaddr, value);
        return true;
    }
    bool MemoryWriteExclusive16(u32 vaddr, std::uint16_t value, std::uint16_t) override {
        MemoryWrite16(vaddr, value);
        return true;
    }
    bool MemoryWriteExclusive32(u32 vaddr, std::uint32_t value, std::uint32_t) override {
        MemoryWrite32(vaddr, value);
        return true;
    }
    bool MemoryWriteExclusive64(u32 vaddr, std::uint64_t value, std::uint64_t) override {
        MemoryWrite64(vaddr, value);
        return true;
    }
};

}  // namespace

TEST_CASE("arm: Exclusive accesses of all sizes with a page table", "[arm][A32]") {
    constexpr u32 mapped = 0xfffff000, mapped_for_reads = 0x6000, not_mapped = 0x7000;
    constexpr size_t table_size = A32::UserConfig::NUM_PAGE_TABLE_ENTRIES;
    struct Access {
        size_t size;
        u32 load, store, store_again;
    };
    constexpr std::array<Access, 4> accesses{{
        {1, 0xe1d06f9f, 0xe1c05f92, 0xe1c07f93},  // LDREXB R6, [R0]; STREXB R5, R2, [R0]; STREXB R7, R3, [R0]
        {2, 0xe1f06f9f, 0xe1e05f92, 0xe1e07f93},
        {4, 0xe1906f9f, 0xe1805f92, 0xe1807f93},
        {8, 0xe1b08f9f, 0xe1a05f92, 0xe1a07f92},  // LDREXD R8, R9, [R0]; STREXD R5, R2, R3, [R0]; STREXD R7, R2, R3, [R0]
    }};

    for (const u32 base : {mapped, mapped_for_reads, not_mapped}) {
        for (const auto& access : accesses) {
            CAPTURE(base, access.size);
            ExclusiveEnv env;
            ExclusiveMonitor monitor{1};
            alignas(8) std::array<u8, 4096> page;
            for (size_t i = 0; i < page.size(); i++) {
                page[i] = static_cast<u8>(i);
            }
            std::vector<u8*> page_table(2 * table_size);
            page_table[mapped >> 12] = page.data();
            page_table[table_size + (mapped >> 12)] = page.data();
            page_table[mapped_for_reads >> 12] = page.data();

            A32::UserConfig conf;
            conf.callbacks = &env;
            conf.processor_id = 0;
            conf.global_monitor = &monitor;
            conf.page_table = reinterpret_cast<std::array<u8*, table_size>*>(page_table.data());
            conf.separate_page_table_for_writes = true;
            conf.detect_misaligned_access_via_page_table = 16 | 32 | 64;
            conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
            A32::Jit jit{conf};

            const u32 address = base + 0x230;
            env.code_mem = {
                access.load,
                access.store,
                access.store_again,
                0xeafffffe,  // B .
                access.load,
                0xf57ff01f,  // CLREX
                access.store_again,
                0xeafffffe,  // B .
            };
            jit.Regs()[0] = address;
            jit.Regs()[2] = 0x55667788;
            jit.Regs()[3] = 0x11223344;
            jit.SetCpsr(0x000001d0);  // User-mode
            env.ticks_left = 4;
            jit.Run();

            const u32 mask = access.size < 4 ? (u32(1) << access.size * 8) - 1 : ~u32(0);
            if (access.size == 8) {
                REQUIRE(jit.Regs()[8] == 0x33323130);
                REQUIRE(jit.Regs()[9] == 0x37363534);
            } else {
                REQUIRE(jit.Regs()[6] == (0x33323130 & mask));
            }
            REQUIRE(jit.Regs()[5] == 0);
            REQUIRE(jit.Regs()[7] == 1);

            jit.Regs()[7] = 7;
            jit.Regs()[15] = 16;
            env.ticks_left = 4;
            jit.Run();
            REQUIRE(jit.Regs()[7] == 1);

            for (u32 i = 0; i < 9; i++) {
                const auto written = env.modified_memory.find(address + i);
                const u8 value = written != env.modified_memory.end() ? written->second : page[(address + i) & 0xfff];
                REQUIRE(value == (i < access.size ? static_cast<u8>(0x1122334455667788 >> i * 8) : 0x30 + i));
            }
            REQUIRE(env.modified_memory.size() == (base == mapped ? 0 : access.size));
        }
    }
}

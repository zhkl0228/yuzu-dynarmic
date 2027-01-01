/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>

#include <mcl/stdint.hpp>

namespace oaknut {
struct CodeGenerator;
struct Label;
}  // namespace oaknut

namespace Dynarmic::IR {
enum class AccType;
class Inst;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::Arm64 {

struct EmitConfig;
struct EmitContext;
enum class LinkTarget;

template<size_t bitsize>
void EmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template<size_t bitsize>
void EmitExclusiveReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template<size_t bitsize>
void EmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template<size_t bitsize>
void EmitExclusiveWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);

// The functions of the prelude for the accesses that the code of a block does not do itself, which are those on two pages and those on
// a page without an entry in the page table. They take the address in the guest in Xscratch0, and the value to write in Xscratch1 or
// Q0, and return what they have read in Xscratch0 or Q0, or whether an exclusive write has failed in Wscratch0. They keep all other
// registers but Xscratch1, Xscratch2 and the range of the stack, and trash NZCV.
// The state has to have the location of the access, and FPSR the flags of the guest. They leave the run with that location when the
// memory callback aborts.

template<size_t bitsize>
void* EmitWrappedReadMemory(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* read_memory, oaknut::Label& return_from_run_code);
template<size_t bitsize>
void* EmitWrappedWriteMemory(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* write_memory, oaknut::Label& return_from_run_code);
void* EmitWrappedExclusiveWriteMemory(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* exclusive_write_memory, oaknut::Label& return_from_run_code);

}  // namespace Dynarmic::Backend::Arm64

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <initializer_list>
#include <string>

#include <fmt/format.h>
#include <mcl/assert.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/ir/type.h"

namespace Dynarmic::IR {

constexpr size_t max_arg_count = 4;

/**
 * The Opcodes of our intermediate representation.
 * Type signatures for each opcode can be found in opcodes.inc
 */
enum class Opcode {
#define OPCODE(name, type, ...) name,
#define A32OPC(name, type, ...) A32##name,
#define A64OPC(name, type, ...) A64##name,
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    NUM_OPCODE
};

constexpr size_t OpcodeCount = static_cast<size_t>(Opcode::NUM_OPCODE);

/// The types of an opcode. The passes and the backends ask for them all the time, so they are inline.
struct OpcodeSignature {
    Type type;
    size_t num_args;
    std::array<Type, max_arg_count> arg_types;

    constexpr OpcodeSignature(Type type, std::initializer_list<Type> args)
            : type{type}, num_args{args.size()}, arg_types{} {
        size_t i = 0;
        for (Type arg : args) {
            arg_types[i++] = arg;
        }
    }
};

namespace OpcodeInfo {

constexpr Type Void = Type::Void;
constexpr Type A32Reg = Type::A32Reg;
constexpr Type A32ExtReg = Type::A32ExtReg;
constexpr Type A64Reg = Type::A64Reg;
constexpr Type A64Vec = Type::A64Vec;
constexpr Type Opaque = Type::Opaque;
constexpr Type U1 = Type::U1;
constexpr Type U8 = Type::U8;
constexpr Type U16 = Type::U16;
constexpr Type U32 = Type::U32;
constexpr Type U64 = Type::U64;
constexpr Type U128 = Type::U128;
constexpr Type CoprocInfo = Type::CoprocInfo;
constexpr Type NZCV = Type::NZCVFlags;
constexpr Type Cond = Type::Cond;
constexpr Type Table = Type::Table;
constexpr Type AccType = Type::AccType;

inline constexpr std::array opcode_signatures{
#define OPCODE(name, type, ...) OpcodeSignature{type, {__VA_ARGS__}},
#define A32OPC(name, type, ...) OpcodeSignature{type, {__VA_ARGS__}},
#define A64OPC(name, type, ...) OpcodeSignature{type, {__VA_ARGS__}},
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
};

static_assert(opcode_signatures.size() == OpcodeCount);

}  // namespace OpcodeInfo

inline const OpcodeSignature& GetSignatureOf(Opcode op) {
    const size_t index = static_cast<size_t>(op);
    DEBUG_ASSERT(index < OpcodeCount);
    return OpcodeInfo::opcode_signatures[index];
}

/// Get return type of an opcode
inline Type GetTypeOf(Opcode op) {
    return GetSignatureOf(op).type;
}

/// Get the number of arguments an opcode accepts
inline size_t GetNumArgsOf(Opcode op) {
    return GetSignatureOf(op).num_args;
}

/// Get the required type of an argument of an opcode
inline Type GetArgTypeOf(Opcode op, size_t arg_index) {
    DEBUG_ASSERT(arg_index < GetNumArgsOf(op));
    return GetSignatureOf(op).arg_types[arg_index];
}

/// Get the name of an opcode.
std::string GetNameOf(Opcode op);

}  // namespace Dynarmic::IR

template<>
struct fmt::formatter<Dynarmic::IR::Opcode> : fmt::formatter<std::string> {
    template<typename FormatContext>
    auto format(Dynarmic::IR::Opcode op, FormatContext& ctx) const {
        return formatter<std::string>::format(Dynarmic::IR::GetNameOf(op), ctx);
    }
};

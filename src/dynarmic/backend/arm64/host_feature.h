/* This file is part of the dynarmic project.
 * Copyright (c) 2026 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

namespace Dynarmic::Backend::Arm64 {

/// Instructions that ARMv8.0 leaves to the CPU: the Cortex-A72 of a Raspberry Pi 4 has none of these.
enum class HostFeature {
    AES,
    FP16,
    PMULL,
    SHA1,
    SHA256,
};

bool HasHostFeature(HostFeature feature);

}  // namespace Dynarmic::Backend::Arm64

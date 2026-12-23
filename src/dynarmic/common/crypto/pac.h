/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

namespace Dynarmic::Common::Crypto::PAC {

/// The ComputePAC function of the ARM pseudocode, the QARMA based cipher of the architected pointer authentication:
/// data under the 128-bit key key0:key1, tweaked by modifier.
u64 ComputePAC(u64 data, u64 modifier, u64 key0, u64 key1);

}  // namespace Dynarmic::Common::Crypto::PAC

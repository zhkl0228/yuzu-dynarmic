/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

namespace Dynarmic {

/// Whether the calling thread translates code in a run of a Jit.
///
/// A handler of failed assertions, or a MemoryReadCode, may throw an exception then: Run or Step throws it, and the Jit can run again.
/// At any other time the exception would have to pass translated code, which is not possible.
bool IsTranslating();

}  // namespace Dynarmic

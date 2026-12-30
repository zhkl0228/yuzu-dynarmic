/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <exception>
#include <utility>

#include <mcl/stdint.hpp>

#include "dynarmic/common/atomic.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic::Backend {

/// Sets what IsTranslating returns, until it goes out of scope.
class TranslationScope final {
public:
    explicit TranslationScope(bool translating);
    ~TranslationScope();

    TranslationScope(const TranslationScope&) = delete;
    TranslationScope& operator=(const TranslationScope&) = delete;

private:
    const bool previous;
};

/// The exception that has ended a translation which translated code has asked for. It cannot pass that code: the run returns first.
class TranslationFailure final {
public:
    /// @returns the code, or null after an exception
    template<typename Function>
    auto Catch(Function get_code) noexcept -> decltype(get_code()) {
        try {
            return get_code();
        } catch (...) {
            exception = std::current_exception();
            return nullptr;
        }
    }

    /// Throws the exception that Catch has caught, if any. Called when the run has returned.
    /// @param hr why the run has halted, which then is left for the next run
    void Rethrow(HaltReason hr, volatile u32* halt_reason) {
        if (exception) {
            Atomic::Or(halt_reason, static_cast<u32>(hr));
            std::rethrow_exception(std::exchange(exception, nullptr));
        }
    }

private:
    std::exception_ptr exception;
};

}  // namespace Dynarmic::Backend

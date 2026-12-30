/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/translation.h"

#include "dynarmic/interface/translation.h"

namespace Dynarmic {

static thread_local bool translating = false;

bool IsTranslating() {
    return translating;
}

namespace Backend {

TranslationScope::TranslationScope(bool value)
        : previous(std::exchange(translating, value)) {}

TranslationScope::~TranslationScope() {
    translating = previous;
}

}  // namespace Backend
}  // namespace Dynarmic

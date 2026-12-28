/* This file is part of the dynarmic project.
 * Copyright (c) 2026 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/host_feature.h"

#include <mcl/assert.hpp>
#include <oaknut/feature_detection/feature_detection.hpp>

namespace Dynarmic::Backend::Arm64 {

bool HasHostFeature(HostFeature feature) {
    static const oaknut::CpuFeatures features = oaknut::detect_features();

    switch (feature) {
    case HostFeature::AES:
        return features.has(oaknut::CpuFeature::AES);
    case HostFeature::FP16:
        return features.has(oaknut::CpuFeature::FP16);
    case HostFeature::PMULL:
        return features.has(oaknut::CpuFeature::PMULL);
    case HostFeature::SHA1:
        return features.has(oaknut::CpuFeature::SHA1);
    case HostFeature::SHA256:
        return features.has(oaknut::CpuFeature::SHA256);
    }
    UNREACHABLE();
}

}  // namespace Dynarmic::Backend::Arm64

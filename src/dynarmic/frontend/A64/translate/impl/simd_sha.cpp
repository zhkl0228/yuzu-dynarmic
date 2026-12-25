/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"
#include "dynarmic/frontend/sha1.h"

namespace Dynarmic::A64 {

bool TranslatorVisitor::SHA1C(Vec Vm, Vec Vn, Vec Vd) {
    ir.SetQ(Vd, SHA1::HashUpdate(ir, ir.GetQ(Vd), ir.GetQ(Vn), ir.GetQ(Vm), SHA1::Choose));
    return true;
}

bool TranslatorVisitor::SHA1M(Vec Vm, Vec Vn, Vec Vd) {
    ir.SetQ(Vd, SHA1::HashUpdate(ir, ir.GetQ(Vd), ir.GetQ(Vn), ir.GetQ(Vm), SHA1::Majority));
    return true;
}

bool TranslatorVisitor::SHA1P(Vec Vm, Vec Vn, Vec Vd) {
    ir.SetQ(Vd, SHA1::HashUpdate(ir, ir.GetQ(Vd), ir.GetQ(Vn), ir.GetQ(Vm), SHA1::Parity));
    return true;
}

bool TranslatorVisitor::SHA1SU0(Vec Vm, Vec Vn, Vec Vd) {
    ir.SetQ(Vd, SHA1::ScheduleUpdate0(ir, ir.GetQ(Vd), ir.GetQ(Vn), ir.GetQ(Vm)));
    return true;
}

bool TranslatorVisitor::SHA1SU1(Vec Vn, Vec Vd) {
    ir.SetQ(Vd, SHA1::ScheduleUpdate1(ir, ir.GetQ(Vd), ir.GetQ(Vn)));
    return true;
}

bool TranslatorVisitor::SHA1H(Vec Vn, Vec Vd) {
    const IR::U128 data = ir.GetS(Vn);

    const IR::U128 result = ir.VectorOr(ir.VectorLogicalShiftLeft(32, data, 30),
                                        ir.VectorLogicalShiftRight(32, data, 2));

    ir.SetS(Vd, result);
    return true;
}

bool TranslatorVisitor::SHA256SU0(Vec Vn, Vec Vd) {
    const IR::U128 x = ir.GetQ(Vd);
    const IR::U128 y = ir.GetQ(Vn);

    const IR::U128 result = ir.SHA256MessageSchedule0(x, y);

    ir.SetQ(Vd, result);
    return true;
}

bool TranslatorVisitor::SHA256SU1(Vec Vm, Vec Vn, Vec Vd) {
    const IR::U128 x = ir.GetQ(Vd);
    const IR::U128 y = ir.GetQ(Vn);
    const IR::U128 z = ir.GetQ(Vm);

    const IR::U128 result = ir.SHA256MessageSchedule1(x, y, z);

    ir.SetQ(Vd, result);
    return true;
}

bool TranslatorVisitor::SHA256H(Vec Vm, Vec Vn, Vec Vd) {
    const IR::U128 result = ir.SHA256Hash(ir.GetQ(Vd), ir.GetQ(Vn), ir.GetQ(Vm), true);
    ir.SetQ(Vd, result);
    return true;
}

bool TranslatorVisitor::SHA256H2(Vec Vm, Vec Vn, Vec Vd) {
    const IR::U128 result = ir.SHA256Hash(ir.GetQ(Vn), ir.GetQ(Vd), ir.GetQ(Vm), false);
    ir.SetQ(Vd, result);
    return true;
}

}  // namespace Dynarmic::A64

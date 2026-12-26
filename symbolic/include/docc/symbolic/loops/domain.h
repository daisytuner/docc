#pragma once

#include "docc/symbolic/basic.h"

namespace docc {
namespace symbolic {
namespace loops {

/// A loop domain with an induction variable, initial value, condition and update.
struct Domain {
    Symbol indvar;
    Expression init;
    Condition condition;
    Expression update;
};

} // namespace loops
} // namespace symbolic
} // namespace docc

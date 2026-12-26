#pragma once

#include <symengine/basic.h>
#include <symengine/logic.h>
#include <symengine/symbol.h>

namespace docc {
namespace symbolic {

using Condition = SymEngine::RCP<const SymEngine::Boolean>;
using Expression = SymEngine::RCP<const SymEngine::Basic>;
using Symbol = SymEngine::RCP<const SymEngine::Symbol>;

} // namespace symbolic
} // namespace docc

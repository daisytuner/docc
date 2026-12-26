#include "sdfg/types/type.h"

#include "sdfg/types/scalar.h"

namespace sdfg::symbolic {

Expression size_of_type(const types::IType& type) {
    if (auto scalar = dynamic_cast<const types::Scalar*>(&type)) {
        return integer((types::bit_width(scalar->primitive_type()) + 7) / 8);
    }
    return SymEngine::make_rcp<SizeOfTypeFunction>(type);
}

} // namespace sdfg::symbolic

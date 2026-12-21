#include "docc/mlir/execution_engine.h"
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include "sdfg/structured_sdfg.h"

namespace docc {
namespace mlir {

void* ExecutionEngine::get_library_symbol(const std::string& symbol_name) {
    // Clear any previous loader error
    dlerror();

    void* symbol = dlsym(this->library_, symbol_name.c_str());

    const char* error = dlerror();
    if (error) {
        throw std::runtime_error(
            "Could not load symbol '" + symbol_name + "' from library '" + this->lib_path_.string() +
            "': " + std::string(error)
        );
    }

    return symbol;
}

ExecutionEngine::ExecutionEngine(const std::filesystem::path& lib_path, const sdfg::StructuredSDFG& sdfg)
    : lib_path_(lib_path), sdfg_(sdfg) {
    this->library_ = dlopen(this->lib_path_.c_str(), RTLD_NOW);
    if (!this->library_) {
        throw std::runtime_error("Could not open library '" + this->lib_path_.string() + "': " + dlerror());
    }
}

ExecutionEngine::ExecutionEngine(const std::string& lib_path, const sdfg::StructuredSDFG& sdfg)
    : ExecutionEngine(std::filesystem::path(lib_path), sdfg) {
}

ExecutionEngine::~ExecutionEngine() {
    dlclose(this->library_);
}

} // namespace mlir
} // namespace docc

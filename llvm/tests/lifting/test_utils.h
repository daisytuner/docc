#pragma once

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include <sdfg/builder/sdfg_builder.h>

// Utility function to parse an LLVM IR string into a Module that can be reused across tests.
inline std::unique_ptr<llvm::Module> loadModuleFromIR(const std::string &ir, llvm::LLVMContext &context) {
    // Wrap the IR string into a memory buffer that LLVM can consume.
    auto mem_buf = llvm::MemoryBuffer::getMemBuffer(ir, "<in-memory IR>", /*RequiresNullTerminator=*/false);

    llvm::SMDiagnostic err;
    // `parseIR` consumes the buffer reference and returns a Module on success.
    auto module = llvm::parseIR(mem_buf->getMemBufferRef(), err, context);

    // When parsing fails, emit the diagnostic to stderr so the failing test provides context.
    if (!module) {
        err.print("loadModuleFromIR", llvm::errs());
    }

    return module;
}

/**
 * @brief The type @p name was declared with in @p sdfg: its declaration with the stripped pointee restored.
 *
 * Lifting yields an unstructured SDFG, on which analysis::TypeAnalysis does not run; this borrows @p sdfg into a
 * builder for builder::FunctionBuilder::declared_type and hands it back.
 */
inline std::unique_ptr<sdfg::types::IType> declared_type(std::unique_ptr<sdfg::SDFG> &sdfg, const std::string &name) {
    sdfg::builder::SDFGBuilder builder(sdfg);
    auto type = builder.declared_type(name);
    sdfg = builder.move();
    return type;
}

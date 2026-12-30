#include "daisy_rtl/daisy_rtl.h"

#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/syscall.h>
#include <ucontext.h>
#elif defined(__APPLE__)
#include <pthread.h>
#endif

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Reports fatal signals with the native stack and, for code compiled with debug info (-g), the source lines
// resolved by addr2line. The signal is then passed on to the previous handler (e.g. Python's faulthandler,
// which prints the Python stack) or the default action.
//
// The Python frontends install it when they load a compiled program with DOCC_DEBUG set. The compiler driver
// and tuning harnesses report stack traces themselves.

namespace {

constexpr int kSignals[] = {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT};
constexpr int kNumSignals = sizeof(kSignals) / sizeof(kSignals[0]);
constexpr int kMaxFrames = 64;

struct sigaction previous_actions[kNumSignals];
std::atomic<bool> warmed_up{false};
// The thread reporting a crash, 0 while there is none.
std::atomic<uint64_t> reporting_thread{0};

uint64_t current_thread_id() {
#if defined(__APPLE__)
    uint64_t id = 0;
    pthread_threadid_np(nullptr, &id);
    return id;
#else
    return static_cast<uint64_t>(syscall(SYS_gettid));
#endif
}

// General protection faults (Linux only) carry no faulting address.
bool is_general_protection_fault(const siginfo_t* info) {
#ifdef SI_KERNEL
    return info->si_code == SI_KERNEL;
#else
    (void) info;
    return false;
#endif
}

void write_all(const char* data, size_t size) {
    while (size > 0) {
        ssize_t written = write(STDERR_FILENO, data, size);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            return;
        }
        data += written;
        size -= static_cast<size_t>(written);
    }
}

__attribute__((format(printf, 1, 2))) void print(const char* format, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, format);
    int length = vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    if (length > 0) {
        write_all(buffer, length < static_cast<int>(sizeof(buffer)) ? length : sizeof(buffer) - 1);
    }
}

const char* signal_name(int sig) {
    switch (sig) {
        case SIGSEGV:
            return "SIGSEGV";
        case SIGBUS:
            return "SIGBUS";
        case SIGFPE:
            return "SIGFPE";
        case SIGILL:
            return "SIGILL";
        case SIGABRT:
            return "SIGABRT";
        default:
            return "signal";
    }
}

const char* signal_description(int sig, const siginfo_t* info) {
    switch (sig) {
        case SIGSEGV:
            if (is_general_protection_fault(info)) {
                return "general protection fault (invalid address, out-of-bounds access?)";
            }
            return info->si_code == SEGV_ACCERR ? "invalid access to mapped memory"
                                                : "access to unmapped memory (out-of-bounds access?)";
        case SIGBUS:
            return "bus error (misaligned or out-of-range memory access)";
        case SIGFPE:
            if (info->si_code == FPE_INTDIV) {
                return "integer division by zero";
            }
            if (info->si_code == FPE_INTOVF) {
                return "integer overflow";
            }
            return "arithmetic exception";
        case SIGILL:
            return "illegal instruction (unsupported by this CPU?)";
        case SIGABRT:
            return "abort (failed assertion, uncaught C++ exception or runtime error)";
        default:
            return "fatal signal";
    }
}

// The instruction that raised the signal, read from the signal context.
void* faulting_instruction(void* context) {
#if defined(__linux__) && defined(__x86_64__)
    return reinterpret_cast<void*>(static_cast<ucontext_t*>(context)->uc_mcontext.gregs[REG_RIP]);
#elif defined(__linux__) && defined(__aarch64__)
    return reinterpret_cast<void*>(static_cast<ucontext_t*>(context)->uc_mcontext.pc);
#elif defined(__APPLE__) && defined(__aarch64__)
    const auto& state = static_cast<ucontext_t*>(context)->uc_mcontext->__ss;
    return reinterpret_cast<void*>(__darwin_arm_thread_state64_get_pc(state));
#elif defined(__APPLE__) && defined(__x86_64__)
    return reinterpret_cast<void*>(static_cast<ucontext_t*>(context)->uc_mcontext->__ss.__rip);
#else
    (void) context;
    return nullptr;
#endif
}

// Prints line `number` of the file at `path`, if it can be read.
void print_source_line(const char* path, long number) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return;
    }
    char buffer[4096];
    char text[256];
    size_t length = 0;
    long current = 1;
    ssize_t n;
    while (current <= number && (n = read(fd, buffer, sizeof(buffer))) > 0) {
        for (ssize_t i = 0; i < n && current <= number; ++i) {
            if (buffer[i] == '\n') {
                ++current;
            } else if (current == number && length < sizeof(text) - 1) {
                text[length++] = buffer[i];
            }
        }
    }
    close(fd);
    text[length] = '\0';
    const char* code = text;
    while (*code == ' ' || *code == '\t') {
        ++code;
    }
    if (*code != '\0') {
        print("            | %s\n", code);
    }
}

// Prints the code at a location printed by addr2line: "<function> at <file>:<line>[ (discriminator <n>)]".
void print_code_at(const char* location) {
    const char* file = nullptr;
    for (const char* at = strstr(location, " at "); at != nullptr; at = strstr(at + 1, " at ")) {
        file = at + 4;
    }
    if (file == nullptr) {
        return;
    }
    char path[1024];
    size_t length = strcspn(file, " ");
    if (length >= sizeof(path)) {
        return;
    }
    memcpy(path, file, length);
    path[length] = '\0';
    char* colon = strrchr(path, ':');
    if (colon == nullptr) {
        return;
    }
    *colon = '\0';
    long number = strtol(colon + 1, nullptr, 10);
    if (number > 0) {
        print_source_line(path, number);
    }
}

// Prints the source location of `offset` in `module` (including inlined calls) as resolved by addr2line
// ($DOCC_ADDR2LINE, addr2line or llvm-addr2line). Returns whether a location was found.
bool print_source_location(const char* module, uintptr_t offset) {
    int fds[2];
    if (pipe(fds) != 0) {
        return false;
    }
    char address[32];
    snprintf(address, sizeof(address), "0x%lx", static_cast<unsigned long>(offset));

    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        return false;
    }
    if (pid == 0) {
        dup2(fds[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
        }
        close(fds[0]);
        close(fds[1]);
        const char* tool = getenv("DOCC_ADDR2LINE");
        if (tool != nullptr && *tool != '\0') {
            execlp(tool, tool, "-C", "-f", "-i", "-p", "-e", module, address, static_cast<char*>(nullptr));
        }
        execlp("addr2line", "addr2line", "-C", "-f", "-i", "-p", "-e", module, address, static_cast<char*>(nullptr));
        execlp(
            "llvm-addr2line", "llvm-addr2line", "-C", "-f", "-i", "-p", "-e", module, address, static_cast<char*>(nullptr)
        );
        _exit(127);
    }

    close(fds[1]);
    char output[2048];
    size_t length = 0;
    while (length < sizeof(output) - 1) {
        ssize_t n = read(fds[0], output + length, sizeof(output) - 1 - length);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        length += static_cast<size_t>(n);
    }
    close(fds[0]);
    while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
    }
    output[length] = '\0';

    // One line per (inlined) function: "<function> at <file>:<line>", "?? ??:0" when unknown.
    bool found = false;
    for (char* line = output; *line != '\0';) {
        char* end = strchr(line, '\n');
        if (end != nullptr) {
            *end = '\0';
        }
        while (*line == ' ') {
            ++line;
        }
        if (*line != '\0' && strstr(line, "??:") == nullptr) {
            print("        %s\n", line);
            print_code_at(line);
            found = true;
        }
        if (end == nullptr) {
            break;
        }
        line = end + 1;
    }
    return found;
}

void report(int sig, siginfo_t* info, void* context) {
    print("\n[docc] Fatal %s: %s\n", signal_name(sig), signal_description(sig, info));
    // The kernel does not report the address of general protection faults.
    if ((sig == SIGSEGV || sig == SIGBUS) && !is_general_protection_fault(info)) {
        print("[docc] Faulting address: %p\n", info->si_addr);
    }

    void* frames[kMaxFrames];
    int num_frames = backtrace(frames, kMaxFrames);

    // Skip the frames of this handler: start at the instruction that raised the signal.
    void* pc = faulting_instruction(context);
    int first = 0;
    for (int i = 0; pc != nullptr && i < num_frames; ++i) {
        if (frames[i] == pc) {
            first = i;
            break;
        }
    }

    print("[docc] Native stack (most recent call first):\n");
    bool found_source = false;
    for (int i = first; i < num_frames; ++i) {
        // Return addresses point behind their call; step back into the call to find its line.
        uintptr_t address = reinterpret_cast<uintptr_t>(frames[i]) - (i == first && pc != nullptr ? 0 : 1);
        Dl_info module{};
        if (dladdr(reinterpret_cast<void*>(address), &module) == 0 || module.dli_fname == nullptr) {
            print("  #%d %p\n", i - first, frames[i]);
            continue;
        }
        uintptr_t offset = address - reinterpret_cast<uintptr_t>(module.dli_fbase);
        if (module.dli_sname != nullptr) {
            print(
                "  #%d %s+0x%lx (%s+0x%lx)\n",
                i - first,
                module.dli_sname,
                static_cast<unsigned long>(address - reinterpret_cast<uintptr_t>(module.dli_saddr)),
                module.dli_fname,
                static_cast<unsigned long>(offset)
            );
        } else {
            print("  #%d %s+0x%lx\n", i - first, module.dli_fname, static_cast<unsigned long>(offset));
        }
        found_source |= print_source_location(module.dli_fname, offset);

        // The callers of the foreign function call are the Python interpreter, whose stack faulthandler prints.
        if (strstr(module.dli_fname, "libffi") != nullptr || strstr(module.dli_fname, "_ctypes") != nullptr) {
            break;
        }
    }
    if (!found_source) {
        print(
            "[docc] No source lines found: compile with debug info (-g, or DOCC_DEBUG=build in Python) and install "
            "addr2line.\n"
        );
    }
}

void handle_fatal_signal(int sig, siginfo_t* info, void* context) {
    int saved_errno = errno;
    uint64_t self = current_thread_id();
    uint64_t reporter = 0;
    if (!reporting_thread.compare_exchange_strong(reporter, self)) {
        if (reporter == self) {
            // Reached again through a handler chained behind this one (e.g. faulthandler enabled after this
            // handler was installed): the report is done, terminate.
            signal(sig, SIG_DFL);
            raise(sig);
            return;
        }
        // Another thread is reporting and will terminate the process.
        for (;;) {
            pause();
        }
    }
    report(sig, info, context);
    errno = saved_errno;

    // Pass the signal on to the previous handler or the default action, once this handler returns.
    for (int i = 0; i < kNumSignals; ++i) {
        if (kSignals[i] == sig) {
            sigaction(sig, &previous_actions[i], nullptr);
        }
    }
    raise(sig);
}

} // namespace

extern "C" void __daisy_install_crash_handler(void) {
    if (!warmed_up.exchange(true)) {
        // The first call to backtrace() loads the unwinder, which is not safe inside a signal handler.
        void* warmup[1];
        backtrace(warmup, 1);
    }

    struct sigaction action{};
    action.sa_sigaction = handle_fatal_signal;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&action.sa_mask);
    for (int i = 0; i < kNumSignals; ++i) {
        // (Re-)install on top of handlers installed since, so the native report comes first.
        struct sigaction current{};
        sigaction(kSignals[i], nullptr, &current);
        if ((current.sa_flags & SA_SIGINFO) != 0 && current.sa_sigaction == handle_fatal_signal) {
            continue;
        }
        sigaction(kSignals[i], &action, &previous_actions[i]);
    }
}

# Q.ANT target

Q.ANT is disabled by default. Only the native and Python test suites register
the plugin. Enabling the build option does not register it in normal Python or LLVM sessions.

## Getting started

Install [DoCC's build dependencies](../../python/README.md) and a C++23-capable g++.
For generated programs, install [DLPack 1.4](https://github.com/dmlc/dlpack/releases/tag/v1.4)
and the [Q.ANT Native Computing Toolkit 2.5.1](https://github.com/Q-ANT-GmbH/qant_native_computing_toolkit).
Make sure g++ can find the headers and library.

From the DoCC repository root, build and run the native tests with

```bash
cmake -S . -B build -G Ninja -DDOCC_BUILD_TARGET_QANT=ON -DSDFG_BUILD_TESTS=ON
cmake --build build --target docc-qant-version_test docc-target-qant_test
ctest --test-dir build -L docc-target-qant --output-on-failure
```

Without toolkit headers, only the `docc-qant-version_test` target is available.

## Python wheels

The optional `docc-qant` wheel is released for Linux x86-64 alongside
`docc-compiler` and `docc-pytorch`. All three use DoCC's version. The release
workflow pins the plugin to the matching compiler. Installing the plugin leaves
registration to the [Q.ANT tests](../../python/tests/qant).

For a local source build, use the same virtual environment and build directory
for the compiler and plugin so CMake can reuse the compiled objects.

```bash
python -m pip install -r pytorch/requirements.txt
python -m pip install --no-build-isolation -Cbuild-dir="$PWD/build-python" ./python
python -m pip install --no-build-isolation ./pytorch
python -m pip install --no-build-isolation --no-deps -Cbuild-dir="$PWD/build-python" ./targets/qant/python
python -m pytest python/tests/qant
```

The compiler uses `DOCC_QANT_TOOLKIT_VERSION` if set, then checks the installed
toolkit headers, then defaults to 2.5. Toolkit 2.3 is deprecated.

# CMake toolchain file that cross-compiles the native libraries of oxijolt-sys (joltc and Jolt)
# for iOS devices and the simulator, with Xcode's SDKs.
#
# The build script's CMake run takes it when the `cmake` crate finds it in
# `CMAKE_TOOLCHAIN_FILE_<target>` (for example `CMAKE_TOOLCHAIN_FILE_aarch64_apple_ios_sim`),
# which an app sets in its `.cargo/config.toml`; docs/building.md#ios shows how. Everything else
# comes from the environment Cargo gives the build script, which CMake inherits: `TARGET`,
# `CARGO_CFG_TARGET_OS`, `CARGO_CFG_TARGET_ARCH`, `CARGO_CFG_TARGET_ABI` and `RUSTC`.
#
# This file is deliberately not one of the `SOURCE_INPUTS` (build/prebuilt.rs) whose fingerprint
# decides whether a release archive matches the sources: no release has an iOS archive, so it
# feeds no archived build, and listing it would change the fingerprint for every target.

if (NOT "$ENV{CARGO_CFG_TARGET_OS}" STREQUAL "ios")
    message(FATAL_ERROR "ios.toolchain.cmake builds for iOS only, not for `$ENV{TARGET}`: set it in CMAKE_TOOLCHAIN_FILE_<target> for the iOS targets alone.")
endif()

set(CMAKE_SYSTEM_NAME iOS)

# The one architecture of the target.
if ("$ENV{CARGO_CFG_TARGET_ARCH}" STREQUAL "aarch64")
    set(oxijolt_ios_arch arm64)
elseif ("$ENV{CARGO_CFG_TARGET_ARCH}" STREQUAL "x86_64")
    set(oxijolt_ios_arch x86_64)
else()
    message(FATAL_ERROR "no iOS architecture for target architecture `$ENV{CARGO_CFG_TARGET_ARCH}`")
endif()
set(CMAKE_SYSTEM_PROCESSOR ${oxijolt_ios_arch})

# Rust names the simulator `sim`, as the target ABI and, in newer releases, as the target
# environment; an empty ABI is a device. Mac Catalyst (`macabi`) is neither.
if ("$ENV{CARGO_CFG_TARGET_ABI}" STREQUAL "sim" OR "$ENV{CARGO_CFG_TARGET_ENV}" STREQUAL "sim")
    set(oxijolt_ios_sdk iphonesimulator)
elseif ("$ENV{CARGO_CFG_TARGET_ABI}" STREQUAL "")
    set(oxijolt_ios_sdk iphoneos)
else()
    message(FATAL_ERROR "iOS builds are for devices or the simulator; target ABI `$ENV{CARGO_CFG_TARGET_ABI}` is neither")
endif()

# The deployment target rustc links for, which honours IPHONEOS_DEPLOYMENT_TARGET. CMake reads
# only MACOSX_DEPLOYMENT_TARGET from the environment, and the flags the `cmake` crate forwards
# name the SDK version; CMake's own flag comes after them and wins.
set(oxijolt_rustc "$ENV{RUSTC}")
if (oxijolt_rustc STREQUAL "")
    set(oxijolt_rustc rustc)
endif()
execute_process(
    COMMAND "${oxijolt_rustc}" --print deployment-target --target "$ENV{TARGET}"
    OUTPUT_VARIABLE oxijolt_rustc_output
    RESULT_VARIABLE oxijolt_rustc_result
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if (NOT oxijolt_rustc_result EQUAL 0
        OR NOT oxijolt_rustc_output MATCHES "^(IPHONEOS_DEPLOYMENT_TARGET|deployment_target)=([0-9]+(\\.[0-9]+)*)$")
    message(FATAL_ERROR "cannot read the iOS deployment target from `${oxijolt_rustc} --print deployment-target --target $ENV{TARGET}`: `${oxijolt_rustc_output}`")
endif()
set(oxijolt_ios_deployment_target ${CMAKE_MATCH_2})

# Cache entries, so that joltc's own cached defaults for these names (among them a deployment
# target of 11) do not apply.
set(CMAKE_OSX_SYSROOT ${oxijolt_ios_sdk} CACHE STRING "iOS SDK (from ios.toolchain.cmake)" FORCE)
set(CMAKE_OSX_ARCHITECTURES ${oxijolt_ios_arch} CACHE STRING "iOS architecture (from ios.toolchain.cmake)" FORCE)
set(CMAKE_OSX_DEPLOYMENT_TARGET ${oxijolt_ios_deployment_target} CACHE STRING "iOS deployment target (from ios.toolchain.cmake)" FORCE)

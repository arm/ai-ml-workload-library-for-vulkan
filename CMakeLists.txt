#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#

cmake_minimum_required(VERSION 3.31)
project(MLWorkloadLibraryForVulkan
    DESCRIPTION "ML Workload Library for Vulkan"
    LANGUAGES CXX C)

include(GNUInstallDirs)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

if(DEFINED ANDROID_PLATFORM)
    message(WARNING "Cross-compiling for Android is currently an experimental feature.")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

set(ML_WORKLOAD_LIB_PACKAGE_NAME ${PROJECT_NAME})
set(ML_WORKLOAD_LIB_NAMESPACE ${PROJECT_NAME})
set(ML_WORKLOAD_LIB_EMBEDDED_SDK_PACKAGE OFF)
if(NOT (CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR) AND ML_SDK_GENERATE_CPACK)
    set(ML_WORKLOAD_LIB_PACKAGE_NAME "ai_ml_sdk_for_vulkan")
    set(ML_WORKLOAD_LIB_EMBEDDED_SDK_PACKAGE ON)
else()
    set(CPACK_PACKAGE_NAME "ai_ml_workload_library_for_vulkan")
endif()

set(ML_WORKLOAD_LIB_API_VERSION_MAJOR 0)
set(ML_WORKLOAD_LIB_API_VERSION_MINOR 0)
set(ML_WORKLOAD_LIB_API_VERSION_PATCH 0)
set(ML_WORKLOAD_LIB_API_VERSION_STRING "unknown")

if(DEFINED ML_SDK_PACKAGE_VERSION AND NOT "${ML_SDK_PACKAGE_VERSION}" STREQUAL "")
    if(NOT "${ML_SDK_PACKAGE_VERSION}" MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)")
        message(FATAL_ERROR "ML_SDK_PACKAGE_VERSION must start with major.minor.patch, got '${ML_SDK_PACKAGE_VERSION}'")
    endif()

    set(ML_WORKLOAD_LIB_API_VERSION_MAJOR ${CMAKE_MATCH_1})
    set(ML_WORKLOAD_LIB_API_VERSION_MINOR ${CMAKE_MATCH_2})
    set(ML_WORKLOAD_LIB_API_VERSION_PATCH ${CMAKE_MATCH_3})
    set(ML_WORKLOAD_LIB_API_VERSION_STRING "${ML_SDK_PACKAGE_VERSION}")
endif()

set(ML_WORKLOAD_LIB_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(
    "${CMAKE_CURRENT_LIST_DIR}/cmake/version.h.in"
    "${ML_WORKLOAD_LIB_GENERATED_INCLUDE_DIR}/mlworkloadlib/version.h"
    @ONLY)

option(ML_WORKLOAD_LIB_BUILD_TESTS "Build ML Workload Library unit tests" OFF)
option(ML_WORKLOAD_LIB_BUILD_SHARED "Build ML Workload Library as a shared library" OFF)
option(ML_WORKLOAD_LIB_ENABLE_COVERAGE "Enable GCC code coverage instrumentation" OFF)
option(ML_WORKLOAD_LIB_ENABLE_FUZZER "Enable mlworkloadlib_fuzzer, it requires clang/LLVM libFuzzer." OFF)
option(ML_WORKLOAD_LIB_ENABLE_GLSL_SUPPORT "Build ML Workload Library with GLSL source module support" OFF)
option(ML_WORKLOAD_LIB_ENABLE_HLSL_SUPPORT "Build ML Workload Library with HLSL source module support" OFF)
option(ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT "Build ML Workload Library with VGF workload support" ON)
set(ML_SDK_ML_WORKLOAD_LIB_COMPILE_OPTIONS "${ML_SDK_ML_WORKLOAD_LIB_COMPILE_OPTIONS}" CACHE STRING
    "Additional compile options for ML Workload Library")

if(MSVC)
    set(ML_WORKLOAD_LIB_NO_RTTI_COMPILE_OPTION /GR-)
else()
    set(ML_WORKLOAD_LIB_NO_RTTI_COMPILE_OPTION -fno-rtti)
endif()

if(ML_WORKLOAD_LIB_ENABLE_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        message(FATAL_ERROR "ML_WORKLOAD_LIB_ENABLE_COVERAGE requires GCC")
    endif()
    if(CMAKE_CROSSCOMPILING)
        message(FATAL_ERROR "ML_WORKLOAD_LIB_ENABLE_COVERAGE is only supported for native builds")
    endif()
endif()

include(vulkan-headers)
if(ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT)
    include(vgf-lib)
endif()
if(ML_WORKLOAD_LIB_ENABLE_HLSL_SUPPORT AND EXISTS "${SPIRV_TOOLS_PATH}/CMakeLists.txt")
    # Select the configured SPIR-V Tools before DXC adds its bundled checkout.
    include(spirv-headers)
    include(spirv-tools)
endif()
if(ML_WORKLOAD_LIB_ENABLE_GLSL_SUPPORT)
    include(glslang)
endif()
if(ML_WORKLOAD_LIB_ENABLE_HLSL_SUPPORT)
    include(dxc)
endif()

set(ML_WORKLOAD_LIB_SOURCES
    src/binding_set.cpp
    src/compiled_execution.cpp
    src/context.cpp
    src/internal/module_compiler.cpp
    src/internal/optical_flow.cpp
    src/internal/runtime_resource.cpp
    src/internal/session_tiling.cpp
    src/internal/utils.cpp
    src/internal/workload_builder.cpp
    src/prepared_execution.cpp
    src/session.cpp
    src/status.cpp
    src/workload.cpp
    src/workload_formats/standalone/compute.cpp
    src/workload_formats/standalone/data_graph.cpp
    src/workload_formats/vgf.cpp
)

if(ANDROID)
    # Link with 16KiB ELF segment alignment.
    add_link_options(
        "-Wl,-z,max-page-size=16384"
        "-Wl,-z,common-page-size=16384"
    )
endif()

function(mlworkloadlib_enable_coverage target_name)
    if(NOT ML_WORKLOAD_LIB_ENABLE_COVERAGE)
        return()
    endif()

    target_compile_options(${target_name} PRIVATE --coverage -O0 -g)

    set(coverage_private_link_types EXECUTABLE SHARED_LIBRARY MODULE_LIBRARY)
    get_target_property(target_type ${target_name} TYPE)
    if(target_type STREQUAL "STATIC_LIBRARY")
        target_link_options(${target_name} INTERFACE --coverage)
    elseif(target_type IN_LIST coverage_private_link_types)
        target_link_options(${target_name} PRIVATE --coverage)
    endif()
endfunction()

function(mlworkloadlib_configure_target target_name)
    target_include_directories(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<BUILD_INTERFACE:${ML_WORKLOAD_LIB_GENERATED_INCLUDE_DIR}>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:Vulkan::Headers>
    )

    if(ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT)
        target_compile_definitions(${target_name} PRIVATE ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT)

        if(ML_WORKLOAD_LIB_EMBEDDED_SDK_PACKAGE)
            target_link_libraries(${target_name} PRIVATE
                VGF::vgf
                VGF::vgf-utils
            )
        else()
            target_link_libraries(${target_name} PRIVATE
                $<BUILD_INTERFACE:VGF::vgf>
                $<BUILD_INTERFACE:VGF::vgf-utils>
            )
        endif()
    endif()

    target_link_libraries(${target_name} PRIVATE
        ${CMAKE_DL_LIBS}
    )

    target_compile_options(${target_name} PRIVATE
        ${ML_SDK_ML_WORKLOAD_LIB_COMPILE_OPTIONS}
        ${ML_WORKLOAD_LIB_NO_RTTI_COMPILE_OPTION}
    )
    mlworkloadlib_enable_coverage(${target_name})
endfunction()

add_library(mlworkloadlib STATIC ${ML_WORKLOAD_LIB_SOURCES})
mlworkloadlib_configure_target(mlworkloadlib)
add_library(${ML_WORKLOAD_LIB_NAMESPACE}::mlworkloadlib ALIAS mlworkloadlib)
if(WIN32)
    set_target_properties(mlworkloadlib PROPERTIES ARCHIVE_OUTPUT_NAME mlworkloadlib_static)
endif()

if(ML_WORKLOAD_LIB_BUILD_SHARED)
    add_library(mlworkloadlib_shared SHARED ${ML_WORKLOAD_LIB_SOURCES})
    mlworkloadlib_configure_target(mlworkloadlib_shared)
    set_target_properties(mlworkloadlib_shared PROPERTIES OUTPUT_NAME mlworkloadlib)
    if(WIN32)
        set_target_properties(mlworkloadlib_shared PROPERTIES
            WINDOWS_EXPORT_ALL_SYMBOLS ON
        )
    endif()
endif()

function(mlworkloadlib_add_source_module_backend target_name source)
    set(object_target "${target_name}_objects")
    add_library(${object_target} OBJECT ${source})
    mlworkloadlib_enable_coverage(${object_target})

    target_include_directories(${object_target}
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(${object_target}
        PRIVATE
            mlworkloadlib
            ${ARGN}
    )

    target_compile_options(${object_target} PRIVATE
        ${ML_SDK_ML_WORKLOAD_LIB_COMPILE_OPTIONS}
        ${ML_WORKLOAD_LIB_NO_RTTI_COMPILE_OPTION}
    )

    add_library(${target_name} STATIC $<TARGET_OBJECTS:${object_target}>)

    target_sources(${target_name} INTERFACE $<TARGET_OBJECTS:${object_target}>)

    target_include_directories(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )

    target_link_libraries(${target_name}
        PUBLIC
            mlworkloadlib
            ${ARGN}
    )

    target_compile_options(${target_name} PRIVATE ${ML_SDK_ML_WORKLOAD_LIB_COMPILE_OPTIONS})
endfunction()

if(ML_WORKLOAD_LIB_ENABLE_GLSL_SUPPORT)
    mlworkloadlib_add_source_module_backend(mlworkloadlib_glsl_glslang src/internal/glsl_compiler.cpp
        "$<BUILD_LOCAL_INTERFACE:glslang::glslang>"
        "$<BUILD_LOCAL_INTERFACE:glslang::glslang-default-resource-limits>"
        "$<BUILD_LOCAL_INTERFACE:glslang::SPIRV>"
    )
endif()

if(ML_WORKLOAD_LIB_ENABLE_HLSL_SUPPORT)
    mlworkloadlib_add_source_module_backend(mlworkloadlib_hlsl_dxc src/internal/hlsl_compiler.cpp
        mlworkloadlib_dxc
    )

    target_compile_definitions(mlworkloadlib_hlsl_dxc_objects PRIVATE ML_WORKLOAD_LIB_ENABLE_HLSL_SUPPORT)
    target_compile_definitions(mlworkloadlib_hlsl_dxc INTERFACE ML_WORKLOAD_LIB_ENABLE_HLSL_SUPPORT)
endif()

add_subdirectory(utils)
add_subdirectory(samples)

install(TARGETS mlworkloadlib
    EXPORT ${ML_WORKLOAD_LIB_PACKAGE_NAME}Config
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(ML_WORKLOAD_LIB_BUILD_SHARED)
    install(TARGETS mlworkloadlib_shared
        EXPORT ${ML_WORKLOAD_LIB_PACKAGE_NAME}Config
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()

if(ML_WORKLOAD_LIB_ENABLE_GLSL_SUPPORT)
    install(TARGETS mlworkloadlib_glsl_glslang
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

if(ML_WORKLOAD_LIB_ENABLE_HLSL_SUPPORT)
    install(TARGETS mlworkloadlib_hlsl_dxc
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/array_view.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/binding_set.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/binding_types.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/compiled_execution.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/context.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/prepared_execution.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/source_compiler.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/status.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/session.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/workload.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mlworkloadlib/workload_types.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mlworkloadlib
)

install(FILES
    ${ML_WORKLOAD_LIB_GENERATED_INCLUDE_DIR}/mlworkloadlib/version.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mlworkloadlib
)

if(ML_WORKLOAD_LIB_BUILD_TESTS)
    include(CTest)
    add_subdirectory(tests)
endif()

if(ML_WORKLOAD_LIB_ENABLE_FUZZER)
    add_subdirectory(fuzz)
endif()

###############################################################################
# Packaging
###############################################################################

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(cmake/package.cmake)
    mlsdk_package(PACKAGE_NAME ${ML_WORKLOAD_LIB_PACKAGE_NAME}
        NAMESPACE ${ML_WORKLOAD_LIB_NAMESPACE}
        LICENSES "${CMAKE_CURRENT_LIST_DIR}/LICENSES/Apache-2.0.txt")
endif()

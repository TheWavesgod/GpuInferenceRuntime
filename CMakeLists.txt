cmake_minimum_required(VERSION 4.3)

project(
	GPUInferenceRuntime
	VERSION 0.1.0
	DESCRIPTION "A light-weight Vulkan-based GPU inferecen runtime"
	LANGUAGES CXX
)

# Dependencies
find_package(Vulkan 1.4 REQUIRED)

# Application
add_executable(gir_demo
	src/main.cpp
)

# Language standard
target_compile_features(gir_demo PRIVATE cxx_std_23)

set_target_properties(gir_demo PROPERTIES
	CXX_EXTENSIONS OFF
)

# compiler options
if(MSVC)
	target_compile_options(gir_demo PRIVATE 
	/W4 
	/permissive-
	/Zc:__cplusplus
	/utf-8
	)
endif()
	
# Link dependencies
target_link_libraries(gir_demo PRIVATE 
	Vulkan::Vulkan
)


# Shader toolchain
find_program(SLANG_COMPILER
	NAMES slangc
	HINTS "$ENV{VULKAN_SDK}/Bin"
	REQUIRED
)

find_program(SPIRV_VALIDATOR
	NAMES spirv-val
	HINTS "$ENV{VULKAN_SDK}/Bin"
	REQUIRED
)

message(STATUS "Slang compiler: ${SLANG_COMPILER}")
message(STATUS "SPIR-V validator: ${SPIRV_VALIDATOR}")

# Shader paths
set(SHADER_SOURCE
	"${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul_naive.slang"
)

set(SHADER_OUTPUT_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/$<CONFIG>"
)

set(SHADER_OUTPUT
    "${SHADER_OUTPUT_DIR}/matmul_naive.spv"
)

# Shader compilation
add_custom_command(
	OUTPUT "${SHADER_OUTPUT}"

	COMMAND ${CMAKE_COMMAND} -E make_directory
	"${SHADER_OUTPUT_DIR}"

	COMMAND ${SLANG_COMPILER} 
		"${SHADER_SOURCE}"
		-target spirv
        -profile spirv_1_6
        -entry main
		-o "${SHADER_OUTPUT}.tmp"

		COMMAND "${SPIRV_VALIDATOR}"
        --target-env vulkan1.4
        "${SHADER_OUTPUT}.tmp"

		COMMAND ${CMAKE_COMMAND} -E rename
        "${SHADER_OUTPUT}.tmp"
        "${SHADER_OUTPUT}"

		DEPENDS
        "${SHADER_SOURCE}"
        "${SLANG_COMPILER}"
        "${SPIRV_VALIDATOR}"

		COMMENT "Compiling and validating matmul_naive.slang"

		VERBATIM
)

add_custom_target(gir_shaders 
	DEPENDS "${SHADER_OUTPUT}"
)

add_dependencies(gir_demo gir_shaders)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <print>
#include <string_view>

#include <expected>
#include <limits>
#include <utility>
#include <array>
#include <algorithm>
#include <vector>

#include <cstddef>
#include <type_traits>
#include <filesystem>

#include <mdspan>
#include <cmath>
#include <span>

#include <gir/backend/vulkan/context.hpp>
#include <gir/backend/vulkan/buffer.hpp>
#include <gir/backend/vulkan/compute_pipeline.hpp>
#include <gir/backend/vulkan/descriptor_set.hpp>
#include <gir/backend/vulkan/command_context.hpp>


/////////////////////////////////////
struct MatMulParams
{
	std::uint32_t M;
	std::uint32_t N;
	std::uint32_t K;
};
static_assert(std::is_trivially_copyable_v<MatMulParams>);
static_assert(std::is_standard_layout_v<MatMulParams>);
static_assert(sizeof(MatMulParams) == 12);
static_assert(offsetof(MatMulParams, M) == 0);
static_assert(offsetof(MatMulParams, N) == 4);
static_assert(offsetof(MatMulParams, K) == 8);
/////////////////////////////////////

void printCapabilities(const gir::vulkan::DeviceCapabilities& caps)
{
	std::println("\nDevice Capabilities");
	std::println("--------------------------");

	std::println(
		"Synchronization2: {}",
		caps.synchronization2
	);

	std::println(
		"Maintenance4: {}",
		caps.maintenance4
	);

	std::println(
		"FP16 arithmetic: {}",
		caps.shaderFloat16
	);

	std::println(
		"INT8 arithmetic: {}",
		caps.shaderInt8
	);

	std::println(
		"16-bit storage: {}",
		caps.storageBuffer16BitAccess
	);

	std::println("\nSubgroup Properties");
	std::println("--------------------------");

	std::println("Size: {}", caps.subgroupSize);
	std::println("Min size: {}", caps.minSubgroupSize);
	std::println("Max size: {}", caps.maxSubgroupSize);

	std::println(
		"Size control: {}",
		caps.subgroupSizeControl
	);

	std::println(
		"Full compute subgroups: {}",
		caps.computeFullSubgroups
	);

	std::println(
		"Supported operations: {:#x}",
		caps.subgroupSupportedOperations
	);

	std::println("\nCooperative Matrix");
	std::println("--------------------------");

	std::println(
		"KHR cooperative matrix: {}",
		caps.cooperativeMatrix
	);

	std::println(
		"Robust buffer access: {}",
		caps.cooperativeMatrixRobustBufferAccess
	);

	std::println(
		"Supported stages: {:#x}",
		caps.cooperativeMatrixSupportedStages
	);

	std::println("\nNVIDIA Cooperative Matrix 2");
	std::println("--------------------------");

	std::println(
		"Workgroup scope: {}",
		caps.cooperativeMatrixWorkgroupScope
	);

	std::println(
		"Flexible dimensions: {}",
		caps.cooperativeMatrixFlexibleDimensions
	);

	std::println(
		"Reductions: {}",
		caps.cooperativeMatrixReductions
	);

	std::println(
		"Conversions: {}",
		caps.cooperativeMatrixConversions
	);

	std::println(
		"Per-element operations: {}",
		caps.cooperativeMatrixPerElementOperations
	);

	std::println(
		"Tensor addressing: {}",
		caps.cooperativeMatrixTensorAddressing
	);

	std::println(
		"Block loads: {}",
		caps.cooperativeMatrixBlockLoads
	);
}

constexpr auto componentTypeName(VkComponentTypeKHR type) noexcept
	-> std::string_view
{
	switch (type)
	{
	case VK_COMPONENT_TYPE_FLOAT16_KHR:
		return "FP16";

	case VK_COMPONENT_TYPE_FLOAT32_KHR:
		return "FP32";

	case VK_COMPONENT_TYPE_FLOAT64_KHR:
		return "FP64";

	case VK_COMPONENT_TYPE_SINT8_KHR:
		return "INT8";

	case VK_COMPONENT_TYPE_UINT8_KHR:
		return "UINT8";

	case VK_COMPONENT_TYPE_SINT32_KHR:
		return "INT32";

	case VK_COMPONENT_TYPE_UINT32_KHR:
		return "UINT32";

	case VK_COMPONENT_TYPE_BFLOAT16_KHR:
		return "BF16";

	case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT:
		return "FP8 E4M3";

	case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT:
		return "FP8 E5M2";

	default:
		return "Other";
	}
}

void printCooperativeMatrices(
	const gir::vulkan::DeviceCapabilities& caps)
{
	std::println("\nCooperative Matrix Configurations");
	std::println("----------------------------------");

	std::println(
		"Configuration count: {}",
		caps.cooperativeMatrixProperties.size()
	);

	for (const auto& matrix :
		caps.cooperativeMatrixProperties)
	{
		std::println(
			"M={} N={} K={} | "
			"A={} B={} C={} D={} | "
			"Scope={} | Saturating={}",

			matrix.MSize,
			matrix.NSize,
			matrix.KSize,

			componentTypeName(matrix.AType),
			componentTypeName(matrix.BType),
			componentTypeName(matrix.CType),
			componentTypeName(matrix.ResultType),

			matrix.scope == VK_SCOPE_SUBGROUP_KHR
				? "Subgroup" : 
				matrix.scope == VK_SCOPE_WORKGROUP_KHR ? 
					"Workgroup" : "Other",

			matrix.saturatingAccumulation == VK_TRUE
		);

		std::println(
			"    Raw types: {}, {}, {}, {}",
			static_cast<int>(matrix.AType),
			static_cast<int>(matrix.BType),
			static_cast<int>(matrix.CType),
			static_cast<int>(matrix.ResultType)
		);
	}
}

[[nodiscard]]
auto testCommandSubmission(const gir::vulkan::VulkanContext& context)
	-> std::expected<void, VkResult>
{
	const auto device = context.device();
	const auto pool = context.commandPool();
	const auto queue = context.computeQueue();

	// 1. Allocate command buffer
	const VkCommandBufferAllocateInfo allocateInfo
	{
		.sType =VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1
	};

	VkCommandBuffer commandBuffer{ VK_NULL_HANDLE };
	auto result = vkAllocateCommandBuffers(device,
		&allocateInfo, &commandBuffer);
	if (result != VK_SUCCESS)
		return std::unexpected{ result };

	// 2. Begin recording
	const VkCommandBufferBeginInfo beginInfo
	{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
	};

	result = vkBeginCommandBuffer(
		commandBuffer, &beginInfo);
	if (result != VK_SUCCESS)
	{
		vkFreeCommandBuffers(device, pool, 1, &commandBuffer);
		return std::unexpected{ result };
	}

	// No GPU commands recorded yet.
	// 3. End recording
	result = vkEndCommandBuffer(commandBuffer);
	if (result != VK_SUCCESS)
	{
		vkFreeCommandBuffers(device, pool, 1, &commandBuffer);
		return std::unexpected{ result };
	}

	// 4. Create fence
	const VkFenceCreateInfo fenceInfo
	{
		.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
	};
	VkFence fence{ VK_NULL_HANDLE };
	result = vkCreateFence(device,
		&fenceInfo, nullptr, &fence);
	if (result != VK_SUCCESS)
	{
		vkFreeCommandBuffers(device, pool, 1, &commandBuffer);
		return std::unexpected{ result };
	}

	// 5. Prepare submission
	const VkCommandBufferSubmitInfo commandInfo
	{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
		.commandBuffer = commandBuffer,
		.deviceMask = 1
	};

	const VkSubmitInfo2 submitInfo
	{
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
		.commandBufferInfoCount = 1,
		.pCommandBufferInfos = &commandInfo
	};

	// 6. Submit
	result = vkQueueSubmit2(queue, 1,
		&submitInfo, fence);
	if (result == VK_SUCCESS)
	{
		// 7. Wait for completion
		result = vkWaitForFences(device, 1, &fence, VK_TRUE, 
			std::numeric_limits<std::uint64_t>::max());

		if (result != VK_SUCCESS &&
			result != VK_ERROR_DEVICE_LOST)
		{
			// Exceptional recovery for the smoke test.
			// Do not release potentially pending resources.
			const auto idleResult = vkDeviceWaitIdle(device);

			if (idleResult != VK_SUCCESS &&
				idleResult != VK_ERROR_DEVICE_LOST)
			{
				std::println(
					stderr,
					"Unable to establish GPU completion."
				);
				std::abort();
			}
		}
	}

	// 8. Release resources
	vkDestroyFence(device, fence, nullptr);
	vkFreeCommandBuffers(device, pool,
		1, &commandBuffer);

	if (result != VK_SUCCESS)
		return std::unexpected{ result };
	
	return {};
}

[[nodiscard]]
auto testBufferCreation(
	const gir::vulkan::VulkanContext& context)
	-> std::expected<void, VkResult>
{
	using gir::vulkan::Buffer;
	using gir::vulkan::BufferDescriptor;

	const BufferDescriptor desc
	{
		.size = 4096,
		.usage =
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		.requiredMemoryProperties =
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
			VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		.preferredMemoryProperties =
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
	};

	auto buffer = Buffer::create(context, desc);

	if (!buffer)
	{
		return std::unexpected{ buffer.error() };
	}

	std::println("\nGPU Buffer");
	std::println("--------------------------");

	std::println(
		"Buffer created: {}",
		buffer->handle() != VK_NULL_HANDLE
	);

	std::println(
		"Requested size: {} bytes",
		buffer->size()
	);

	std::println(
		"Allocation size: {} bytes",
		buffer->allocationSize()
	);

	std::println(
		"Binding alignment: {} bytes",
		buffer->alignment()
	);

	std::println(
		"Memory type index: {}",
		buffer->memoryTypeIndex()
	);

	std::println(
		"Memory property flags: {:#x}",
		buffer->memoryProperties()
	);

	std::println(
		"Host visible: {}",
		buffer->isHostVisible()
	);

	std::println(
		"Host coherent: {}",
		buffer->isHostCoherent()
	);

	// Verify ownership transfer.
	auto movedBuffer = std::move(*buffer);

	const bool moveSuccessful =
		buffer->handle() == VK_NULL_HANDLE &&
		movedBuffer.handle() != VK_NULL_HANDLE;

	std::println(
		"Move ownership test: {}",
		moveSuccessful
	);

	if (!moveSuccessful)
	{
		return std::unexpected{
			VK_ERROR_INITIALIZATION_FAILED
		};
	}

	return {};
}

[[nodiscard]]
auto testBufferDataTransfer(
	const gir::vulkan::VulkanContext& context)
	-> std::expected<void, VkResult>
{
	using gir::vulkan::Buffer;
	using gir::vulkan::BufferDescriptor;

	const std::vector<float> input
	{
		1.0f, 2.0f, 3.0f, 4.0f,
		5.0f, 6.0f, 7.0f, 8.0f
	};

	std::vector<float> output(input.size());

	const BufferDescriptor desc
	{
		.size = input.size() * sizeof(float),
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		.requiredMemoryProperties =
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
		.preferredMemoryProperties =
			VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
	};

	auto buffer = Buffer::create(context, desc);

	if (!buffer)
		return std::unexpected{ buffer.error() };
	

	std::println("\nBuffer Data Transfer");
	std::println("--------------------------");
	std::println(
		"Persistent mapping: {}",
		buffer->isMapped()
	);

	// 1. Upload
	auto result = buffer->upload<float>(input);

	if (!result)
		return std::unexpected{ result.error() };

	// 2. Download
	result = buffer->download<float>(output);

	if (!result)
		return std::unexpected{ result.error() };

	const bool roundTripPassed =
		std::ranges::equal(input, output);

	std::println(
		"Full round-trip test: {}",
		roundTripPassed
	);

	if (!roundTripPassed)
		return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

	// 3. Partial write
	constexpr std::array patch
	{
		100.0f,
		200.0f
	};

	constexpr VkDeviceSize patchOffset =
		2 * sizeof(float);

	result = buffer->upload<float>(
		patch,
		patchOffset
	);

	if (!result)
		return std::unexpected{ result.error() };
	

	result = buffer->download<float>(output);

	if (!result)
		return std::unexpected{ result.error() };
	
	const std::vector<float> expected
	{
		1.0f, 2.0f, 100.0f, 200.0f,
		5.0f, 6.0f, 7.0f, 8.0f
	};

	const bool partialWritePassed =
		std::ranges::equal(output, expected);

	std::println(
		"Partial write test: {}",
		partialWritePassed
	);

	if (!partialWritePassed)
		return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };
	

	// 4. Out-of-bounds rejection
	const auto invalidWrite =
		buffer->upload<float>(
			patch,
			buffer->size()
		);

	const bool boundsCheckPassed =
		!invalidWrite;

	std::println(
		"Bounds rejection test: {}",
		boundsCheckPassed
	);

	if (!boundsCheckPassed)
	{
		return std::unexpected{
			VK_ERROR_INITIALIZATION_FAILED
		};
	}

	// 5. Move mapped buffer
	auto movedBuffer = std::move(*buffer);

	const bool mappingOwnershipPassed =
		!buffer->isMapped() &&
		movedBuffer.isMapped();

	std::println(
		"Mapping ownership test: {}",
		mappingOwnershipPassed
	);

	if (!mappingOwnershipPassed)
	{
		return std::unexpected{
			VK_ERROR_INITIALIZATION_FAILED
		};
	}

	result = movedBuffer.download<float>(output);

	if (!result)
	{
		return std::unexpected{ result.error() };
	}

	const bool movedDataPassed =
		std::ranges::equal(output, expected);

	std::println(
		"Moved buffer data test: {}",
		movedDataPassed
	);

	if (!movedDataPassed)
	{
		return std::unexpected{
			VK_ERROR_INITIALIZATION_FAILED
		};
	}

	std::print("Final buffer contents: ");

	for (const auto value : output)
	{
		std::print("{} ", value);
	}

	std::println("");

	return {};
}

[[nodiscard]]
auto testComputePipeline(
	const gir::vulkan::VulkanContext& context)
	-> std::expected<void, VkResult>
{
	using gir::vulkan::ComputePipeline;
	using gir::vulkan::ComputePipelineDescriptor;

	const auto shaderPath = 
		std::filesystem::path{ GIR_SHADER_DIR } / "matmul_naive.spv";

	std::println("\nCompute Pipeline");
	std::println("--------------------------");

	std::println(
		"Shader path: {}",
		shaderPath.string()
	);

	const ComputePipelineDescriptor desc
	{
		.shaderPath = shaderPath,

		.entryPoint = "main",

		.storageBufferCount = 3,

		.pushConstantSize =
			sizeof(MatMulParams)
	};

	auto pipeline = ComputePipeline::create(context, desc);

	if (!pipeline)
	{
		return std::unexpected{
			pipeline.error()
		};
	}

	std::println(
		"Descriptor set layout created: {}",
		pipeline->descriptorSetLayout() !=
		VK_NULL_HANDLE
	);

	std::println(
		"Pipeline layout created: {}",
		pipeline->layout() != VK_NULL_HANDLE
	);

	std::println(
		"Compute pipeline created: {}",
		pipeline->handle() != VK_NULL_HANDLE
	);

	std::println(
		"Storage buffer bindings: {}",
		pipeline->storageBufferCount()
	);

	std::println(
		"Push constant size: {} bytes",
		pipeline->pushConstantSize()
	);

	auto movedPipeline =
		std::move(*pipeline);

	const bool movePassed =
		pipeline->handle() == VK_NULL_HANDLE &&
		pipeline->layout() == VK_NULL_HANDLE &&
		pipeline->descriptorSetLayout() ==
		VK_NULL_HANDLE &&
		movedPipeline.handle() != VK_NULL_HANDLE &&
		movedPipeline.layout() != VK_NULL_HANDLE &&
		movedPipeline.descriptorSetLayout() !=
		VK_NULL_HANDLE;

	std::println(
		"Pipeline ownership test: {}",
		movePassed
	);

	if (!movePassed)
	{
		return std::unexpected{
			VK_ERROR_INITIALIZATION_FAILED
		};
	}

	return {};
}

[[nodiscard]]
auto matmulReference(
	std::span<const float> inputA,
	std::span<const float> inputB,
	const MatMulParams& params)
	-> std::vector<float>
{
	using MatrixView = std::mdspan<
		const float,
		std::dextents<std::size_t, 2>,
		std::layout_right
	>;

	using OutputView = std::mdspan<
		float,
		std::dextents<std::size_t, 2>,
		std::layout_right
	>;

	const MatrixView A{
		inputA.data(),
		params.M,
		params.K
	};

	const MatrixView B{
		inputB.data(),
		params.K,
		params.N
	};

	std::vector<float> output(
		static_cast<std::size_t>(params.M) *
		params.N
	);

	OutputView C{
		output.data(),
		params.M,
		params.N
	};

	for (std::size_t m = 0; m < params.M; ++m)
	{
		for (std::size_t n = 0; n < params.N; ++n)
		{
			double sum = 0.0;

			for (std::size_t k = 0; k < params.K; ++k)
			{
				sum +=
					static_cast<double>(A[m, k]) *
					static_cast<double>(B[k, n]);
			}

			C[m, n] = static_cast<float>(sum);
		}
	}

	return output;
}

[[nodiscard]]
auto testGpuMatMul(const gir::vulkan::VulkanContext& context)
-> std::expected<void, VkResult>
{
	using namespace gir::vulkan;

	constexpr MatMulParams params
	{
		.M = 2,
		.N = 2,
		.K = 3
	};

	constexpr std::array<float, 6> inputA
	{
		1.0f, 2.0f, 3.0f,
		4.0f, 5.0f, 6.0f
	};

	constexpr std::array<float, 6> inputB
	{
		 7.0f,  8.0f,
		 9.0f, 10.0f,
		11.0f, 12.0f
	};

	std::vector<float> gpuOutput(
		params.M * params.N
	);

	const auto cpuOutput = matmulReference(
		inputA,
		inputB,
		params
	);

	const auto createStorageBuffer =
		[&context](VkDeviceSize size)
		{
			const BufferDescriptor desc
			{
				.size = size,
				.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
				.requiredMemoryProperties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
				.preferredMemoryProperties =
					VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
					VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
			};

			return Buffer::create(context, desc);
		};

	auto bufferA = createStorageBuffer(
		inputA.size() * sizeof(float));

	if (!bufferA)
		return std::unexpected{ bufferA.error() };
	
	auto bufferB = createStorageBuffer(
		inputB.size() * sizeof(float));

	if (!bufferB)
		return std::unexpected{ bufferB.error() };

	auto bufferC = createStorageBuffer(
		gpuOutput.size() * sizeof(float));

	if (!bufferC)
		return std::unexpected{ bufferC.error() };
	

	auto result = bufferA->upload<float>(inputA);
	if (!result)
		return std::unexpected{ result.error() };
	

	result = bufferB->upload<float>(inputB);
	if (!result)
		return std::unexpected{ result.error() };
	

	const ComputePipelineDescriptor pipelineDesc
	{
		.shaderPath = std::filesystem::path{ GIR_SHADER_DIR } / "matmul_naive.spv",
		.entryPoint = "main",
		.storageBufferCount = 3,
		.pushConstantSize = sizeof(MatMulParams)
	};

	auto pipeline = ComputePipeline::create(context, pipelineDesc);
	if (!pipeline)
		return std::unexpected{ pipeline.error() };
	
	const std::array bindings
	{
		StorageBufferBinding
		{
			.buffer = &*bufferA
		},

		StorageBufferBinding
		{
			.buffer = &*bufferB
		},

		StorageBufferBinding
		{
			.buffer = &*bufferC
		}
	};

	auto descriptors = DescriptorSet::create(
		context, *pipeline, bindings);
	if (!descriptors)
		return std::unexpected{ descriptors.error() };

	auto commands = CommandContext::create(context);
	if (!commands)
		return std::unexpected{ commands.error() };
	
	result = commands->begin();
	if (!result)
		return std::unexpected{ result.error() };
	const auto cmd = commands->handle();

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->handle());
	
	const auto descriptorSet = descriptors->handle();
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
		pipeline->layout(), 0, 1, &descriptorSet, 0, nullptr);
	vkCmdPushConstants(cmd, pipeline->layout(), 
		VK_SHADER_STAGE_COMPUTE_BIT,
		0, sizeof(MatMulParams), &params);

	constexpr std::uint32_t localSizeX = 16;
	constexpr std::uint32_t localSizeY = 16;

	const auto ceilDiv =
		[](std::uint32_t value, std::uint32_t divisor)
		{
			return value / divisor +
				(value % divisor != 0);
		};

	const auto groupCountX =
		ceilDiv(params.N, localSizeX);
	const auto groupCountY =
		ceilDiv(params.M, localSizeY);

	vkCmdDispatch(cmd, groupCountX, groupCountY, 1);

	const VkMemoryBarrier2 barrier
	{
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
		.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT
	};

	const VkDependencyInfo dependency
	{
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers = &barrier
	};

	vkCmdPipelineBarrier2(cmd, &dependency);

	result = commands->end();
	if (!result)
		return std::unexpected{ result.error() };
	
	result = commands->submit();
	if (!result)
		return std::unexpected{ result.error() };

	result = commands->wait();
	if (!result)
		return std::unexpected{ result.error() };

	result = bufferC->download<float>(gpuOutput);
	if (!result)
		return std::unexpected{ result.error() };

	constexpr double absTolerance = 1e-4;
	constexpr double relTolerance = 1e-4;

	double maxAbsoluteError = 0.0;

	bool passed = true;

	for (std::size_t i = 0;
		i < gpuOutput.size();
		++i)
	{
		const double gpu = gpuOutput[i];
		const double cpu = cpuOutput[i];

		if (!std::isfinite(gpu) ||
			!std::isfinite(cpu))
		{
			passed = false;
			maxAbsoluteError =
				std::numeric_limits<double>::infinity();

			continue;
		}

		const double error =
			std::abs(gpu - cpu);

		maxAbsoluteError =
			std::max(maxAbsoluteError, error);

		const double tolerance =
			absTolerance +
			relTolerance * std::abs(cpu);

		if (error > tolerance)
		{
			passed = false;
		}
	}

	std::println("\nGPU MatMul");
	std::println("--------------------------");

	std::println(
		"M={} N={} K={}",
		params.M,
		params.N,
		params.K
	);

	std::println(
		"Dispatch: {} x {} x 1",
		groupCountX,
		groupCountY
	);

	std::print("CPU result: ");

	for (const auto value : cpuOutput)
	{
		std::print("{} ", value);
	}

	std::println("");

	std::print("GPU result: ");

	for (const auto value : gpuOutput)
	{
		std::print("{} ", value);
	}

	std::println("");

	std::println(
		"Max absolute error: {:.8e}",
		maxAbsoluteError
	);

	std::println(
		"MatMul correctness: {}",
		passed ? "PASSED" : "FAILED"
	);

	if (!passed)
	{
		return std::unexpected{
			VK_ERROR_INITIALIZATION_FAILED
		};
	}

	return {};
}

int main()
{
	std::println("GPU Inference Runtime");
	std::println("=====================");

	constexpr gir::vulkan::VulkanContextCreateInfo config
	{
		.enableValidation = GIR_ENABLE_VALIDATION != 0,
		.enableSynchronizationValidation = GIR_ENABLE_VALIDATION != 0
	};

	const auto context = gir::vulkan::VulkanContext::create(config);

	if (!context)
	{
		std::println(
			stderr,
			"Failed to create Vulkan context: {}",
			static_cast<int>(context.error())
		);

		return EXIT_FAILURE;
	}

	std::println("Vulkan instance created successfully.");
	std::println(
		"Validation: {}",
		config.enableValidation
		? "Enabled"
		: "Disabled"
	);

	std::println(
		"Synchronization validation: {}",
		config.enableValidation &&
		config.enableSynchronizationValidation
		? "Enabled"
		: "Disabled"
	);

	const auto& info = context->physicalDeviceInfo();
	const auto& properties = info.properties;
	const auto& limits = properties.limits;

	std::println("\nPhysical Device");
	std::println("--------------------------");

	std::println("GPU: {}", properties.deviceName);

	std::println("Vendor ID: {:#06x}", properties.vendorID);
	std::println("Device ID: {:#06x}", properties.deviceID);

	std::println(
		"Vulkan API: {}.{}.{}",
		VK_API_VERSION_MAJOR(properties.apiVersion),
		VK_API_VERSION_MINOR(properties.apiVersion),
		VK_API_VERSION_PATCH(properties.apiVersion)
	);

	std::println("\nCompute Queue");
	std::println("--------------------------");

	std::println(
		"Queue family index: {}",
		info.computeQueueFamilyIndex
	);

	std::println(
		"Queue count: {}",
		info.computeQueueProperties.queueCount
	);

	std::println(
		"Queue flags: {:#x}",
		info.computeQueueProperties.queueFlags
	);

	std::println(
		"Timestamp valid bits: {}",
		info.computeQueueProperties.timestampValidBits
	);

	std::println(
		"Timestamp period: {} ns",
		limits.timestampPeriod
	);

	std::println("\nCompute Limits");
	std::println("--------------------------");

	std::println(
		"Max workgroup invocations: {}",
		limits.maxComputeWorkGroupInvocations
	);

	std::println(
		"Max workgroup size: {} x {} x {}",
		limits.maxComputeWorkGroupSize[0],
		limits.maxComputeWorkGroupSize[1],
		limits.maxComputeWorkGroupSize[2]
	);

	std::println(
		"Max workgroup count: {} x {} x {}",
		limits.maxComputeWorkGroupCount[0],
		limits.maxComputeWorkGroupCount[1],
		limits.maxComputeWorkGroupCount[2]
	);

	std::println(
		"Max shared memory: {} bytes",
		limits.maxComputeSharedMemorySize
	);

	std::println(
		"Max storage buffer range: {} bytes",
		limits.maxStorageBufferRange
	);

	std::println(
		"Storage buffer offset alignment: {} bytes",
		limits.minStorageBufferOffsetAlignment
	);

	std::println(
		"Non-coherent atom size: {} bytes",
		limits.nonCoherentAtomSize
	);

	std::println(
		"Max push constants: {} bytes",
		limits.maxPushConstantsSize
	);

	std::println(
		"Max memory allocations: {}",
		limits.maxMemoryAllocationCount
	);

	std::println("\nMemory Heaps");
	std::println("--------------------------");

	constexpr double bytesPerGiB =
		1024.0 * 1024.0 * 1024.0;

	for (std::uint32_t i = 0;
		i < info.memoryProperties.memoryHeapCount;
		++i)
	{
		const auto& heap =
			info.memoryProperties.memoryHeaps[i];

		const bool deviceLocal =
			(heap.flags &
				VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;

		std::println(
			"Heap {}: {:.2f} GiB, device local: {}",
			i,
			static_cast<double>(heap.size) / bytesPerGiB,
			deviceLocal
		);
	}

	std::println("\nMemory Types");
	std::println("--------------------------");

	for (std::uint32_t i = 0;
		i < info.memoryProperties.memoryTypeCount;
		++i)
	{
		const auto& type =
			info.memoryProperties.memoryTypes[i];

		std::println(
			"Type {}: heap {}, flags {:#x}",
			i,
			type.heapIndex,
			type.propertyFlags
		);
	}

	printCapabilities(context->capabilities());
	printCooperativeMatrices(context->capabilities());

	std::println("\nLogical Device");
	std::println("--------------------------");

	std::println(
		"Device created: {}",
		context->device() != VK_NULL_HANDLE
	);

	std::println(
		"Compute queue acquired: {}",
		context->computeQueue() != VK_NULL_HANDLE
	);

	std::println(
		"Queue family: {}",
		context->computeQueueFamilyIndex()
	);

	std::println("Requested queue count: 1");

	std::println("Enabled device features:");
	std::println("  Synchronization2");
	std::println("  Maintenance4");

	std::println("Enabled device extensions: 0");

	std::println("\nCommand Submission");
	std::println("--------------------------");

	std::println(
		"Command pool created: {}",
		context->commandPool() != VK_NULL_HANDLE
	);

	const auto submissionResult =
		testCommandSubmission(*context);

	if (!submissionResult)
	{
		std::println(
			stderr,
			"Command submission failed: {}",
			static_cast<int>(
				submissionResult.error()
				)
		);

		return EXIT_FAILURE;
	}

	std::println("Command buffer submitted successfully.");
	std::println("Fence wait completed.");
	std::println("Command submission smoke test passed.");

	const auto bufferResult =
		testBufferCreation(*context);

	if (!bufferResult)
	{
		std::println(
			stderr,
			"Buffer creation test failed: {}",
			static_cast<int>(bufferResult.error())
		);

		return EXIT_FAILURE;
	}

	std::println("Buffer creation test passed.");

	const auto transferResult =
		testBufferDataTransfer(*context);

	if (!transferResult)
	{
		std::println(
			stderr,
			"Buffer data transfer test failed: {}",
			static_cast<int>(
				transferResult.error()
				)
		);

		return EXIT_FAILURE;
	}

	std::println("Buffer data transfer test passed.");

	const auto pipelineResult =
		testComputePipeline(*context);

	if (!pipelineResult)
	{
		std::println(
			stderr,
			"Compute pipeline test failed: {}",
			static_cast<int>(
				pipelineResult.error()
				)
		);

		return EXIT_FAILURE;
	}

	std::println("Compute pipeline test passed.");

	const auto matmulResult =
		testGpuMatMul(*context);

	if (!matmulResult)
	{
		std::println(
			stderr,
			"GPU MatMul failed: {}",
			static_cast<int>(matmulResult.error())
		);

		return EXIT_FAILURE;
	}

	std::println(
		"First GPU MatMul completed successfully."
	);

	return EXIT_SUCCESS;
}
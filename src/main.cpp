#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <print>

#include <gir/backend/vulkan/context.hpp>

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

	if (config.enableValidation)
	{
		const auto submitDebugMessage =
			reinterpret_cast<PFN_vkSubmitDebugUtilsMessageEXT>(
				vkGetInstanceProcAddr(
					context->instance(),
					"vkSubmitDebugUtilsMessageEXT"
				));

		if (!submitDebugMessage)
		{
			std::println(
				stderr,
				"Failed to load debug message function."
			);
			return EXIT_FAILURE;
		}

		const VkDebugUtilsMessengerCallbackDataEXT message
		{
			.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
			.pMessageIdName = "GIR.DebugTest",
			.pMessage = "Debug messenger verification successful."
		};

		submitDebugMessage(
			context->instance(),
			VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
			VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT,
			&message
		);
	}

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

	return EXIT_SUCCESS;
}
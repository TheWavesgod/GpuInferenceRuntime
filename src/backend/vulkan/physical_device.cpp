#include <gir/backend/vulkan/physical_device.hpp>

#include <optional>
#include <vector>

namespace gir::vulkan
{
	namespace
	{
		[[nodiscard]]
		auto enumeratePhysicalDevices(VkInstance instance)
			-> std::expected<std::vector<VkPhysicalDevice>, VkResult>
		{
			std::vector<VkPhysicalDevice> devices;

			for (;;)
			{
				std::uint32_t count;

				auto result = vkEnumeratePhysicalDevices(
					instance, &count, nullptr);

				if (result != VK_SUCCESS)
					return std::unexpected{ result };

				if (count == 0)
					return devices;
			
				devices.resize(count);

				result = vkEnumeratePhysicalDevices(
					instance, &count, devices.data());

				if (result == VK_INCOMPLETE)
					continue;

				if (result != VK_SUCCESS)
					return std::unexpected{ result };
			
				devices.resize(count);
				return devices;
			}
		}

		struct QueueFamilySelection
		{
			std::uint32_t index{};
			VkQueueFamilyProperties properties{};
		};

		[[nodiscard]]
		auto selectComputeQueueFamily(VkPhysicalDevice device)
			-> std::optional<QueueFamilySelection>
		{
			std::uint32_t count{};
			vkGetPhysicalDeviceQueueFamilyProperties2(
				device, &count, nullptr);

			if (count == 0)
				return std::nullopt;
		
			std::vector<VkQueueFamilyProperties2> families(
				count,
				VkQueueFamilyProperties2
				{
					.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2
				});

			vkGetPhysicalDeviceQueueFamilyProperties2(
				device, &count, families.data());

			std::optional<QueueFamilySelection> selected;

			for (std::uint32_t i = 0; i < count; ++i)
			{
				const auto& properties = families[i].queueFamilyProperties;

				const bool supportsCompute = (properties.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
				const bool supportsGraphics = (properties.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;

				const bool supportsTimestamp = properties.timestampValidBits != 0;

				if (!supportsCompute || !supportsTimestamp ||
					properties.queueCount == 0)
					continue;

				const QueueFamilySelection candidate
				{
					.index = i,
					.properties = properties
				};

				if (!supportsGraphics)
					return candidate;

				if (!selected)
					selected = candidate;
			}

			return selected;
		}

		[[nodiscard]]
		auto queryDeviceInfo(VkPhysicalDevice device)
			-> std::optional<PhysicalDeviceInfo>
		{
			VkPhysicalDeviceProperties2 properties
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
			};

			vkGetPhysicalDeviceProperties2(device, &properties);

			const auto apiVersion = properties.properties.apiVersion;

			if (apiVersion < VK_API_VERSION_1_4)
				return std::nullopt;

			// Required by the runtime's synchronization model.
			VkPhysicalDeviceVulkan13Features features13
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
			};

			VkPhysicalDeviceFeatures2 features
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
				.pNext = &features13
			};

			vkGetPhysicalDeviceFeatures2(device, &features);

			if (!features13.synchronization2 ||
				!features13.maintenance4)
				return std::nullopt;

			const auto queueFamily = selectComputeQueueFamily(device);
			if (!queueFamily)
				return std::nullopt;

			VkPhysicalDeviceMemoryProperties2 memoryProperties
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2
			};
			vkGetPhysicalDeviceMemoryProperties2(device, &memoryProperties);

			return PhysicalDeviceInfo{
				.handle = device,
				.properties = properties.properties,
				.memoryProperties = memoryProperties.memoryProperties,
				.computeQueueFamilyIndex = queueFamily->index,
				.computeQueueProperties = queueFamily->properties };
		}

		[[nodiscard]]
		constexpr auto deviceScore(VkPhysicalDeviceType type) noexcept
			-> int
		{
			switch (type)
			{
			case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
				return 1000;

			case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
				return 500;

			case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
				return 250;

			case VK_PHYSICAL_DEVICE_TYPE_CPU:
				return 100;

			default:
				return 0;
			}
		}
	}

	auto selectPhysicalDevice(VkInstance instance)
		-> std::expected<PhysicalDeviceInfo, VkResult>
	{
		const auto devices = enumeratePhysicalDevices(instance);
		if (!devices)
			return std::unexpected{ devices.error() };

		std::optional<PhysicalDeviceInfo> selected;
		int bestScore = -1;
		for (const auto device : *devices)
		{
			const auto candidate = queryDeviceInfo(device);
			if (!candidate)
				continue;

			const auto score = deviceScore(candidate->properties.deviceType);
			if (score > bestScore)
			{
				bestScore = score;
				selected = candidate;
			}
		}

		if (!selected)
			return std::unexpected{ VK_ERROR_FEATURE_NOT_PRESENT };

		return *selected;
	}
}
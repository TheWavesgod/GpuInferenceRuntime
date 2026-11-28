#pragma once

#include <cstdint>
#include <expected>

#include <vulkan/vulkan.h>

namespace gir::vulkan
{
	struct PhysicalDeviceInfo
	{
		VkPhysicalDevice handle{ VK_NULL_HANDLE };

		VkPhysicalDeviceProperties properties{};

		VkPhysicalDeviceMemoryProperties memoryProperties{};

		std::uint32_t computeQueueFamilyIndex{};

		VkQueueFamilyProperties computeQueueProperties{};
	};

	[[nodiscard]]
	auto selectPhysicalDevice(VkInstance instance)
		-> std::expected<PhysicalDeviceInfo, VkResult>;
} // namespace gir::vulkan
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>

namespace gir::vulkan
{

	struct DeviceCapabilities
	{
		// Core Vulkan features
		bool synchronization2{};
		bool maintenance4{};

		bool shaderFloat16{};
		bool shaderInt8{};
		bool storageBuffer16BitAccess{};

		// Subgroup capabilities
		std::uint32_t subgroupSize{};
		std::uint32_t minSubgroupSize{};
		std::uint32_t maxSubgroupSize{};

		VkShaderStageFlags subgroupSupportedStages{};
		VkSubgroupFeatureFlags subgroupSupportedOperations{};

		bool subgroupSizeControl{};
		bool computeFullSubgroups{};

		// Cooperative matrix capabilities
		bool cooperativeMatrix{};
		bool cooperativeMatrixRobustBufferAccess{};

		VkShaderStageFlags cooperativeMatrixSupportedStages{};

		// NVIDIA cooperative matrix 2
		bool cooperativeMatrixWorkgroupScope{};
		bool cooperativeMatrixFlexibleDimensions{};
		bool cooperativeMatrixReductions{};
		bool cooperativeMatrixConversions{};
		bool cooperativeMatrixPerElementOperations{};
		bool cooperativeMatrixTensorAddressing{};
		bool cooperativeMatrixBlockLoads{};

		// Extension support
		std::vector<std::string> extensions;

		// Supported matrix configurations
		std::vector<VkCooperativeMatrixPropertiesKHR>
			cooperativeMatrixProperties;

		[[nodiscard]]
		auto supportsExtension(std::string_view name) const noexcept -> bool;
	};

	[[nodiscard]]
	auto queryDeviceCapabilities(VkInstance instance, VkPhysicalDevice physicalDevice)
		-> std::expected<DeviceCapabilities, VkResult>;

} // namespace gir::vulkan
#include <gir/backend/vulkan/device_capabilities.hpp>

#include <algorithm>
#include <utility>

#include "enumerate.hpp"

namespace gir::vulkan
{
	namespace
	{
		[[nodiscard]]
		auto enumerateDeviceExtensions(VkPhysicalDevice physicalDevice)
			-> std::expected<std::vector<std::string>, VkResult>
		{
			auto properties = detail::enumerate<VkExtensionProperties>(
				[physicalDevice](auto* count, auto* data)
				{
					return vkEnumerateDeviceExtensionProperties(
						physicalDevice, nullptr, count, data);
				}
			);

			if (!properties)
				return std::unexpected{ properties.error() };

			std::vector<std::string> extensions;
			extensions.reserve(properties->size());

			for (const auto& property : *properties)
			{
				extensions.emplace_back(property.extensionName);
			}
			return extensions;
		}

		void queryFeatures(VkPhysicalDevice physicalDevice,
			DeviceCapabilities& capabilities)
		{
			VkPhysicalDeviceVulkan11Features features11
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
			};

			VkPhysicalDeviceVulkan12Features features12
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
			};

			VkPhysicalDeviceVulkan13Features features13
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
			};

			VkPhysicalDeviceVulkan14Features features14
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES
			};

			VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrixFeatures
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
			};

			VkPhysicalDeviceCooperativeMatrix2FeaturesNV matrix2Features
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV
			};

			// Core feature chain
			features11.pNext = &features12;
			features12.pNext = &features13;
			features13.pNext = &features14;

			const bool hasCooperativeMatrix = capabilities.supportsExtension(
				VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

			const bool hasCooperativeMatrix2 = capabilities.supportsExtension(
				VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);

			// Optional extension features
			if (hasCooperativeMatrix)
			{
				features14.pNext = &matrixFeatures;

				if (hasCooperativeMatrix2)
					matrixFeatures.pNext = &matrix2Features;
			}

			VkPhysicalDeviceFeatures2 features
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
				.pNext = &features11
			};

			vkGetPhysicalDeviceFeatures2(physicalDevice, &features);

			// Extract core features
			capabilities.storageBuffer16BitAccess =
				features11.storageBuffer16BitAccess == VK_TRUE;

			capabilities.shaderFloat16 =
				features12.shaderFloat16 == VK_TRUE;

			capabilities.shaderInt8 =
				features12.shaderInt8 == VK_TRUE;

			capabilities.synchronization2 =
				features13.synchronization2 == VK_TRUE;

			capabilities.maintenance4 =
				features13.maintenance4 == VK_TRUE;

			capabilities.subgroupSizeControl =
				features13.subgroupSizeControl == VK_TRUE;

			capabilities.computeFullSubgroups =
				features13.computeFullSubgroups == VK_TRUE;

			// Cooperative matrix
			capabilities.cooperativeMatrix =
				matrixFeatures.cooperativeMatrix == VK_TRUE;

			capabilities.cooperativeMatrixRobustBufferAccess =
				matrixFeatures.cooperativeMatrixRobustBufferAccess == VK_TRUE;

			// NVIDIA cooperative matrix 2
			capabilities.cooperativeMatrixWorkgroupScope =
				matrix2Features.cooperativeMatrixWorkgroupScope == VK_TRUE;

			capabilities.cooperativeMatrixFlexibleDimensions =
				matrix2Features.cooperativeMatrixFlexibleDimensions == VK_TRUE;

			capabilities.cooperativeMatrixReductions =
				matrix2Features.cooperativeMatrixReductions == VK_TRUE;

			capabilities.cooperativeMatrixConversions =
				matrix2Features.cooperativeMatrixConversions == VK_TRUE;

			capabilities.cooperativeMatrixPerElementOperations =
				matrix2Features.cooperativeMatrixPerElementOperations == VK_TRUE;

			capabilities.cooperativeMatrixTensorAddressing =
				matrix2Features.cooperativeMatrixTensorAddressing == VK_TRUE;

			capabilities.cooperativeMatrixBlockLoads =
				matrix2Features.cooperativeMatrixBlockLoads == VK_TRUE;
		}

		void queryProperties(VkPhysicalDevice physicalDevice,
			DeviceCapabilities& capabilities)
		{
			VkPhysicalDeviceSubgroupProperties subgroup
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
			};

			VkPhysicalDeviceVulkan13Properties properties13
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES
			};

			VkPhysicalDeviceCooperativeMatrixPropertiesKHR matrix
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR
			};

			subgroup.pNext = &properties13;

			if (capabilities.cooperativeMatrix)
			{
				properties13.pNext = &matrix;
			}

			VkPhysicalDeviceProperties2 properties
			{
				.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
				.pNext = &subgroup
			};

			vkGetPhysicalDeviceProperties2(
				physicalDevice, &properties);

			capabilities.subgroupSize =
				subgroup.subgroupSize;

			capabilities.subgroupSupportedStages =
				subgroup.supportedStages;

			capabilities.subgroupSupportedOperations =
				subgroup.supportedOperations;

			capabilities.minSubgroupSize =
				properties13.minSubgroupSize;

			capabilities.maxSubgroupSize =
				properties13.maxSubgroupSize;

			capabilities.cooperativeMatrixSupportedStages =
				matrix.cooperativeMatrixSupportedStages;
		}

		[[nodiscard]]
		auto enumerateCooperativeMatrices(
			VkInstance instance, VkPhysicalDevice physicalDevice)
			-> std::expected<std::vector<VkCooperativeMatrixPropertiesKHR>, VkResult>
		{
			const auto enumerateProperties =
				reinterpret_cast<
				PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
					vkGetInstanceProcAddr(
						instance,
						"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"
					));

			if (!enumerateProperties)
				return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

			return detail::enumerate<VkCooperativeMatrixPropertiesKHR>(
				[physicalDevice, enumerateProperties](auto* count, auto* data)
				{
					return enumerateProperties(physicalDevice, count, data);
				},
				VkCooperativeMatrixPropertiesKHR{
					.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR
				});
		}
	}

	auto DeviceCapabilities::supportsExtension(
		std::string_view name) const noexcept -> bool
	{
		return std::ranges::any_of(
			extensions,
			[name](const std::string& extension)
			{
				return extension == name;
			});
	}

	auto queryDeviceCapabilities(VkInstance instance, VkPhysicalDevice physicalDevice)
		-> std::expected<DeviceCapabilities, VkResult>
	{
		DeviceCapabilities capabilities;

		auto extensions = enumerateDeviceExtensions(physicalDevice);
		if (!extensions)
			return std::unexpected{ extensions.error() };

		capabilities.extensions = std::move(*extensions);
		
		queryFeatures(physicalDevice, capabilities);
		queryProperties(physicalDevice, capabilities);

		if (capabilities.cooperativeMatrix)
		{
			auto matrixProperties =
				enumerateCooperativeMatrices(
					instance,
					physicalDevice
				);

			if (!matrixProperties)
				return std::unexpected{ matrixProperties.error() };

			capabilities.cooperativeMatrixProperties =
				std::move(*matrixProperties);
		}

		return capabilities;
	}
} // namespace gir::vulkan

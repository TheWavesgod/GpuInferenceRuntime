#pragma once

#include <expected>
#include <vulkan/vulkan.h>

#include <gir/backend/vulkan/physical_device.hpp>
#include <gir/backend/vulkan/device_capabilities.hpp>

namespace gir::vulkan
{
	struct VulkanContextCreateInfo
	{
		bool enableValidation = true;
		bool enableSynchronizationValidation = true;
	};

	class VulkanContext final
	{
	public:
		[[nodiscard]]
		static auto create(const VulkanContextCreateInfo& config = {}) 
			-> std::expected<VulkanContext, VkResult>;

		~VulkanContext();

		// Non-copyable
		VulkanContext(const VulkanContext&) = delete;
		auto operator=(const VulkanContext&) -> VulkanContext& = delete;

		// Move-only ownership
		// Move constructor is used to transfer the context from factory to std::expected object etc..
		VulkanContext(VulkanContext&& other) noexcept;

		// no move assignment means use new one to replace the old one
		// as the old one already exists, need extra care to be taken 
		auto operator=(VulkanContext&& other) noexcept -> VulkanContext& = delete;
		
		[[nodiscard]]
		auto instance() const noexcept -> VkInstance { return m_instance; }

		[[nodiscard]]
		auto physicalDevice() const noexcept
			-> VkPhysicalDevice 
		{
			return m_physicalDeviceInfo.handle;
		}

		[[nodiscard]]
		auto physicalDeviceInfo() const noexcept
			-> const PhysicalDeviceInfo&
		{
			return m_physicalDeviceInfo;
		}

		[[nodiscard]]
		auto computeQueueFamilyIndex() const noexcept
			-> std::uint32_t
		{
			return m_physicalDeviceInfo.computeQueueFamilyIndex;
		}

		[[nodiscard]]
		auto capabilities() const noexcept
			-> const DeviceCapabilities&
		{
			return m_capabilities;
		}

		[[nodiscard]]
		auto device() const noexcept 
			-> VkDevice
		{
			return m_device;
		}

		[[nodiscard]]
		auto computeQueue() const noexcept 
			-> VkQueue
		{
			return m_computeQueue;
		}

		[[nodiscard]]
		auto commandPool() const noexcept 
			-> VkCommandPool
		{
			return m_commandPool;
		}

	private:
		[[nodiscard]]
		auto createLogicalDevice()
			-> std::expected<void, VkResult>;

		[[nodiscard]]
		auto createCommandPool()
			-> std::expected<void, VkResult>;

	private:
		explicit VulkanContext(VkInstance instance) noexcept;

		VkInstance m_instance{ VK_NULL_HANDLE };

		PhysicalDeviceInfo m_physicalDeviceInfo{};
		DeviceCapabilities m_capabilities{};

		VkDevice m_device{ VK_NULL_HANDLE };
		VkQueue m_computeQueue{ VK_NULL_HANDLE };

		VkCommandPool m_commandPool{ VK_NULL_HANDLE };

		VkDebugUtilsMessengerEXT m_debugMessenger{ VK_NULL_HANDLE };

		PFN_vkDestroyDebugUtilsMessengerEXT
			m_destroyDebugMessenger{ nullptr };
	};
} // namespace gir::vulkan

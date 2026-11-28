#pragma once

#include <expected>
#include <vulkan/vulkan.h>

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

	private:
		explicit VulkanContext(VkInstance instance) noexcept;

		VkInstance m_instance{ VK_NULL_HANDLE };

		VkDebugUtilsMessengerEXT m_debugMessenger{ VK_NULL_HANDLE };

		PFN_vkDestroyDebugUtilsMessengerEXT
			m_destroyDebugMessenger{ nullptr };
	};
} // namespace gir::vulkan

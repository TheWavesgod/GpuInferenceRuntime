#pragma once

#include <expected>
#include <span>

#include <vulkan/vulkan.h>

namespace gir::vulkan
{
	class VulkanContext;
	class ComputePipeline;
	class Buffer;

	struct StorageBufferBinding
	{
		const Buffer* buffer{};
		VkDeviceSize offset{};
		VkDeviceSize range{ VK_WHOLE_SIZE };
	};

	class DescriptorSet final
	{
	public:
		[[nodiscard]]
		static auto create(const VulkanContext& context, 
			const ComputePipeline& pipeline, 
			std::span<const StorageBufferBinding> bindings)
			-> std::expected<DescriptorSet, VkResult>;
	
		~DescriptorSet() noexcept;

		DescriptorSet(const DescriptorSet&) = delete;
		auto operator=(const DescriptorSet&) -> DescriptorSet& = delete;

		DescriptorSet(DescriptorSet&& other) noexcept;
		auto operator=(DescriptorSet&& other) noexcept
			-> DescriptorSet&;

		[[nodiscard]]
		auto handle() const noexcept -> VkDescriptorSet
		{
			return m_set;
		}

	private:
		explicit DescriptorSet(VkDevice device) noexcept;

		void release() noexcept;

	private:
		VkDevice m_device{ VK_NULL_HANDLE };
		VkDescriptorPool m_pool{ VK_NULL_HANDLE };
		VkDescriptorSet m_set{ VK_NULL_HANDLE };
	};
} // namespace gir::vulkan
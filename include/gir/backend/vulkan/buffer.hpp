#pragma once

#include <cstdint>
#include <expected>

#include <vulkan/vulkan.h>

namespace gir::vulkan
{
	class VulkanContext;

	struct BufferDescriptor
	{
		VkDeviceSize size{};
		VkBufferUsageFlags usage{};
		VkMemoryPropertyFlags requiredMemoryProperties{};
		VkMemoryPropertyFlags preferredMemoryProperties{};
	};

	class Buffer final
	{
	public:
		[[nodiscard]]
		static auto create(const VulkanContext& context,
			const BufferDescriptor& desc)
			-> std::expected<Buffer, VkResult>;

		~Buffer() noexcept;

		// Non-copyable
		Buffer(const Buffer&) = delete;
		auto operator=(const Buffer&)
			-> Buffer & = delete;

		// Move-only resource ownership
		Buffer(Buffer&& other) noexcept;
		auto operator=(Buffer&& other) noexcept
			-> Buffer&;

		[[nodsicard]]
		auto handle() const noexcept
			-> VkBuffer
		{
			return m_buffer;
		}

        [[nodiscard]]
        auto size() const noexcept -> VkDeviceSize
        {
            return m_size;
        }

        [[nodiscard]]
        auto allocationSize() const noexcept -> VkDeviceSize
        {
            return m_allocationSize;
        }

        [[nodiscard]]
        auto alignment() const noexcept -> VkDeviceSize
        {
            return m_alignment;
        }

        [[nodiscard]]
        auto memoryTypeIndex() const noexcept
            -> std::uint32_t
        {
            return m_memoryTypeIndex;
        }

        [[nodiscard]]
        auto memoryProperties() const noexcept
            -> VkMemoryPropertyFlags
        {
            return m_memoryProperties;
        }

        [[nodiscard]]
        auto isHostVisible() const noexcept -> bool
        {
            return (m_memoryProperties &
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        }

        [[nodiscard]]
        auto isHostCoherent() const noexcept -> bool
        {
            return (m_memoryProperties &
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        }

    private:
        void release() noexcept;

	private:
        explicit Buffer(VkDevice device) noexcept;

        VkDevice m_device{ VK_NULL_HANDLE };

		VkBuffer m_buffer{ VK_NULL_HANDLE };
        VkDeviceMemory m_deviceMemory{ VK_NULL_HANDLE };
        
        VkDeviceSize m_size{};
        VkDeviceSize m_allocationSize{};
        VkDeviceSize m_alignment{};

        std::uint32_t m_memoryTypeIndex{};
        VkMemoryPropertyFlags m_memoryProperties{};
	};
}
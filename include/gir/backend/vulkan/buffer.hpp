#pragma once

#include <cstdint>
#include <expected>
#include <cstddef>
#include <span>
#include <type_traits>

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

    // The caller must ensure that no conflicting GPU
    // accesses are pending before host reads or writes.
    //
    // This class does not perform GPU synchronization.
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

		[[nodiscard]]
		auto handle() const noexcept
			-> VkBuffer
		{
			return m_buffer;
		}

		[[nodiscard]]
		auto usage() const noexcept -> VkBufferUsageFlags
		{
			return m_usage;
		}

		[[nodiscard]]
		auto device() const noexcept -> VkDevice
		{
			return m_device;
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
        auto isHostVisible() const noexcept 
            -> bool
        {
            return (m_memoryProperties &
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        }

        [[nodiscard]]
        auto isHostCoherent() const noexcept 
            -> bool
        {
            return (m_memoryProperties &
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        }

        [[nodiscard]]
        auto isMapped() const noexcept
            -> bool
        {
            return m_mappedData != nullptr;
        }

        [[nodiscard]]
        auto uploadBytes(std::span<const std::byte> data,
            VkDeviceSize offset = 0)
            -> std::expected<void, VkResult>;

        [[nodiscard]]
        auto downloadBytes(std::span<std::byte> data,
            VkDeviceSize offset = 0)
            -> std::expected<void, VkResult>;

        template<typename T> 
            requires std::is_trivially_copyable_v<T>
        [[nodiscard]]
        auto upload(std::span<const T> data,
            VkDeviceSize offset = 0)
            -> std::expected<void, VkResult>
        {
            return uploadBytes(std::as_bytes(data), offset);
        }

		template<typename T> 
            requires (std::is_trivially_copyable_v<T> 
                        && !std::is_const_v<T>)
        [[nodiscard]]
        auto download(std::span<T> data,
            VkDeviceSize offset = 0)
            -> std::expected<void, VkResult>
        {
            return downloadBytes(std::as_writable_bytes(data), offset);
        }

    private:
        void release() noexcept;

		[[nodiscard]]
		auto mapMemory()
			-> std::expected<void, VkResult>;

        void unmapMemory() noexcept;

        [[nodiscard]]
        auto flush(VkDeviceSize offset, VkDeviceSize size)
            -> std::expected<void, VkResult>;

        [[nodiscard]]
        auto invalidate(VkDeviceSize offset, VkDeviceSize size)
            -> std::expected<void, VkResult>;

        [[nodiscard]]
        auto makeMappedMemoryRange(VkDeviceSize offset, VkDeviceSize size) const noexcept
            -> VkMappedMemoryRange;

	private:
        explicit Buffer(VkDevice device) noexcept;

        VkDevice m_device{ VK_NULL_HANDLE };

		VkBuffer m_buffer{ VK_NULL_HANDLE };
        VkDeviceMemory m_deviceMemory{ VK_NULL_HANDLE };
        
        VkDeviceSize m_size{};
        VkDeviceSize m_allocationSize{};
        VkDeviceSize m_alignment{};
        VkDeviceSize m_nonCoherentAtomSize{ 1 };

        std::uint32_t m_memoryTypeIndex{};
        VkMemoryPropertyFlags m_memoryProperties{};

        std::byte* m_mappedData{ nullptr };
	
        VkBufferUsageFlags m_usage{};
    };
}
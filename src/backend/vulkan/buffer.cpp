#include <gir/backend/vulkan/buffer.hpp>
#include <gir/backend/vulkan/context.hpp>

#include <bit>
#include <optional>
#include <utility>

namespace gir::vulkan
{
	namespace
	{
		[[nodiscard]]
		auto selectMemoryType(
			const VkPhysicalDeviceMemoryProperties& properties,
			std::uint32_t memoryTypeBits,
			VkMemoryPropertyFlags required,
			VkMemoryPropertyFlags preferred) noexcept
			-> std::optional<std::uint32_t>
		{
			std::optional<std::uint32_t> selected;

			int bestScore = -1;

			for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i)
			{
				const bool compatible = (memoryTypeBits
					& (std::uint32_t{ 1 } << i)) != 0;

				if (!compatible)
					continue;

				const auto flags = properties.memoryTypes[i].propertyFlags;

				constexpr VkMemoryPropertyFlags excluded =
					VK_MEMORY_PROPERTY_PROTECTED_BIT |
					VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
					VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD;

				if ((flags & excluded) != 0)
					continue;

				const bool satisfiesRequired =
					(flags & required) == required;

				if (!satisfiesRequired)
					continue;

				const int score = std::popcount(flags & preferred);
				if (score > bestScore)
				{
					bestScore = score;
					selected = i;
				}
			}
			return selected;
		}
	}

	Buffer::Buffer(VkDevice device) noexcept
		: m_device(device)
	{
	}

	Buffer::~Buffer() noexcept
	{
		release();
	}

	Buffer::Buffer(Buffer&& other) noexcept
		: m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
		, m_buffer(std::exchange(other.m_buffer, VK_NULL_HANDLE))
		, m_deviceMemory(std::exchange(other.m_deviceMemory, VK_NULL_HANDLE))
		, m_size(std::exchange(other.m_size, 0))
		, m_allocationSize(std::exchange(other.m_allocationSize, 0))
		, m_alignment(std::exchange(other.m_alignment, 0))
		, m_memoryTypeIndex(std::exchange(other.m_memoryTypeIndex, 0))
		, m_memoryProperties(std::exchange(other.m_memoryProperties, 0))
	{
	}

	auto Buffer::operator=(Buffer&& other) noexcept
		-> Buffer&
	{
		if (this == &other)
			return *this;

		release();

		m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
		m_buffer = std::exchange(other.m_buffer, VK_NULL_HANDLE);
		m_deviceMemory = std::exchange(other.m_deviceMemory, VK_NULL_HANDLE);
		m_size = std::exchange(other.m_size, 0);
		m_allocationSize = std::exchange(other.m_allocationSize, 0);
		m_alignment = std::exchange(other.m_alignment, 0);
		m_memoryTypeIndex = std::exchange(other.m_memoryTypeIndex, 0);
		m_memoryProperties = std::exchange(other.m_memoryProperties, 0);

		return *this;
	}

	auto Buffer::create(const VulkanContext& context,
		const BufferDescriptor& desc)
		-> std::expected<Buffer, VkResult>
	{
		if (desc.size == 0 || desc.usage == 0)
			return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

		Buffer buffer(context.device());
		buffer.m_size = desc.size;
		
		// 1. Create buffer resource
		const VkBufferCreateInfo bufferInfo
		{
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = desc.size,
			.usage = desc.usage,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE
		};

		VkBuffer handle{ VK_NULL_HANDLE };
		auto result = vkCreateBuffer(context.device(), 
			&bufferInfo, nullptr, &buffer.m_buffer);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		// 2. Query memory requirements
		VkMemoryDedicatedRequirements dedicatedRequirements
		{
			.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS
		};

		VkMemoryRequirements2 requirements
		{
			.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
			.pNext = &dedicatedRequirements
		};

		const VkBufferMemoryRequirementsInfo2 requirementsInfo
		{
			 .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
			 .buffer = buffer.m_buffer
		};

		vkGetBufferMemoryRequirements2(buffer.m_device, &requirementsInfo, &requirements);

		const auto& memoryRequirements =
			requirements.memoryRequirements;

		buffer.m_allocationSize = memoryRequirements.size;
		buffer.m_alignment = memoryRequirements.alignment;

		// 3. Select compatible memory type
		const auto& memoryProperties =
			context.physicalDeviceInfo().memoryProperties;

		const auto memoryType = selectMemoryType(memoryProperties, 
			memoryRequirements.memoryTypeBits,
			desc.requiredMemoryProperties, 
			desc.preferredMemoryProperties);

		if (!memoryType)
			return std::unexpected{ VK_ERROR_FEATURE_NOT_PRESENT };

		buffer.m_memoryTypeIndex = *memoryType;
		buffer.m_memoryProperties = memoryProperties.memoryTypes[*memoryType].propertyFlags;

		// 4. Allocate memory
		const VkMemoryDedicatedAllocateInfo dedicatedInfo
		{
			.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
			.buffer = buffer.m_buffer
		};

		const bool useDedicatedAllocation =
			dedicatedRequirements.requiresDedicatedAllocation ||
			dedicatedRequirements.prefersDedicatedAllocation;

		const VkMemoryAllocateInfo allocateInfo
		{
			.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
			.pNext = useDedicatedAllocation
				? &dedicatedInfo
				: nullptr,
			.allocationSize = memoryRequirements.size,
			.memoryTypeIndex = *memoryType
		};

		VkDeviceMemory memory{ VK_NULL_HANDLE };
		result = vkAllocateMemory(buffer.m_device,
			&allocateInfo, nullptr, &memory);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		buffer.m_deviceMemory = memory;

		// 5. Bind resource to memory
		result = vkBindBufferMemory(buffer.m_device,
			buffer.m_buffer, buffer.m_deviceMemory, 0);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		return buffer;
	}

	void Buffer::release() noexcept
	{
		if (m_buffer != VK_NULL_HANDLE)
			vkDestroyBuffer(m_device, m_buffer, nullptr);

		if (m_deviceMemory != VK_NULL_HANDLE)
			vkFreeMemory(m_device, m_deviceMemory, nullptr);

		m_buffer = VK_NULL_HANDLE;
		m_deviceMemory = VK_NULL_HANDLE;
		m_device = VK_NULL_HANDLE;

		m_size = 0;
		m_allocationSize = 0;
		m_alignment = 0;

		m_memoryTypeIndex = 0;
		m_memoryProperties = 0;
	}
} // namespace gir::vulkan
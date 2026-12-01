#include <gir/backend/vulkan/descriptor_set.hpp>

#include <gir/backend/vulkan/context.hpp>
#include <gir/backend/vulkan/compute_pipeline.hpp>
#include <gir/backend/vulkan/buffer.hpp>

#include <cstdint>
#include <utility>
#include <vector>

namespace gir::vulkan
{
	DescriptorSet::DescriptorSet(VkDevice device) noexcept
		: m_device(device)
	{
	}

	DescriptorSet::~DescriptorSet() noexcept
	{
		release();
	}

	DescriptorSet::DescriptorSet(
		DescriptorSet&& other) noexcept
		: m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
		, m_pool(std::exchange(other.m_pool, VK_NULL_HANDLE))
		, m_set(std::exchange(other.m_set, VK_NULL_HANDLE))
	{
	}

	auto DescriptorSet::operator=(
		DescriptorSet&& other) noexcept
		-> DescriptorSet&
	{
		if (this != &other)
		{
			release();

			m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
			m_pool = std::exchange(other.m_pool, VK_NULL_HANDLE);
			m_set = std::exchange(other.m_set, VK_NULL_HANDLE);
		}

		return *this;
	}

	auto DescriptorSet::create(const VulkanContext& context, 
		const ComputePipeline& pipeline, 
		std::span<const StorageBufferBinding> bindings)
		->std::expected<DescriptorSet, VkResult>
	{
		if (pipeline.device() != context.device() ||
			pipeline.handle() == VK_NULL_HANDLE || 
			bindings.size() != pipeline.storageBufferCount())
			return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

		const auto& limits = context.physicalDeviceInfo().properties.limits;
		
		std::vector<VkDescriptorBufferInfo> bufferInfos;
		bufferInfos.reserve(bindings.size());

		for (const auto& binding : bindings)
		{
			if(binding.buffer == nullptr)
				return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

			const auto& buffer = *binding.buffer;

			if (buffer.handle() == VK_NULL_HANDLE ||
				buffer.device() != context.device() ||
				!(buffer.usage() & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
				binding.offset >= buffer.size() ||
				binding.offset %
					limits.minStorageBufferOffsetAlignment != 0)
				return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

			const auto remainingSize = buffer.size() - binding.offset;

			const auto range = binding.range == VK_WHOLE_SIZE
				? remainingSize : binding.range;

			if (range == 0 || range > remainingSize || 
				range > limits.maxStorageBufferRange)
				return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

			bufferInfos.push_back(
				VkDescriptorBufferInfo {
					.buffer = buffer.handle(),
					.offset = binding.offset,
					.range = binding.range
				});
		}

		// Create Descriptor Pool
		DescriptorSet descriptor{ context.device() };

		const VkDescriptorPoolSize poolSize
		{
			.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = static_cast<std::uint32_t>(bindings.size())
		};

		const VkDescriptorPoolCreateInfo poolInfo
		{
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 1,
			.poolSizeCount = 1,
			.pPoolSizes = &poolSize
		};

		VkDescriptorPool pool{ VK_NULL_HANDLE };

		auto result = vkCreateDescriptorPool(descriptor.m_device,
			&poolInfo, nullptr, &pool);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		descriptor.m_pool = pool;

		const auto layout = pipeline.descriptorSetLayout();

		const VkDescriptorSetAllocateInfo allocateInfo
		{
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = descriptor.m_pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &layout
		};

		result = vkAllocateDescriptorSets(descriptor.m_device,
			&allocateInfo, &descriptor.m_set);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };
		
		std::vector<VkWriteDescriptorSet> writes;
		writes.reserve(bufferInfos.size());
		for (std::uint32_t i = 0; i < bufferInfos.size(); ++i)
		{
			writes.push_back(
				VkWriteDescriptorSet{
					.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					.dstSet = descriptor.m_set,
					.dstBinding = i,
					.dstArrayElement = 0,
					.descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					.pBufferInfo = &bufferInfos[i]
				});
		}

		vkUpdateDescriptorSets(descriptor.m_device,
			static_cast<std::uint32_t>(writes.size()),
			writes.data(), 0, nullptr);

		return descriptor;
	}

	void DescriptorSet::release() noexcept
	{
		if (m_pool != VK_NULL_HANDLE)
			vkDestroyDescriptorPool(m_device,
				m_pool, nullptr);

		m_set = VK_NULL_HANDLE;
		m_pool = VK_NULL_HANDLE;
		m_device = VK_NULL_HANDLE;
	}
}
#include <gir/backend/vulkan/compute_pipeline.hpp>

#include <gir/backend/vulkan/context.hpp>

#include "spirv_loader.hpp"

#include <cstdio>
#include <utility>
#include <vector>

namespace gir::vulkan
{
	ComputePipeline::ComputePipeline(VkDevice device) noexcept
		: m_device(device)
	{
	}

	ComputePipeline::~ComputePipeline() noexcept
	{
		release();
	}

	ComputePipeline::ComputePipeline(ComputePipeline&& other) noexcept
		: m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
		, m_descriptorSetLayout(std::exchange(other.m_descriptorSetLayout, VK_NULL_HANDLE))
		, m_pipelineLayout(std::exchange(other.m_pipelineLayout, VK_NULL_HANDLE))
		, m_pipeline(std::exchange(other.m_pipeline, VK_NULL_HANDLE))
		, m_storageBufferCount(std::exchange(other.m_storageBufferCount, 0))
		, m_pushConstantSize(std::exchange(other.m_pushConstantSize, 0))
	{
	}

	auto ComputePipeline::operator=(ComputePipeline&& other) noexcept
		-> ComputePipeline&
	{
		if (this == &other)
			return *this;

		release();

		m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
		m_descriptorSetLayout = std::exchange(other.m_descriptorSetLayout, VK_NULL_HANDLE);
		m_pipelineLayout = std::exchange(other.m_pipelineLayout, VK_NULL_HANDLE);
		m_pipeline = std::exchange(other.m_pipeline, VK_NULL_HANDLE);
		m_storageBufferCount = std::exchange(other.m_storageBufferCount, 0);
		m_pushConstantSize = std::exchange(other.m_pushConstantSize, 0);

		return *this;
	}

	auto ComputePipeline::create(
		const VulkanContext& context,
		const ComputePipelineDescriptor desc)
		->std::expected<ComputePipeline, VkResult>
	{
		const auto& limits = context.physicalDeviceInfo().properties.limits;

		if (desc.entryPoint.empty()
			|| desc.storageBufferCount == 0
			|| desc.pushConstantSize % 4 != 0
			|| desc.pushConstantSize > limits.maxPushConstantsSize
			|| desc.storageBufferCount > limits.maxPerStageDescriptorStorageBuffers
			|| desc.storageBufferCount > limits.maxDescriptorSetStorageBuffers
			|| desc.storageBufferCount > limits.maxPerStageResources)
			return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };
		
		ComputePipeline pipeline{ context.device() };

		pipeline.m_storageBufferCount = desc.storageBufferCount;
		pipeline.m_pushConstantSize = desc.pushConstantSize;

		auto shaderCode = detail::loadSpirv(desc.shaderPath);
		if (!shaderCode)
		{
			std::fprintf(
				stderr,
				"SPIR-V loading failed. Error code: %d\n",
				static_cast<int>(shaderCode.error()));

			return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };
		}

		// Create Descriptor Set Layout
		std::vector<VkDescriptorSetLayoutBinding> bindings;
		bindings.reserve(desc.storageBufferCount);
		for (std::uint32_t i = 0; i < desc.storageBufferCount; ++i)
		{
			bindings.push_back(
				VkDescriptorSetLayoutBinding{
					.binding = i,
					.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
				});
		}

		const VkDescriptorSetLayoutCreateInfo descLayoutCreateInfo
		{
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = static_cast<std::uint32_t>(bindings.size()),
			.pBindings = bindings.data()
		};

		VkDescriptorSetLayout descriptorLayout{ VK_NULL_HANDLE };
		auto result = vkCreateDescriptorSetLayout(pipeline.m_device,
			&descLayoutCreateInfo, nullptr, &descriptorLayout);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		pipeline.m_descriptorSetLayout = descriptorLayout;

		// Create Pipeline Layout
		const VkPushConstantRange pcRange
		{
			.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
			.offset = 0,
			.size = desc.pushConstantSize
		};

		const bool hasPushConstants = desc.pushConstantSize != 0;

		const VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &pipeline.m_descriptorSetLayout,
			.pushConstantRangeCount = hasPushConstants ? 1u : 0u,
			.pPushConstantRanges = hasPushConstants
				? &pcRange : nullptr
		};

		VkPipelineLayout pipelineLayout{ VK_NULL_HANDLE };
		result = vkCreatePipelineLayout(pipeline.m_device,
			&pipelineLayoutCreateInfo, nullptr, &pipelineLayout);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		pipeline.m_pipelineLayout = pipelineLayout;

		// Create Shader Module
		const VkShaderModuleCreateInfo shaderInfo
		{
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = shaderCode->size() * sizeof(std::uint32_t),
			.pCode = shaderCode->data()
		};

		VkShaderModule shaderModule{ VK_NULL_HANDLE };
		result = vkCreateShaderModule(pipeline.m_device,
			&shaderInfo, nullptr, &shaderModule);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		// Create Compute Pipeline
		const VkPipelineShaderStageCreateInfo stageInfo
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = shaderModule,
			.pName = desc.entryPoint.c_str()
		};

		const VkComputePipelineCreateInfo pipelineCreateInfo
		{
			.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
			.stage = stageInfo,
			.layout = pipeline.m_pipelineLayout,
			.basePipelineIndex = -1
		};

		VkPipeline handle{ VK_NULL_HANDLE };

		result = vkCreateComputePipelines(pipeline.m_device,
			VK_NULL_HANDLE, 1, &pipelineCreateInfo, nullptr, &handle);
		
		// The shader module is no longer needed.
		vkDestroyShaderModule(pipeline.m_device,
			shaderModule, nullptr);

		// handover the handle before checking the result
		// creation might not return VK_SUCESS, but still create handle
		pipeline.m_pipeline = handle;

		if (result != VK_SUCCESS)
			return std::unexpected{ result };
		
		return pipeline;
	}

	void ComputePipeline::release() noexcept
	{
		if (m_pipeline != VK_NULL_HANDLE)
			vkDestroyPipeline(m_device, m_pipeline, nullptr);

		if (m_pipelineLayout != VK_NULL_HANDLE)
			vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
		
		if (m_descriptorSetLayout != VK_NULL_HANDLE)
			vkDestroyDescriptorSetLayout(m_device, m_descriptorSetLayout, nullptr);

		m_pipeline = VK_NULL_HANDLE;
		m_pipelineLayout = VK_NULL_HANDLE;
		m_descriptorSetLayout = VK_NULL_HANDLE;
		m_device = VK_NULL_HANDLE;

		m_storageBufferCount = 0;
		m_pushConstantSize = 0;
	}
}
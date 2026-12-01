#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>

#include <vulkan/vulkan.h>

namespace gir::vulkan
{
	class VulkanContext;

	struct ComputePipelineDescriptor
	{
		std::filesystem::path shaderPath;
		
		std::string entryPoint{ "main" };

		std::uint32_t storageBufferCount{};
		std::uint32_t pushConstantSize{};
	};

	class ComputePipeline final
	{
	public:
		[[nodiscard]]
		static auto create(
			const VulkanContext& context,
			const ComputePipelineDescriptor)
			-> std::expected<ComputePipeline, VkResult>;

		~ComputePipeline() noexcept;

		ComputePipeline(const ComputePipeline&) = delete;
		auto operator=(const ComputePipeline&) 
			-> ComputePipeline& = delete;

		ComputePipeline(ComputePipeline&& other) noexcept;
		auto operator=(ComputePipeline&& other) noexcept
			-> ComputePipeline&;

		[[nodiscard]]
		auto device() const noexcept -> VkDevice { return m_device; }

		[[nodiscard]]
		auto handle() const noexcept -> VkPipeline { return m_pipeline; }

		[[nodiscard]]
		auto layout() const noexcept -> VkPipelineLayout { return m_pipelineLayout; }

		[[nodiscard]]
		auto descriptorSetLayout() const noexcept -> VkDescriptorSetLayout { return m_descriptorSetLayout; }

		[[nodiscard]]
		auto storageBufferCount() const noexcept -> std::uint32_t { return m_storageBufferCount; }

		[[nodiscard]]
		auto pushConstantSize() const noexcept -> std::uint32_t { return m_pushConstantSize; }

	private:
		explicit ComputePipeline(VkDevice device) noexcept;

		void release() noexcept;

	private:
		VkDevice m_device{ VK_NULL_HANDLE };

		VkPipeline m_pipeline{ VK_NULL_HANDLE };
		VkDescriptorSetLayout m_descriptorSetLayout{ VK_NULL_HANDLE };
		VkPipelineLayout m_pipelineLayout{ VK_NULL_HANDLE };

		std::uint32_t m_storageBufferCount{};
		std::uint32_t m_pushConstantSize{};
	};
} // namespace gir::vulkan
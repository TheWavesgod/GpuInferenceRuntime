#pragma once

#include <expected>

#include <vulkan/vulkan.h>

namespace gir::vulkan
{

	class VulkanContext;

	class CommandContext final
	{
	public:
		[[nodiscard]]
		static auto create(const VulkanContext& context)
			-> std::expected<CommandContext, VkResult>;

		~CommandContext() noexcept;

		CommandContext(const CommandContext&) = delete;
		auto operator=(const CommandContext&)
			-> CommandContext& = delete;

		CommandContext(CommandContext&& other) noexcept;
		auto operator=(CommandContext&&)
			-> CommandContext& = delete;

		[[nodiscard]]
		auto begin() -> std::expected<void, VkResult>;

		[[nodiscard]]
		auto end() -> std::expected<void, VkResult>;

		[[nodiscard]]
		auto submit() -> std::expected<void, VkResult>;

		[[nodiscard]]
		auto wait() -> std::expected<void, VkResult>;

		[[nodiscard]]
		auto handle() const noexcept -> VkCommandBuffer
		{
			return m_commandBuffer;
		}

	private:
		enum class State
		{
			Idle,
			Recording,
			Executable,
			Pending,
			Failed
		};

		explicit CommandContext(
			const VulkanContext& context) noexcept;

		VkDevice m_device{ VK_NULL_HANDLE };

		VkQueue m_queue{ VK_NULL_HANDLE };

		VkCommandPool m_pool{ VK_NULL_HANDLE };

		VkCommandBuffer m_commandBuffer{ VK_NULL_HANDLE };

		VkFence m_fence{ VK_NULL_HANDLE };

		State m_state{ State::Idle };
	};

} // namespace gir::vulkan
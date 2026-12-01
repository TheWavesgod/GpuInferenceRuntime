#include <gir/backend/vulkan/command_context.hpp>
#include <gir/backend/vulkan/context.hpp>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>

namespace gir::vulkan
{

	CommandContext::CommandContext(const VulkanContext& context) noexcept
		: m_device(context.device())
		, m_queue(context.computeQueue())
		, m_pool(context.commandPool())
	{
	}

	CommandContext::~CommandContext() noexcept
	{
		if (m_state == State::Pending)
		{
			const auto result = vkDeviceWaitIdle(m_device);

			if (result != VK_SUCCESS &&
				result != VK_ERROR_DEVICE_LOST)
			{
				std::abort();
			}
		}

		if (m_commandBuffer != VK_NULL_HANDLE)
			vkFreeCommandBuffers(m_device,
				m_pool, 1, &m_commandBuffer);
		

		if (m_fence != VK_NULL_HANDLE)
			vkDestroyFence(m_device, m_fence, nullptr);
	}

	CommandContext::CommandContext(CommandContext&& other) noexcept
		: m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
		, m_queue(std::exchange(other.m_queue, VK_NULL_HANDLE))
		, m_pool(std::exchange(other.m_pool, VK_NULL_HANDLE))
		, m_commandBuffer(std::exchange(other.m_commandBuffer, VK_NULL_HANDLE))
		, m_fence(std::exchange(other.m_fence, VK_NULL_HANDLE))
		, m_state(std::exchange(other.m_state, State::Failed))
	{
	}

	auto CommandContext::create(const VulkanContext& context)
		-> std::expected<CommandContext, VkResult>
	{
		CommandContext commands{ context };

		const VkCommandBufferAllocateInfo allocateInfo
		{
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = commands.m_pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1
		};

		VkCommandBuffer commandBuffer{ VK_NULL_HANDLE };

		auto result = vkAllocateCommandBuffers(commands.m_device,
			&allocateInfo, &commandBuffer);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		commands.m_commandBuffer = commandBuffer;

		const VkFenceCreateInfo fenceInfo
		{
			.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
		};

		VkFence fence{ VK_NULL_HANDLE };

		result = vkCreateFence(commands.m_device,
			&fenceInfo, nullptr, &fence);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		commands.m_fence = fence;

		return commands;
	}

	auto CommandContext::begin() -> std::expected<void, VkResult>
	{
		if (m_state != State::Idle ||
			m_commandBuffer == VK_NULL_HANDLE)
			return std::unexpected{VK_ERROR_INITIALIZATION_FAILED};

		auto result = vkResetCommandBuffer(m_commandBuffer, 0);

		if (result != VK_SUCCESS)
		{
			m_state = State::Failed;
			return std::unexpected{ result };
		}

		const VkCommandBufferBeginInfo beginInfo
		{
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
		};

		result = vkBeginCommandBuffer(m_commandBuffer, &beginInfo);

		if (result != VK_SUCCESS)
		{
			m_state = State::Failed;
			return std::unexpected{ result };
		}

		m_state = State::Recording;
		return {};
	}

	auto CommandContext::end() -> std::expected<void, VkResult>
	{
		if (m_state != State::Recording)
			return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };
		
		const auto result = vkEndCommandBuffer(m_commandBuffer);
		if (result != VK_SUCCESS)
		{
			m_state = State::Failed;
			return std::unexpected{ result };
		}

		m_state = State::Executable;
		return {};
	}

	auto CommandContext::submit() -> std::expected<void, VkResult>
	{
		if (m_state != State::Executable)
			return std::unexpected{VK_ERROR_INITIALIZATION_FAILED};

		auto result = vkResetFences(m_device, 1, &m_fence);
		if (result != VK_SUCCESS)
		{
			m_state = State::Failed;
			return std::unexpected{ result };
		}

		const VkCommandBufferSubmitInfo commandInfo
		{
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
			.commandBuffer = m_commandBuffer,
			.deviceMask = 1
		};

		const VkSubmitInfo2 submitInfo
		{
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
			.commandBufferInfoCount = 1,
			.pCommandBufferInfos = &commandInfo
		};

		result = vkQueueSubmit2(m_queue,
			1, &submitInfo, m_fence);

		if (result != VK_SUCCESS)
		{
			m_state = State::Failed;

			// Conservative recovery for this initial runtime.
			const auto idleResult = vkDeviceWaitIdle(m_device);
			if (idleResult != VK_SUCCESS &&
				idleResult != VK_ERROR_DEVICE_LOST)
			{
				std::abort();
			}
			return std::unexpected{ result };
		}

		m_state = State::Pending;
		return {};
	}

	auto CommandContext::wait() -> std::expected<void, VkResult>
	{
		if (m_state != State::Pending)
			return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

		const auto result = vkWaitForFences(m_device,
			1, &m_fence, VK_TRUE,
			std::numeric_limits<std::uint64_t>::max());

		if (result == VK_ERROR_DEVICE_LOST)
		{
			m_state = State::Failed;
			return std::unexpected{ result };
		}

		if (result != VK_SUCCESS)
		{
			// Keep Pending: completion is not established.
			return std::unexpected{ result };
		}

		m_state = State::Idle;
		return {};
	}
} // namespace gir::vulkan
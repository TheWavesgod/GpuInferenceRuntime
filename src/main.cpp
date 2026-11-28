#include <cstdio>
#include <cstdlib>
#include <print>

#include <gir/backend/vulkan/context.hpp>

int main()
{
	std::println("GPU Inference Runtime");
	std::println("=====================");

	constexpr gir::vulkan::VulkanContextCreateInfo config
	{
		.enableValidation = GIR_ENABLE_VALIDATION != 0,
		.enableSynchronizationValidation = GIR_ENABLE_VALIDATION != 0
	};

	const auto context = gir::vulkan::VulkanContext::create(config);

	if (!context)
	{
		std::println(
			stderr,
			"Failed to create Vulkan context: {}",
			static_cast<int>(context.error())
		);

		return EXIT_FAILURE;
	}

	std::println("Vulkan instance created successfully.");
	std::println(
		"Validation: {}",
		config.enableValidation
		? "Enabled"
		: "Disabled"
	);

	std::println(
		"Synchronization validation: {}",
		config.enableValidation &&
		config.enableSynchronizationValidation
		? "Enabled"
		: "Disabled"
	);

	if (config.enableValidation)
	{
		const auto submitDebugMessage =
			reinterpret_cast<PFN_vkSubmitDebugUtilsMessageEXT>(
				vkGetInstanceProcAddr(
					context->instance(),
					"vkSubmitDebugUtilsMessageEXT"
				));

		if (!submitDebugMessage)
		{
			std::println(
				stderr,
				"Failed to load debug message function."
			);
			return EXIT_FAILURE;
		}

		const VkDebugUtilsMessengerCallbackDataEXT message
		{
			.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
			.pMessageIdName = "GIR.DebugTest",
			.pMessage = "Debug messenger verification successful."
		};

		submitDebugMessage(
			context->instance(),
			VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
			VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT,
			&message
		);
	}

	return EXIT_SUCCESS;
}
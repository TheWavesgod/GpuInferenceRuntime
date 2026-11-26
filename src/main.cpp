#include <cstdint>
#include <cstdlib>
#include <expected>
#include <print>

#include <vulkan/vulkan.h>

[[nodiscard]]
static auto queryVulkanInstanceVersion() -> std::expected<std::uint32_t, VkResult>
{
	std::uint32_t version{};

	const auto result = vkEnumerateInstanceVersion(&version);

	if (result != VK_SUCCESS)
	{
		return std::unexpected{ result };
	}

	return version;
}

int main()
{
	std::println("GPU Inference Runtime");
	std::println("=====================");
	std::println("C++ standard: {}", __cplusplus);

	const auto version = queryVulkanInstanceVersion();

	if (!version)
	{
		std::println(
			stderr,
			"Failed to query Vulkan instance version: {}", 
			static_cast<int>(version.error())
		);

		return EXIT_FAILURE;
	}

	std::println(
		"Vulkan loader API: {}.{}.{}",
		VK_API_VERSION_MAJOR(*version),
		VK_API_VERSION_MINOR(*version),
		VK_API_VERSION_PATCH(*version)
	);

	std::println(
		"Vulkan header version: {}",
		VK_HEADER_VERSION
	);

	if (VK_API_VERSION_MAJOR(*version) < 1 ||
		(VK_API_VERSION_MAJOR(*version) == 1 &&
			VK_API_VERSION_MINOR(*version) < 4))
	{
		std::println(stderr, "Vulkan 1.4 or higher is required.");
		return EXIT_FAILURE;
	}

	std::println("Environment verification passed.");

	return EXIT_SUCCESS;
}
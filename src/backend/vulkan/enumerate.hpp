#include <concepts>
#include <cstdint>
#include <expected>
#include <functional>
#include <vector>

#include <vulkan/vulkan.h>

namespace gir::vulkan::detail
{
	template<typename F, typename T>
	concept VulkanEnumerator =
		requires(F & function, std::uint32_t * count, T * data)
	{
		{ std::invoke(function, count, data) }
			->std::same_as<VkResult>;
	};

	template<typename T, typename F>
		requires VulkanEnumerator<F, T>
	[[nodiscard]]
	auto enumerate(F&& function, const T& initialValue = T{})
		-> std::expected<std::vector<T>, VkResult>
	{
		for (;;)
		{
			std::uint32_t count = 0;
			auto result = std::invoke(function, &count, static_cast<T*>(nullptr));

			if (result != VK_SUCCESS)
				return std::unexpected{ result };

			if (count == 0)
				return std::vector<T>{};

			std::vector<T> values(count, initialValue);

			result = std::invoke(function, &count, values.data());
			if (result == VK_INCOMPLETE)
				continue;
			if (result != VK_SUCCESS)
				return std::unexpected{ result };
			
			values.resize(count);
			return values;
		}
	}
} // namespace gir::vulkan::detail
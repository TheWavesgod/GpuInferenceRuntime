#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <vector>

namespace gir::vulkan::detail
{
	enum class SpirvLoadError
	{
		OpenFailed,
		InvalidFileSize,
		ReadFailed,
		InvalidMagicNumber
	};

	[[nodiscard]]
	auto loadSpirv(const std::filesystem::path& path)
		-> std::expected<std::vector<std::uint32_t>, SpirvLoadError>;
} // namespace gir::vulkan::detail
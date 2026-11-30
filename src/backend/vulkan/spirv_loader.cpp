#include "spirv_loader.hpp"

#include <fstream>
#include <limits>
#include <utility>

// include std::filesystem fomr C++17

//SPIR - V Binary Layout
//Word 0
//Magic Number0x07230203
//
//Word 1
//VersionSPIR - V version
//
//Word 2
//GeneratorCompiler identification
//
//Word 3
//BoundResult ID upper bound
//
//Word 4
//SchemaReserved
//
//SPIR - V Instructions
//OpCapability ` OpEntryPoint ` OpFunction ` ...

namespace gir::vulkan::detail
{
	auto loadSpirv(const std::filesystem::path& path)
		-> std::expected<std::vector<std::uint32_t>, SpirvLoadError>
	{
		std::ifstream file{
			path,
			std::ios::binary | std::ios::ate
		};

		if (!file)
			return std::unexpected{ SpirvLoadError::OpenFailed };

		const auto position = file.tellg();
		const auto byteCount = static_cast<std::streamoff>(position);		
		if (byteCount < 0
			|| !std::in_range<std::size_t>(byteCount)
			|| !std::in_range<std::streamsize>(byteCount))
			return std::unexpected{ SpirvLoadError::InvalidFileSize };

		constexpr auto headerSize = 5 * sizeof(std::uint32_t);

		const auto size = static_cast<std::size_t>(byteCount);
		if (size < headerSize || size % sizeof(std::uint32_t) != 0)
			return std::unexpected{ SpirvLoadError::InvalidFileSize };

		std::vector<std::uint32_t> words(size / sizeof(std::uint32_t));
		
		file.seekg(0, std::ios::beg); // auto close, if file is out of scope

		if (!file.read(
			reinterpret_cast<char*>(words.data()),
			static_cast<std::streamsize>(size)))
			return std::unexpected{ SpirvLoadError::ReadFailed };

		constexpr std::uint32_t spirvMagic = 0x07230203;
		if (words.front() != spirvMagic)
			return std::unexpected{ SpirvLoadError::InvalidMagicNumber };

		return words;
	}
} // namespace gir::vulkan::detail
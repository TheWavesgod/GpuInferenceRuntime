#include <gir/backend/vulkan/context.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace gir::vulkan
{
	namespace
	{
		constexpr auto  validationLayerName = "VK_LAYER_KHRONOS_validation";

		[[nodiscard]]
		auto hasInstanceLayer(const char* layerName)
			-> std::expected<bool, VkResult>
		{
			std::vector<VkLayerProperties> layers;

			VkResult result{};

			do {
				std::uint32_t count{};
				result = vkEnumerateInstanceLayerProperties(&count, nullptr);

				if (result != VK_SUCCESS)
					return std::unexpected{ result };

				if (count == 0)
					return false;

				layers.resize(count);

				result = vkEnumerateInstanceLayerProperties(&count, layers.data());

				layers.resize(count);
			} while (result == VK_INCOMPLETE);

			if (result != VK_SUCCESS)
				return std::unexpected{ result };

			return std::ranges::any_of(
				layers,
				[layerName](const auto& layer)
				{
					return std::strcmp(
						layer.layerName,
						layerName) == 0;
				});
		}

		[[nodiscard]]
		auto hasInstanceExtension(
			const char* extensionName,
			const char* layerName = nullptr) 
			-> std::expected<bool, VkResult>
		{
			std::vector<VkExtensionProperties> extensions;
			VkResult result{};

			do {
				std::uint32_t count{};
				result = vkEnumerateInstanceExtensionProperties(
					layerName, &count, nullptr);

				if (result != VK_SUCCESS)
					return std::unexpected{ result };

				if (count == 0)
					return false;

				extensions.resize(count);
				result = vkEnumerateInstanceExtensionProperties(
					layerName, &count, extensions.data());

				extensions.resize(count);
			} while (result == VK_INCOMPLETE);

			if (result != VK_SUCCESS)
				return std::unexpected{ result };

			return std::ranges::any_of(
				extensions,
				[extensionName](const auto& extension)
				{
					return std::strcmp(
						extension.extensionName,
						extensionName) == 0;
				});
		}

		VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
			VkDebugUtilsMessageSeverityFlagBitsEXT severity,
			VkDebugUtilsMessageTypeFlagsEXT,
			const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
			void*) noexcept
		{
			const char* severityName = "UNKNOWN";

			switch (severity)
			{
			case VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT:
				severityName = "VERBOSE";
				break;

			case VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT:
				severityName = "INFO";
				break;

			case VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT:
				severityName = "WARNING";
				break;

			case VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT:
				severityName = "ERROR";
				break;

			default:
				break;
			}

			std::fprintf(
				stderr,
				"[Vulkan][%s] %s\n",
				severityName,
				callbackData->pMessage
			);

			return VK_FALSE;
			// return VK_FALSE indicates not pause current vulkan call
			// normal app side debug callback should return VK_False
		}

		[[nodiscard]]
		auto makeDebugMessengerCreateInfo() noexcept
			-> VkDebugUtilsMessengerCreateInfoEXT
		{
			return VkDebugUtilsMessengerCreateInfoEXT
			{
				.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
				.messageSeverity =
					VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
					VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
				.messageType =
					VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
					VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
					VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
				.pfnUserCallback = debugCallback,
				.pUserData = nullptr
			};
		}
	} // anonymous namespace

	VulkanContext::VulkanContext(VkInstance instance) noexcept
		: m_instance(instance)
	{

	}

	VulkanContext::VulkanContext(VulkanContext&& other) noexcept
		: m_instance(std::exchange(other.m_instance, VK_NULL_HANDLE)),
		m_physicalDeviceInfo(std::exchange(other.m_physicalDeviceInfo, PhysicalDeviceInfo{})),
		m_capabilities(std::move(other.m_capabilities)),
		m_device(std::exchange(other.m_device, VK_NULL_HANDLE)),
		m_computeQueue(std::exchange(other.m_computeQueue, VK_NULL_HANDLE)),
		m_commandPool(std::exchange(other.m_commandPool, VK_NULL_HANDLE)),
		m_debugMessenger(std::exchange(other.m_debugMessenger, VK_NULL_HANDLE)),
		m_destroyDebugMessenger(std::exchange(other.m_destroyDebugMessenger, nullptr))
	{

	}
	
	VulkanContext::~VulkanContext() noexcept
	{
		if (m_commandPool != VK_NULL_HANDLE)
		{
			vkDestroyCommandPool(m_device, m_commandPool, nullptr);
		}

		if (m_device != VK_NULL_HANDLE)
		{
			vkDestroyDevice(m_device, nullptr);
		}

		if (m_debugMessenger != VK_NULL_HANDLE)
		{
			m_destroyDebugMessenger(m_instance, m_debugMessenger, nullptr);
		}

		if (m_instance != VK_NULL_HANDLE)
		{
			vkDestroyInstance(m_instance, nullptr);
		}
	}

	auto VulkanContext::create(const VulkanContextCreateInfo& config)
		-> std::expected<VulkanContext, VkResult>
	{
		std::vector<const char*> enabledLayers;
		std::vector<const char*> enabledExtensions;

		if (config.enableValidation)
		{
			const auto layerAvailable = hasInstanceLayer(validationLayerName);
			if (!layerAvailable)
				return std::unexpected{ layerAvailable.error() };

			if (!*layerAvailable)
				return std::unexpected{ VK_ERROR_LAYER_NOT_PRESENT };

			enabledLayers.push_back(validationLayerName);

			const auto debugUtilsAvailable = hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
			if (!debugUtilsAvailable)
				return std::unexpected{ debugUtilsAvailable.error() };

			if (!*debugUtilsAvailable)
				return std::unexpected{ VK_ERROR_EXTENSION_NOT_PRESENT };

			enabledExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
		}

		const bool enableSyncValidation =
			config.enableValidation && config.enableSynchronizationValidation;

		if (enableSyncValidation)
		{
			const auto layerSettingsAvailable = hasInstanceExtension(
					VK_EXT_LAYER_SETTINGS_EXTENSION_NAME,
					validationLayerName);

			if (!layerSettingsAvailable)
				return std::unexpected{ layerSettingsAvailable.error() };
			

			if (!*layerSettingsAvailable)
				return std::unexpected{ VK_ERROR_EXTENSION_NOT_PRESENT };
			
			enabledExtensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
		}

		const VkApplicationInfo appInfo
		{
			.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
			.pApplicationName = "GPU Inference Runtime",
			.applicationVersion = VK_MAKE_VERSION(0, 1, 0),
			.pEngineName = "GIR",
			.engineVersion = VK_MAKE_VERSION(0, 1, 0),
			.apiVersion = VK_API_VERSION_1_4
		};

		// Configure synchronization validation
		const VkBool32 validateSync = VK_TRUE;
		const VkLayerSettingEXT syncSetting
		{
			.pLayerName = validationLayerName,
			.pSettingName = "validate_sync",
			.type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
			.valueCount = 1,
			.pValues = &validateSync
		};

		const VkLayerSettingsCreateInfoEXT layerSettings
		{
			.sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
			.settingCount = 1,
			.pSettings = &syncSetting
		};

		// Configure debug callback
		const auto debugInfo = makeDebugMessengerCreateInfo();
		auto instanceDebugInfo = debugInfo;

		if (enableSyncValidation)
		{
			instanceDebugInfo.pNext = &layerSettings;
		}

		const VkInstanceCreateInfo createInfo
		{
			.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
			.pNext = config.enableValidation ? &instanceDebugInfo : nullptr,
			.pApplicationInfo = &appInfo,
			.enabledLayerCount = static_cast<std::uint32_t>(enabledLayers.size()),
			.ppEnabledLayerNames = enabledLayers.data(),
			.enabledExtensionCount = static_cast<std::uint32_t>(enabledExtensions.size()),
			.ppEnabledExtensionNames = enabledExtensions.data()
		};

		VkInstance instance = VK_NULL_HANDLE;
		auto result = vkCreateInstance(&createInfo, nullptr, &instance);

		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		VulkanContext context{ instance };

		if (config.enableValidation)
		{
			const auto createDebugMessenger = 
				reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
					vkGetInstanceProcAddr(
						instance,
						"vkCreateDebugUtilsMessengerEXT"
					));

			context.m_destroyDebugMessenger =
				reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
					vkGetInstanceProcAddr(
						instance,
						"vkDestroyDebugUtilsMessengerEXT"
					));

			if (!createDebugMessenger || !context.m_destroyDebugMessenger)
				return std::unexpected{ VK_ERROR_INITIALIZATION_FAILED };

			VkDebugUtilsMessengerEXT messenger{ VK_NULL_HANDLE };
			result = createDebugMessenger(instance, &debugInfo, nullptr, &messenger);
			if (result != VK_SUCCESS)
				return std::unexpected{ result };

			context.m_debugMessenger = messenger;
		}

		// PhysicDevice
		const auto physicalDevice = selectPhysicalDevice(context.m_instance);
		if (!physicalDevice)
			return std::unexpected{ physicalDevice.error() };

		context.m_physicalDeviceInfo = *physicalDevice;

		auto capabilities = queryDeviceCapabilities(
			context.m_instance,
			context.m_physicalDeviceInfo.handle);

		if (!capabilities)
			return std::unexpected{ capabilities.error() };

		context.m_capabilities = std::move(*capabilities);

		const auto deviceResult = context.createLogicalDevice();
		if (!deviceResult)
			return std::unexpected{ deviceResult.error() };

		const auto poolResult = context.createCommandPool();
		if (!poolResult)
			return std::unexpected{ poolResult.error() };

		return context;
	}

	auto VulkanContext::createLogicalDevice()
		-> std::expected<void, VkResult>
	{
		if (!m_capabilities.synchronization2 ||
			!m_capabilities.maintenance4)
			return std::unexpected{ VK_ERROR_FEATURE_NOT_PRESENT };

		// Queue configuration
		constexpr float queuePriority = 1.0f;

		const VkDeviceQueueCreateInfo queueInfo
		{
			.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
			.queueFamilyIndex = m_physicalDeviceInfo.computeQueueFamilyIndex,
			.queueCount = 1,
			.pQueuePriorities = &queuePriority
		};

		// Required Vulkan 1.3 features
		VkPhysicalDeviceVulkan13Features features13
		{
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
			.synchronization2 = VK_TRUE,
			.maintenance4 = VK_TRUE
		};

		VkPhysicalDeviceFeatures2 features
		{
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
			.pNext = &features13
		};

		// Logical device configuration
		const VkDeviceCreateInfo deviceCreateInfo
		{
			.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
			.pNext = &features,
			.queueCreateInfoCount = 1,
			.pQueueCreateInfos = &queueInfo,
			.enabledExtensionCount = 0,
			.ppEnabledExtensionNames = nullptr,
			.pEnabledFeatures = nullptr
		};

		VkDevice device{ VK_NULL_HANDLE };
		const auto result = vkCreateDevice(m_physicalDeviceInfo.handle,
			&deviceCreateInfo, nullptr, &device);
		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		m_device = device;

		vkGetDeviceQueue(m_device, m_physicalDeviceInfo.computeQueueFamilyIndex,
			0, &m_computeQueue);

		return {};
	}

	auto VulkanContext::createCommandPool()
		-> std::expected<void, VkResult>
	{
		const VkCommandPoolCreateInfo createInfo
		{
			.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
			.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
			.queueFamilyIndex =
				m_physicalDeviceInfo.computeQueueFamilyIndex
		};

		const auto result = vkCreateCommandPool(m_device,
			&createInfo, nullptr, &m_commandPool);

		if (result != VK_SUCCESS)
			return std::unexpected{ result };

		return {};
	}

} // namespace gir::vulkan
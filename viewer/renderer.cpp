#include "renderer.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace vm {
namespace {
void Check(VkResult result, const char* action) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string{action} + " failed: VkResult " + std::to_string(result));
}
VKAPI_ATTR VkBool32 VKAPI_CALL DebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) std::cerr << "Vulkan: " << data->pMessage << '\n';
    return VK_FALSE;
}
Vec3 LabelColor(Index label) {
    std::array<unsigned int, 3> rgb{};
    unsigned int value{static_cast<unsigned int>(label) % 256};
    for (unsigned int bit{}; bit < 8; ++bit) {
        for (unsigned int channel{}; channel < 3; ++channel) rgb[channel] |= ((value >> channel)&1U) << (7U-bit);
        value >>= 3;
    }
    return {rgb[0]/255.F, rgb[1]/255.F, rgb[2]/255.F};
}
}

Renderer::~Renderer() {
    if (device) {
        vkDeviceWaitIdle(device);
        DestroyBuffer(vertices); DestroyBuffer(indices); DestroyBuffer(line_vertices);
        DestroySwapchain();
        if (pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        if (image_available) vkDestroySemaphore(device, image_available, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
    if (debug) {
        auto destroy{reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"))};
        if (destroy) destroy(instance, debug, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
    if (window) glfwDestroyWindow(window);
    if (glfw_initialized) glfwTerminate();
}

void Renderer::Run(const std::filesystem::path& mesh, const std::filesystem::path& shaders, bool validation, int frames) {
    mesh_path = mesh; this->shaders = shaders;
    this->mesh = readMesh(mesh_path.string().c_str());
    if (this->mesh.vertices.empty()) throw std::runtime_error("Cannot display an empty mesh.");
    analysis = analyze({this->mesh.vertices, this->mesh.faces});
    Initialize(validation);
    UploadMesh(); CreateSwapchain(); UpdateTitle();
    std::cout << "Loaded " << analysis.vertex_count << " vertices, " << analysis.face_count << " faces.\n"
              << "Boundary edges: " << analysis.boundary_edges.size() << "; nonmanifold edges: " << analysis.nonmanifold_edges << '\n'
              << "1 RGB | 2 labels | B mesh boundary (cyan) | S label crossings (yellow) | W wire | P points | R Reload\n";
    int rendered{};
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        if (reload_requested) { reload_requested = false; Reload(); }
        Draw();
        if (frames > 0 && ++rendered >= frames) break;
    }
    Check(vkDeviceWaitIdle(device), "Wait for device");
}

void Renderer::Initialize(bool validation) {
    glfwSetErrorCallback([](int code, const char* message) { std::cerr << "GLFW " << code << ": " << message << '\n'; });
    if (!glfwInit()) throw std::runtime_error("GLFW initialization failed. A desktop display is required.");
    glfw_initialized = true;
    if (!glfwVulkanSupported()) throw std::runtime_error("Vulkan loader/driver unavailable. Install the GPU vendor driver.");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    window = glfwCreateWindow(1280, 800, "VisionMesh", nullptr, nullptr);
    if (!window) throw std::runtime_error("Window creation failed.");
    glfwSetWindowUserPointer(window, this);
    glfwSetFramebufferSizeCallback(window, [](GLFWwindow* window, int, int) { static_cast<Renderer*>(glfwGetWindowUserPointer(window))->resized = true; });
    glfwSetKeyCallback(window, KeyCallback); glfwSetCursorPosCallback(window, CursorCallback); glfwSetScrollCallback(window, ScrollCallback);
    std::uint32_t count{};
    const auto required{glfwGetRequiredInstanceExtensions(&count)};
    if (!required || !count) throw std::runtime_error("GLFW cannot provide Vulkan surface extensions.");
    std::vector<const char*> extensions{required, required+count};
    std::vector<const char*> layers;
    if (validation) {
        Check(vkEnumerateInstanceLayerProperties(&count, nullptr), "Enumerate layers");
        std::vector<VkLayerProperties> available(count);
        Check(vkEnumerateInstanceLayerProperties(&count, available.data()), "Enumerate layers");
        if (std::none_of(available.begin(), available.end(), [](const auto& layer) { return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0; }))
            throw std::runtime_error("Validation requested but VK_LAYER_KHRONOS_validation is unavailable. Install it with the Vulkan SDK.");
        layers.push_back("VK_LAYER_KHRONOS_validation"); extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        validation_enabled = true;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "VisionMesh"; app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "VisionMesh inspection"; app.apiVersion = VK_API_VERSION_1_1;
    VkDebugUtilsMessengerCreateInfoEXT debug_info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    debug_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    debug_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    debug_info.pfnUserCallback = DebugMessage;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app; instance_info.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    instance_info.ppEnabledExtensionNames = extensions.data(); instance_info.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
    instance_info.ppEnabledLayerNames = layers.data(); instance_info.pNext = validation ? &debug_info : nullptr;
    Check(vkCreateInstance(&instance_info, nullptr, &instance), "Create Vulkan instance");
    if (validation) {
        const auto create{reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"))};
        if (!create) throw std::runtime_error("Debug utils entry point unavailable.");
        Check(create(instance, &debug_info, nullptr, &debug), "Create debug messenger");
    }
    Check(glfwCreateWindowSurface(instance, window, nullptr, &surface), "Create window surface");
    Check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "Enumerate GPUs");
    std::vector<VkPhysicalDevice> devices(count);
    Check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "Enumerate GPUs");
    int best_score{-1};
    for (const auto candidate : devices) {
        VkPhysicalDeviceProperties properties{}; vkGetPhysicalDeviceProperties(candidate, &properties);
        if (properties.apiVersion < VK_API_VERSION_1_1) continue;
        std::uint32_t extension_count{};
        Check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extension_count, nullptr), "Device extensions");
        std::vector<VkExtensionProperties> device_extensions(extension_count);
        Check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &extension_count, device_extensions.data()), "Device extensions");
        if (std::none_of(device_extensions.begin(), device_extensions.end(), [](const auto& value) { return std::strcmp(value.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0; })) continue;
        std::uint32_t format_count{}, mode_count{};
        Check(vkGetPhysicalDeviceSurfaceFormatsKHR(candidate, surface, &format_count, nullptr), "Surface formats");
        Check(vkGetPhysicalDeviceSurfacePresentModesKHR(candidate, surface, &mode_count, nullptr), "Present modes");
        if (!format_count || !mode_count) continue;
        std::uint32_t families{}; vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
        std::vector<VkQueueFamilyProperties> queues(families); vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, queues.data());
        for (std::uint32_t i{}; i < families; ++i) {
            VkBool32 present{}; Check(vkGetPhysicalDeviceSurfaceSupportKHR(candidate, i, surface, &present), "Present support");
            const int score{properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 100 : 10};
            if ((queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present && score > best_score) {
                physical = candidate; queue_family = i; best_score = score;
            }
        }
    }
    if (!physical) throw std::runtime_error("No Vulkan 1.1 graphics/present queue with swapchain support.");
    VkPhysicalDeviceProperties selected{}; vkGetPhysicalDeviceProperties(physical, &selected);
    std::cout << "GPU: " << selected.deviceName << '\n';
    const float priority{1.F};
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = queue_family; queue_info.queueCount = 1; queue_info.pQueuePriorities = &priority;
    const char* swap_extension{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1; device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = 1; device_info.ppEnabledExtensionNames = &swap_extension;
    Check(vkCreateDevice(physical, &device_info, nullptr, &device), "Create device");
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.queueFamilyIndex = queue_family; pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    Check(vkCreateCommandPool(device, &pool_info, nullptr, &pool), "Create command pool");
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = pool; allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; allocate.commandBufferCount = 1;
    Check(vkAllocateCommandBuffers(device, &allocate, &command), "Allocate command buffer");
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    Check(vkCreateFence(device, &fence_info, nullptr, &fence), "Create frame fence");
    VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    Check(vkCreateSemaphore(device, &semaphore, nullptr, &image_available), "Create acquire semaphore");
    VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; layout.pushConstantRangeCount = 1; layout.pPushConstantRanges = &range;
    Check(vkCreatePipelineLayout(device, &layout, nullptr, &pipeline_layout), "Create pipeline layout");
    for (const auto candidate : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties properties{}; vkGetPhysicalDeviceFormatProperties(physical, candidate, &properties);
        if (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) { depth_format = candidate; break; }
    }
    if (depth_format == VK_FORMAT_UNDEFINED) throw std::runtime_error("No depth attachment format.");
}

std::uint32_t Renderer::MemoryType(std::uint32_t bits, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memory{}; vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (std::uint32_t i{}; i < memory.memoryTypeCount; ++i)
        if ((bits & (1U << i)) && (memory.memoryTypes[i].propertyFlags & properties) == properties) return i;
    throw std::runtime_error("No compatible Vulkan memory type.");
}
Buffer Renderer::CreateBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, const void* data) {
    Buffer result{};
    if (!bytes) return result;
    try {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; info.size = bytes; info.usage = usage; info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        Check(vkCreateBuffer(device, &info, nullptr, &result.handle), "Create buffer");
        VkMemoryRequirements needs{}; vkGetBufferMemoryRequirements(device, result.handle, &needs);
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; allocate.allocationSize = needs.size;
        allocate.memoryTypeIndex = MemoryType(needs.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        Check(vkAllocateMemory(device, &allocate, nullptr, &result.memory), "Allocate buffer memory");
        Check(vkBindBufferMemory(device, result.handle, result.memory, 0), "Bind buffer memory");
        void* mapped{}; Check(vkMapMemory(device, result.memory, 0, bytes, 0, &mapped), "Map buffer");
        std::memcpy(mapped, data, static_cast<std::size_t>(bytes)); vkUnmapMemory(device, result.memory);
        return result;
    } catch (...) { DestroyBuffer(result); throw; }
}
void Renderer::DestroyBuffer(Buffer& buffer) {
    if (buffer.handle) vkDestroyBuffer(device, buffer.handle, nullptr);
    if (buffer.memory) vkFreeMemory(device, buffer.memory, nullptr);
    buffer = {};
}

void Renderer::UploadMesh() {
    const Vec3 minimum{analysis.bounds_min[0], analysis.bounds_min[1], analysis.bounds_min[2]};
    const Vec3 maximum{analysis.bounds_max[0], analysis.bounds_max[1], analysis.bounds_max[2]};
    const Vec3 center{(minimum+maximum)*.5F};
    const float scale{2.F/std::max({maximum.x-minimum.x, maximum.y-minimum.y, maximum.z-minimum.z, 1e-6F})};
    std::vector<Vertex> vertices_data;
    for (std::size_t i{}; i < analysis.vertex_count; ++i) {
        Vec3 position{mesh.vertices[3*i], mesh.vertices[3*i+1], mesh.vertices[3*i+2]};
        position = (position-center)*scale;
        // Rigid 180-degree rotation about X gives Y-up, camera-facing -Z.
        position.y = -position.y; position.z = -position.z;
        const Vec3 normal{analysis.normals[3*i], -analysis.normals[3*i+1], -analysis.normals[3*i+2]};
        const Vec3 color{mesh.colors[3*i], mesh.colors[3*i+1], mesh.colors[3*i+2]};
        vertices_data.push_back({position, normal, color, LabelColor(mesh.labels[i])});
    }
    std::vector<std::uint32_t> indices_data;
    for (const auto index : mesh.faces) indices_data.push_back(static_cast<std::uint32_t>(index));
    std::vector<Vertex> lines;
    const auto AddEdges = [&](const auto& edges, Vec3 color) {
        for (const auto& edge : edges) for (const auto index : edge) {
            auto vertex{vertices_data[index]}; vertex.color = color; vertex.normal = {}; lines.push_back(vertex);
        }
    };
    AddEdges(analysis.boundary_edges, {.1F, .9F, 1.F});
    const auto boundary_count{static_cast<std::uint32_t>(lines.size())};
    const auto crossings{segmentationEdges({mesh.vertices, mesh.faces}, mesh.labels)};
    AddEdges(crossings, {1.F, .85F, .1F});
    const auto segmentation_count{static_cast<std::uint32_t>(lines.size())-boundary_count};
    std::set<Edge> wire;
    for (std::size_t i{}; i < mesh.faces.size(); i += 3)
        for (std::size_t j{}; j < 3; ++j) {
            const auto a{mesh.faces[i+j]}, b{mesh.faces[i+(j+1)%3]}; wire.insert({std::min(a, b), std::max(a, b)});
        }
    AddEdges(wire, {.32F, .4F, .5F});
    const auto wire_count{static_cast<std::uint32_t>(lines.size())-boundary_count-segmentation_count};
    Buffer next_vertices{}, next_indices{}, next_lines{};
    try {
        next_vertices = CreateBuffer(vertices_data.size()*sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices_data.data());
        next_indices = CreateBuffer(indices_data.size()*sizeof(std::uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices_data.data());
        next_lines = CreateBuffer(lines.size()*sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, lines.data());
    } catch (...) {
        DestroyBuffer(next_vertices); DestroyBuffer(next_indices); DestroyBuffer(next_lines); throw;
    }
    DestroyBuffer(vertices); DestroyBuffer(indices); DestroyBuffer(line_vertices);
    vertices = next_vertices; indices = next_indices; line_vertices = next_lines;
    this->boundary_count = boundary_count; this->segmentation_count = segmentation_count; this->wire_count = wire_count;
    vertex_count = static_cast<std::uint32_t>(vertices_data.size()); index_count = static_cast<std::uint32_t>(indices_data.size());
    points = index_count == 0;
}

void Renderer::CreateSwapchain() {
    int width{}, height{}; glfwGetFramebufferSize(window, &width, &height);
    while ((width == 0 || height == 0) && !glfwWindowShouldClose(window)) {
        glfwWaitEvents(); glfwGetFramebufferSize(window, &width, &height);
    }
    if (glfwWindowShouldClose(window)) return;
    VkSurfaceCapabilitiesKHR caps{}; Check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps), "Surface capabilities");
    std::uint32_t count{}; Check(vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &count, nullptr), "Surface formats");
    std::vector<VkSurfaceFormatKHR> formats(count); Check(vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &count, formats.data()), "Surface formats");
    auto chosen{formats.front()};
    if (formats.size() == 1 && chosen.format == VK_FORMAT_UNDEFINED) chosen.format = VK_FORMAT_B8G8R8A8_UNORM;
    for (const auto& candidate : formats) if (candidate.format == VK_FORMAT_B8G8R8A8_UNORM && candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) chosen = candidate;
    format = chosen.format;
    extent = caps.currentExtent.width != std::numeric_limits<std::uint32_t>::max() ? caps.currentExtent : VkExtent2D{
        std::clamp(static_cast<std::uint32_t>(width), caps.minImageExtent.width, caps.maxImageExtent.width),
        std::clamp(static_cast<std::uint32_t>(height), caps.minImageExtent.height, caps.maxImageExtent.height)};
    count = caps.minImageCount+1; if (caps.maxImageCount) count = std::min(count, caps.maxImageCount);
    VkCompositeAlphaFlagBitsKHR alpha{VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR};
    for (const auto candidate : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR})
        if (caps.supportedCompositeAlpha & candidate) { alpha = candidate; break; }
    VkSwapchainCreateInfoKHR swap{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR}; swap.surface = surface;
    swap.minImageCount = count; swap.imageFormat = format; swap.imageColorSpace = chosen.colorSpace; swap.imageExtent = extent;
    swap.imageArrayLayers = 1; swap.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; swap.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swap.preTransform = caps.currentTransform; swap.compositeAlpha = alpha; swap.presentMode = VK_PRESENT_MODE_FIFO_KHR; swap.clipped = VK_TRUE;
    Check(vkCreateSwapchainKHR(device, &swap, nullptr, &swapchain), "Create swapchain");
    Check(vkGetSwapchainImagesKHR(device, swapchain, &count, nullptr), "Swapchain images"); images.resize(count);
    Check(vkGetSwapchainImagesKHR(device, swapchain, &count, images.data()), "Swapchain images");
    views.resize(count); present_ready.resize(count);
    for (std::size_t i{}; i < images.size(); ++i) {
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; view.image = images[i]; view.viewType = VK_IMAGE_VIEW_TYPE_2D; view.format = format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        Check(vkCreateImageView(device, &view, nullptr, &views[i]), "Create swap image View");
        VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        Check(vkCreateSemaphore(device, &semaphore, nullptr, &present_ready[i]), "Create presentation semaphore");
    }
    VkImageCreateInfo depth_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; depth_info.imageType = VK_IMAGE_TYPE_2D; depth_info.format = depth_format;
    depth_info.extent = {extent.width, extent.height, 1}; depth_info.mipLevels = 1; depth_info.arrayLayers = 1;
    depth_info.samples = VK_SAMPLE_COUNT_1_BIT; depth_info.tiling = VK_IMAGE_TILING_OPTIMAL; depth_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    Check(vkCreateImage(device, &depth_info, nullptr, &depth), "Create depth image");
    VkMemoryRequirements requirements{}; vkGetImageMemoryRequirements(device, depth, &requirements);
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = MemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Check(vkAllocateMemory(device, &allocate, nullptr, &depth_memory), "Allocate depth"); Check(vkBindImageMemory(device, depth, depth_memory, 0), "Bind depth");
    VkImageViewCreateInfo depth_view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; depth_view.image = depth; depth_view.viewType = VK_IMAGE_VIEW_TYPE_2D; depth_view.format = depth_format;
    depth_view.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    Check(vkCreateImageView(device, &depth_view, nullptr, &this->depth_view), "Create depth View");
    std::array<VkAttachmentDescription, 2> attachments{};
    attachments[0].format = format; attachments[0].samples = VK_SAMPLE_COUNT_1_BIT; attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; attachments[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    attachments[1].format = depth_format; attachments[1].samples = VK_SAMPLE_COUNT_1_BIT; attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{}; subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; subpass.colorAttachmentCount = 1; subpass.pColorAttachments = &color_ref; subpass.pDepthStencilAttachment = &depth_ref;
    VkSubpassDependency dependency{}; dependency.srcSubpass = VK_SUBPASS_EXTERNAL; dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependency.dstStageMask = dependency.srcStageMask;
    dependency.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO}; pass.attachmentCount = 2; pass.pAttachments = attachments.data(); pass.subpassCount = 1; pass.pSubpasses = &subpass; pass.dependencyCount = 1; pass.pDependencies = &dependency;
    Check(vkCreateRenderPass(device, &pass, nullptr, &render_pass), "Create render pass");
    framebuffers.resize(images.size());
    for (std::size_t i{}; i < images.size(); ++i) {
        const std::array<VkImageView, 2> frame_views{views[i], this->depth_view};
        VkFramebufferCreateInfo frame{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO}; frame.renderPass = render_pass; frame.attachmentCount = 2; frame.pAttachments = frame_views.data(); frame.width = extent.width; frame.height = extent.height; frame.layers = 1;
        Check(vkCreateFramebuffer(device, &frame, nullptr, &framebuffers[i]), "Create framebuffer");
    }
    CreatePipelines(); resized = false;
}

void Renderer::DestroySwapchain() {
    for (auto handle : {triangles_pipeline, lines_pipeline, points_pipeline}) if (handle) vkDestroyPipeline(device, handle, nullptr);
    triangles_pipeline = lines_pipeline = points_pipeline = VK_NULL_HANDLE;
    for (const auto handle : framebuffers) if (handle) vkDestroyFramebuffer(device, handle, nullptr);
    framebuffers.clear();
    if (render_pass) vkDestroyRenderPass(device, render_pass, nullptr);
    render_pass = VK_NULL_HANDLE;
    if (depth_view) vkDestroyImageView(device, depth_view, nullptr);
    depth_view = VK_NULL_HANDLE;
    if (depth) vkDestroyImage(device, depth, nullptr);
    depth = VK_NULL_HANDLE;
    if (depth_memory) vkFreeMemory(device, depth_memory, nullptr);
    depth_memory = VK_NULL_HANDLE;
    for (const auto handle : views) if (handle) vkDestroyImageView(device, handle, nullptr);
    views.clear(); images.clear();
    for (const auto handle : present_ready) if (handle) vkDestroySemaphore(device, handle, nullptr);
    present_ready.clear();
    if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
    swapchain = VK_NULL_HANDLE;
}

VkShaderModule Renderer::Shader(const std::filesystem::path& path) {
    std::ifstream input{path, std::ios::binary | std::ios::ate};
    if (!input) throw std::runtime_error("Missing Shader: " + path.string());
    const auto length{input.tellg()};
    if (length <= 0 || static_cast<std::size_t>(length) % 4) throw std::runtime_error("Invalid SPIR-V file.");
    std::vector<std::uint32_t> code(static_cast<std::size_t>(length)/4);
    input.seekg(0); input.read(reinterpret_cast<char*>(code.data()), length);
    if (!input) throw std::runtime_error("Cannot read Shader.");
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; info.codeSize = code.size()*4; info.pCode = code.data();
    VkShaderModule result{}; Check(vkCreateShaderModule(device, &info, nullptr, &result), "Create Shader module"); return result;
}
void Renderer::CreatePipelines() {
    VkShaderModule vertex{}, fragment{};
    try {
        vertex = Shader(shaders/"mesh.vert.spv"); fragment = Shader(shaders/"mesh.frag.spv");
        std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
        stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vertex; stages[0].pName = "main";
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fragment; stages[1].pName = "main";
        VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
        std::array<VkVertexInputAttributeDescription, 4> attributes{{{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)}, {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)}, {3, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, semantic)}}};
        VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO}; input.vertexBindingDescriptionCount = 1; input.pVertexBindingDescriptions = &binding; input.vertexAttributeDescriptionCount = 4; input.pVertexAttributeDescriptions = attributes.data();
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO}; viewport.viewportCount = 1; viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; raster.polygonMode = VK_POLYGON_MODE_FILL; raster.cullMode = VK_CULL_MODE_NONE; raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; raster.lineWidth = 1.F;
        VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth_state{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO}; depth_state.depthTestEnable = VK_TRUE; depth_state.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState attachment{}; attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO}; blend.attachmentCount = 1; blend.pAttachments = &attachment;
        const std::array<VkDynamicState, 2> dynamic_values{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO}; dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = dynamic_values.data();
        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO}; info.stageCount = 2; info.pStages = stages.data(); info.pVertexInputState = &input; info.pInputAssemblyState = &assembly; info.pViewportState = &viewport; info.pRasterizationState = &raster; info.pMultisampleState = &samples; info.pDepthStencilState = &depth_state; info.pColorBlendState = &blend; info.pDynamicState = &dynamic; info.layout = pipeline_layout; info.renderPass = render_pass;
        for (int mode{}; mode < 3; ++mode) {
            assembly.topology = mode == 0 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST : mode == 1 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            depth_state.depthWriteEnable = mode == 1 ? VK_FALSE : VK_TRUE;
            raster.depthBiasEnable = mode == 0 ? VK_TRUE : VK_FALSE; raster.depthBiasConstantFactor = 1.F; raster.depthBiasSlopeFactor = 1.F;
            auto* pipeline{mode == 0 ? &triangles_pipeline : mode == 1 ? &lines_pipeline : &points_pipeline};
            Check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, pipeline), "Create graphics pipeline");
        }
        vkDestroyShaderModule(device, vertex, nullptr); vkDestroyShaderModule(device, fragment, nullptr);
    } catch (...) {
        if (vertex) vkDestroyShaderModule(device, vertex, nullptr);
        if (fragment) vkDestroyShaderModule(device, fragment, nullptr);
        throw;
    }
}

void Renderer::Draw() {
    if (resized) {
        Check(vkDeviceWaitIdle(device), "Resize wait"); DestroySwapchain(); CreateSwapchain();
    }
    if (!swapchain || glfwWindowShouldClose(window)) return;
    Check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "Frame fence");
    std::uint32_t image{};
    const auto acquired{vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, image_available, VK_NULL_HANDLE, &image)};
    if (acquired == VK_ERROR_OUT_OF_DATE_KHR) { resized = true; return; }
    if (acquired != VK_SUBOPTIMAL_KHR) Check(acquired, "Acquire swap image");
    Check(vkResetCommandBuffer(command, 0), "Reset command buffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    Check(vkBeginCommandBuffer(command, &begin), "Begin command buffer");
    std::array<VkClearValue, 2> clear{}; clear[0].color = {{.035F, .045F, .065F, 1.F}}; clear[1].depthStencil = {1.F, 0};
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO}; pass.renderPass = render_pass; pass.framebuffer = framebuffers[image]; pass.renderArea.extent = extent; pass.clearValueCount = 2; pass.pClearValues = clear.data();
    vkCmdBeginRenderPass(command, &pass, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport viewport{0.F, 0.F, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.F, 1.F}; VkRect2D scissor{{0, 0}, extent};
    vkCmdSetViewport(command, 0, 1, &viewport); vkCmdSetScissor(command, 0, 1, &scissor);
    const Vec3 eye{target+Vec3{std::sin(yaw)*std::cos(pitch), std::sin(pitch), std::cos(yaw)*std::cos(pitch)}*distance};
    Push push{Perspective(static_cast<float>(extent.width)/static_cast<float>(extent.height))*LookAt(eye, target), {semantic ? 1.F : 0.F, 0.F, 0.F, 0.F}};
    vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Push), &push);
    constexpr VkDeviceSize offset{};
    vkCmdBindVertexBuffers(command, 0, 1, &vertices.handle, &offset);
    if (points || !index_count) {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, points_pipeline); vkCmdDraw(command, vertex_count, 1, 0, 0);
    } else {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, triangles_pipeline);
        vkCmdBindIndexBuffer(command, indices.handle, 0, VK_INDEX_TYPE_UINT32); vkCmdDrawIndexed(command, index_count, 1, 0, 0, 0);
    }
    if (line_vertices.handle) {
        push.settings[1] = 1.F; vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Push), &push);
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, lines_pipeline); vkCmdBindVertexBuffers(command, 0, 1, &line_vertices.handle, &offset);
        if (show_wire) vkCmdDraw(command, wire_count, 1, boundary_count+segmentation_count, 0);
        if (show_boundary) vkCmdDraw(command, boundary_count, 1, 0, 0);
        if (show_segmentation) vkCmdDraw(command, segmentation_count, 1, boundary_count, 0);
    }
    vkCmdEndRenderPass(command); Check(vkEndCommandBuffer(command), "End command buffer");
    const VkPipelineStageFlags wait_stage{VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.waitSemaphoreCount = 1; submit.pWaitSemaphores = &image_available; submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1; submit.pCommandBuffers = &command; submit.signalSemaphoreCount = 1; submit.pSignalSemaphores = &present_ready[image];
    Check(vkResetFences(device, 1, &fence), "Reset frame fence"); Check(vkQueueSubmit(queue, 1, &submit, fence), "Submit frame");
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR}; present.waitSemaphoreCount = 1; present.pWaitSemaphores = &present_ready[image]; present.swapchainCount = 1; present.pSwapchains = &swapchain; present.pImageIndices = &image;
    const auto result{vkQueuePresentKHR(queue, &present)};
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || acquired == VK_SUBOPTIMAL_KHR) resized = true;
    else Check(result, "Present frame");
}

void Renderer::UpdateTitle() {
    const std::string title{"VisionMesh | " + mesh_path.filename().string() + " | " + std::to_string(analysis.vertex_count) + " vertices / " + std::to_string(analysis.face_count) + " triangles | " + (semantic ? "Labels" : "RGB") + " | B boundary S segments W wire P points R Reload"};
    glfwSetWindowTitle(window, title.c_str());
}
void Renderer::Reload() {
    // Parse before replacing current data, so an incomplete file keeps the old View.
    Mesh new_mesh;
    Analysis new_analysis;
    try {
        new_mesh = readMesh(mesh_path.string().c_str());
        if (new_mesh.vertices.empty()) throw std::runtime_error("Reloaded mesh is empty.");
        new_analysis = analyze({new_mesh.vertices, new_mesh.faces});
    } catch (const std::exception& error) {
        std::cerr << "Reload failed; keeping previous mesh: " << error.what() << '\n'; return;
    }
    Check(vkDeviceWaitIdle(device), "Reload wait");
    mesh = std::move(new_mesh); analysis = std::move(new_analysis);
    // Device failures propagate to main and terminate cleanly rather than Draw
    // mismatched CPU/GPU data. UploadMesh commits replacement buffers atomically.
    UploadMesh(); UpdateTitle();
}
void Renderer::KeyCallback(GLFWwindow* window, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;
    auto& self{*static_cast<Renderer*>(glfwGetWindowUserPointer(window))};
    switch (key) {
        case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(window, GLFW_TRUE); break;
        case GLFW_KEY_1: self.semantic = false; break;
        case GLFW_KEY_2: self.semantic = true; break;
        case GLFW_KEY_B: self.show_boundary = !self.show_boundary; break;
        case GLFW_KEY_S: self.show_segmentation = !self.show_segmentation; break;
        case GLFW_KEY_W: self.show_wire = !self.show_wire; break;
        case GLFW_KEY_P: self.points = !self.points; break;
        case GLFW_KEY_R: self.reload_requested = true; break;
        case GLFW_KEY_HOME: self.yaw = self.pitch = 0.F; self.distance = 3.F; self.target = {}; break;
        default: break;
    }
    self.UpdateTitle();
}
void Renderer::CursorCallback(GLFWwindow* window, double x, double y) {
    auto& self{*static_cast<Renderer*>(glfwGetWindowUserPointer(window))};
    const auto dx{static_cast<float>(x-self.cursor_x)}, dy{static_cast<float>(y-self.cursor_y)};
    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
        self.yaw -= dx*.006F; self.pitch = std::clamp(self.pitch+dy*.006F, -1.5F, 1.5F);
    }
    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
        const Vec3 right{std::cos(self.yaw), 0.F, -std::sin(self.yaw)};
        const Vec3 up{-std::sin(self.yaw)*std::sin(self.pitch), std::cos(self.pitch), -std::cos(self.yaw)*std::sin(self.pitch)};
        self.target = self.target + right*(-dx*.0015F*self.distance) + up*(dy*.0015F*self.distance);
    }
    self.cursor_x = x; self.cursor_y = y;
}
void Renderer::ScrollCallback(GLFWwindow* window, double, double y) {
    auto& self{*static_cast<Renderer*>(glfwGetWindowUserPointer(window))};
    self.distance = std::clamp(self.distance*std::exp(-static_cast<float>(y)*.12F), .15F, 100.F);
}
} // namespace vm

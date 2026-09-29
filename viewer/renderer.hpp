#pragma once
#include "visionmesh/mesh.hpp"
#include "math.hpp"
#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>
#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace vm {
struct Vertex { Vec3 position, normal, color, semantic; };
struct Buffer { VkBuffer handle{}; VkDeviceMemory memory{}; };
struct Push { Mat4 mvp; std::array<float, 4> settings{}; };
class Renderer {
public:
    Renderer() = default;
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    void Run(const std::filesystem::path& mesh, const std::filesystem::path& shaders, bool validation, int frames = 0);
private:
    void Initialize(bool validation);
    void CreateSwapchain();
    void DestroySwapchain();
    void CreatePipelines();
    void UploadMesh();
    void Draw();
    void UpdateTitle();
    void Reload();
    Buffer CreateBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, const void* data);
    void DestroyBuffer(Buffer& buffer);
    std::uint32_t MemoryType(std::uint32_t bits, VkMemoryPropertyFlags properties);
    VkShaderModule Shader(const std::filesystem::path& path);
    static void KeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods);
    static void CursorCallback(GLFWwindow* window, double x, double y);
    static void ScrollCallback(GLFWwindow* window, double x, double y);
    GLFWwindow* window{};
    bool glfw_initialized{}, resized{}, reload_requested{}, semantic{true}, show_boundary{true}, show_segmentation{true}, points{}, show_wire{};
    bool validation_enabled{};
    float yaw{}, pitch{}, distance{3.F};
    Vec3 target{};
    double cursor_x{}, cursor_y{};
    std::filesystem::path mesh_path, shaders;
    Mesh mesh;
    Analysis analysis;
    VkInstance instance{};
    VkDebugUtilsMessengerEXT debug{};
    VkSurfaceKHR surface{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    std::uint32_t queue_family{};
    VkQueue queue{};
    VkSwapchainKHR swapchain{};
    VkFormat format{}, depth_format{};
    VkExtent2D extent{};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkFramebuffer> framebuffers;
    std::vector<VkSemaphore> present_ready; // one per acquired image; presentation owns its wait
    VkImage depth{};
    VkDeviceMemory depth_memory{};
    VkImageView depth_view{};
    VkRenderPass render_pass{};
    VkPipelineLayout pipeline_layout{};
    VkPipeline triangles_pipeline{}, lines_pipeline{}, points_pipeline{};
    VkCommandPool pool{};
    VkCommandBuffer command{};
    VkFence fence{};
    VkSemaphore image_available{};
    Buffer vertices, indices, line_vertices;
    std::uint32_t vertex_count{}, index_count{}, boundary_count{}, segmentation_count{}, wire_count{};
};
} // namespace vm

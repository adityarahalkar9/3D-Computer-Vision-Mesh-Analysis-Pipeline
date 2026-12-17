#include "visionmesh/mesh.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <vector>

namespace {
    // Legacy std::map/std::set edge+duplicate pass for direct before/after benchmarking.
    std::size_t legacyTopologyPass(vm::MeshView mesh) {
        std::map<vm::Edge, std::size_t> edges;
        std::set<std::array<vm::Index, 3>> triangles;
        std::size_t duplicates{0};
        for (std::size_t i{0}; i < mesh.faces.size(); i += 3) {
            std::array<vm::Index, 3> face{mesh.faces[i], mesh.faces[i + 1], mesh.faces[i + 2]};
            auto sorted{face};
            std::sort(sorted.begin(), sorted.end());
            if (!triangles.insert(sorted).second) {
                ++duplicates;
            }
            for (std::size_t j{0}; j < 3; ++j) {
                const vm::Index a{face[j]};
                const vm::Index b{face[(j + 1) % 3]};
                ++edges[a < b ? vm::Edge{a, b} : vm::Edge{b, a}];
            }
        }
        return edges.size() + duplicates;
    }

    vm::Mesh makeGridMesh(std::size_t rows, std::size_t cols) {
        vm::Mesh mesh{};
        mesh.vertices.reserve(rows * cols * 3);
        mesh.colors.reserve(rows * cols * 3);
        mesh.labels.reserve(rows * cols);
        for (std::size_t r{0}; r < rows; ++r) {
            for (std::size_t c{0}; c < cols; ++c) {
                const float x{static_cast<float>(c) * 0.01f};
                const float y{static_cast<float>(r) * 0.01f};
                const float z{1.5f + 0.05f * std::sin(x * 3.0f) * std::cos(y * 3.0f)};
                mesh.vertices.insert(mesh.vertices.end(), {x, y, z});
                mesh.colors.insert(mesh.colors.end(), {0.4f, 0.6f, 0.8f});
                mesh.labels.push_back(static_cast<vm::Index>((r / 64 + c / 64) % 4));
            }
        }
        mesh.faces.reserve((rows - 1) * (cols - 1) * 6);
        for (std::size_t r{0}; r + 1 < rows; ++r) {
            for (std::size_t c{0}; c + 1 < cols; ++c) {
                const auto a{static_cast<vm::Index>(r * cols + c)};
                const auto b{static_cast<vm::Index>(r * cols + c + 1)};
                const auto d{static_cast<vm::Index>((r + 1) * cols + c)};
                const auto e{static_cast<vm::Index>((r + 1) * cols + c + 1)};
                mesh.faces.insert(mesh.faces.end(), {a, d, b, b, d, e});
            }
        }
        return mesh;
    }

    double elapsedMs(std::chrono::steady_clock::time_point start) {
        const auto now{std::chrono::steady_clock::now()};
        return std::chrono::duration<double, std::milli>(now - start).count();
    }
} // namespace

int main() {
    // 501 x 251 grid = 125,751 vertices, 250,000 triangles.
    const auto mesh{makeGridMesh(251, 501)};
    const vm::MeshView view{mesh.vertices, mesh.faces};

    const auto t_legacy{std::chrono::steady_clock::now()};
    const std::size_t legacy_sink{legacyTopologyPass(view)};
    const double legacy_ms{elapsedMs(t_legacy)};

    const auto t_new{std::chrono::steady_clock::now()};
    const auto stats{vm::analyze(view)};
    const double new_ms{elapsedMs(t_new)};

    const auto tmp{std::filesystem::temp_directory_path()};
    const auto bin_path{tmp / "vm_bench_bin.ply"};
    const auto asc_path{tmp / "vm_bench_asc.ply"};

    const auto t_bw{std::chrono::steady_clock::now()};
    vm::writePly(bin_path.string().c_str(), mesh, true);
    const double bin_write_ms{elapsedMs(t_bw)};

    const auto t_br{std::chrono::steady_clock::now()};
    const auto bin_loaded{vm::readPly(bin_path.string().c_str())};
    const double bin_read_ms{elapsedMs(t_br)};
    const auto bin_bytes{std::filesystem::file_size(bin_path)};

    const auto t_aw{std::chrono::steady_clock::now()};
    vm::writePly(asc_path.string().c_str(), mesh, false);
    const double asc_write_ms{elapsedMs(t_aw)};

    const auto t_ar{std::chrono::steady_clock::now()};
    const auto asc_loaded{vm::readPly(asc_path.string().c_str())};
    const double asc_read_ms{elapsedMs(t_ar)};
    const auto asc_bytes{std::filesystem::file_size(asc_path)};

    std::filesystem::remove(bin_path);
    std::filesystem::remove(asc_path);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Mesh: " << stats.vertex_count << " vertices, " << stats.face_count << " triangles\n";
    std::cout << "Legacy std::map/set topology pass: " << legacy_ms << " ms (edges=" << legacy_sink << ")\n";
    std::cout << "New flat-array vm::analyze (full): " << new_ms << " ms (edges=" << stats.unique_edges
              << ", speedup=" << (legacy_ms / std::max(new_ms, 0.01)) << "x)\n";
    std::cout << "Binary PLY: write=" << bin_write_ms << " ms, read=" << bin_read_ms
              << " ms, size=" << (static_cast<double>(bin_bytes) / (1024.0 * 1024.0)) << " MB"
              << " (loaded_verts=" << (bin_loaded.vertices.size() / 3) << ")\n";
    std::cout << "ASCII  PLY: write=" << asc_write_ms << " ms, read=" << asc_read_ms
              << " ms, size=" << (static_cast<double>(asc_bytes) / (1024.0 * 1024.0)) << " MB"
              << " (loaded_verts=" << (asc_loaded.vertices.size() / 3) << ")\n";
    return 0;
}

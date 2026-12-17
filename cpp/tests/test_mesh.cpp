#include "visionmesh/mesh.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    void require(bool condition, const char* message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    void near(double a, double b, double epsilon = 1e-6) {
        require(std::abs(a - b) <= epsilon, "Numerical mismatch");
    }

    void writeBinaryStlCube(const std::filesystem::path& path) {
        // Unit cube [0, 1]^3 with 12 outward-wound triangles.
        const float v[8][3]{
            {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f, 1.0f}
        };
        const int tris[12][3]{
            {0, 2, 1}, {0, 3, 2}, // -Z
            {4, 5, 6}, {4, 6, 7}, // +Z
            {0, 1, 5}, {0, 5, 4}, // -Y
            {2, 3, 7}, {2, 7, 6}, // +Y
            {0, 4, 7}, {0, 7, 3}, // -X
            {1, 2, 6}, {1, 6, 5}  // +X
        };
        std::ofstream out{path, std::ios::binary};
        char header[80]{};
        std::memcpy(header, "VisionMesh unit cube test", 25);
        out.write(header, 80);
        const std::uint32_t count{12};
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        const float zero_normal[3]{0.0f, 0.0f, 0.0f};
        const std::uint16_t attr{0};
        for (int t{0}; t < 12; ++t) {
            out.write(reinterpret_cast<const char*>(zero_normal), 12);
            for (int k{0}; k < 3; ++k) {
                out.write(reinterpret_cast<const char*>(v[tris[t][k]]), 12);
            }
            out.write(reinterpret_cast<const char*>(&attr), 2);
        }
    }
} // namespace

int main() {
    try {
        // 1. Closed tetrahedron topology and exact geometric invariants.
        const std::vector<float> vertices{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
        const std::vector<vm::Index> tetra{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
        const auto result{vm::analyze({vertices, tetra})};
        require(result.closed_edge_manifold, "Tetrahedron must be closed");
        require(result.boundary_edges.empty(), "Tetrahedron has no boundary");
        require(result.unique_edges == 6 && result.connected_components == 1, "Tetrahedron topology");
        near(result.signed_volume, 1.0 / 6.0);
        near(result.surface_area, 1.5 + std::sqrt(3.0) / 2.0);

        // 2. Open mesh, isolated vertex, degenerate, duplicate, non-manifold, winding conflict.
        const std::vector<vm::Index> triangle{0, 1, 2};
        const auto open{vm::analyze({vertices, triangle})};
        near(open.surface_area, 0.5);
        require(open.boundary_edges.size() == 3, "Triangle boundary");
        require(open.isolated_vertices == 1 && open.connected_components == 2, "Isolated vertex included in components");

        const std::vector<vm::Index> degenerate{0, 0, 1};
        require(vm::analyze({vertices, degenerate}).degenerate_faces == 1, "Degenerate face detection");

        const std::vector<vm::Index> duplicate{0, 1, 2, 2, 1, 0};
        require(vm::analyze({vertices, duplicate}).duplicate_faces == 1, "Duplicate detection");

        const std::vector<vm::Index> nonmanifold{0, 1, 2, 1, 0, 3, 0, 1, 3};
        require(vm::analyze({vertices, nonmanifold}).nonmanifold_edges == 1, "Nonmanifold edge detection");

        const std::vector<vm::Index> winding_bad{0, 1, 2, 0, 1, 3};
        require(vm::analyze({vertices, winding_bad}).winding_conflicts == 1, "Winding conflict detection");

        const std::vector<vm::Index> labels{0, 1, 1, 0};
        require(vm::segmentationEdges({vertices, triangle}, labels).size() == 2, "Label crossings");

        bool caught{false};
        try {
            const std::vector<vm::Index> invalid{0, 1, 9};
            vm::analyze({vertices, invalid});
        } catch (const std::out_of_range&) {
            caught = true;
        }
        require(caught, "Out-of-range face rejected");
        require(vm::analyze({{}, {}}).vertex_count == 0, "Empty mesh supported");

        // 3. ASCII PLY round-trip.
        const auto tmp{std::filesystem::temp_directory_path()};
        const auto ascii_ply{tmp / "visionmesh_core_ascii.ply"};
        {
            std::ofstream output{ascii_ply};
            output << "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                   << "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
                   << "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
        }
        const auto loaded_ascii{vm::readPly(ascii_ply.string().c_str())};
        std::filesystem::remove(ascii_ply);
        near(vm::analyze({loaded_ascii.vertices, loaded_ascii.faces}).surface_area, 0.5);
        require(loaded_ascii.colors.size() == 9 && loaded_ascii.labels.size() == 3, "Default PLY attributes");

        // 4. Binary PLY write + read round-trip.
        const auto bin_ply{tmp / "visionmesh_core_binary.ply"};
        vm::Mesh tetra_mesh{};
        tetra_mesh.vertices = vertices;
        tetra_mesh.faces = tetra;
        tetra_mesh.colors = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f};
        tetra_mesh.labels = {0, 1, 2, 3};
        vm::writePly(bin_ply.string().c_str(), tetra_mesh, true);
        const auto loaded_bin{vm::readMesh(bin_ply.string().c_str())};
        std::filesystem::remove(bin_ply);
        require(loaded_bin.vertices == tetra_mesh.vertices, "Binary PLY vertices preserved");
        require(loaded_bin.faces == tetra_mesh.faces, "Binary PLY faces preserved");
        require(loaded_bin.labels == tetra_mesh.labels, "Binary PLY labels preserved");
        require(vm::analyze({loaded_bin.vertices, loaded_bin.faces}).closed_edge_manifold, "Binary PLY manifold preserved");

        // 5. Binary STL reader with vertex welding (unit cube -> 8 vertices, 12 faces, volume = 1.0, area = 6.0).
        const auto bin_stl{tmp / "visionmesh_unit_cube.stl"};
        writeBinaryStlCube(bin_stl);
        const auto cube{vm::readMesh(bin_stl.string().c_str())};
        std::filesystem::remove(bin_stl);
        const auto cube_stats{vm::analyze({cube.vertices, cube.faces})};
        require(cube_stats.vertex_count == 8, "STL vertex welding must produce 8 unique cube vertices");
        require(cube_stats.face_count == 12, "STL cube must have 12 triangles");
        require(cube_stats.closed_edge_manifold, "Welded STL cube must be closed edge-manifold");
        near(cube_stats.surface_area, 6.0, 1e-5);
        near(cube_stats.signed_volume, 1.0, 1e-5);

        // 6. ASCII STL reader with vertex welding.
        const auto ascii_stl{tmp / "visionmesh_tri_ascii.stl"};
        {
            std::ofstream out{ascii_stl};
            out << "solid tri\n"
                << "  facet normal 0 0 1\n"
                << "    outer loop\n"
                << "      vertex 0 0 0\n"
                << "      vertex 2 0 0\n"
                << "      vertex 0 3 0\n"
                << "    endloop\n"
                << "  endfacet\n"
                << "endsolid tri\n";
        }
        const auto tri_stl{vm::readStl(ascii_stl.string().c_str())};
        std::filesystem::remove(ascii_stl);
        near(vm::analyze({tri_stl.vertices, tri_stl.faces}).surface_area, 3.0, 1e-5);

        std::cout << "All native mesh, binary/ASCII PLY, and binary/ASCII STL checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

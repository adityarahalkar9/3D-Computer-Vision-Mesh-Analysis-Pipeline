#include "visionmesh/mesh.hpp"
#include "visionmesh/refine.hpp"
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
        const float v[8][3]{
            {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f, 1.0f}
        };
        const int tris[12][3]{
            {0, 2, 1}, {0, 3, 2},
            {4, 5, 6}, {4, 6, 7},
            {0, 1, 5}, {0, 5, 4},
            {2, 3, 7}, {2, 7, 6},
            {0, 4, 7}, {0, 7, 3},
            {1, 2, 6}, {1, 6, 5}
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

    vm::Mesh makeFlatGrid(std::size_t rows, std::size_t cols, float z_value, float x_offset = 0.0f) {
        vm::Mesh mesh{};
        for (std::size_t r{0}; r < rows; ++r) {
            for (std::size_t c{0}; c < cols; ++c) {
                mesh.vertices.insert(mesh.vertices.end(), {x_offset + static_cast<float>(c) * 0.05f, static_cast<float>(r) * 0.05f, z_value});
            }
        }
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

        // 5. Binary STL reader with vertex welding.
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
            out << "solid tri\n  facet normal 0 0 1\n    outer loop\n"
                << "      vertex 0 0 0\n      vertex 2 0 0\n      vertex 0 3 0\n"
                << "    endloop\n  endfacet\nendsolid tri\n";
        }
        const auto tri_stl{vm::readStl(ascii_stl.string().c_str())};
        std::filesystem::remove(ascii_stl);
        near(vm::analyze({tri_stl.vertices, tri_stl.faces}).surface_area, 3.0, 1e-5);

        // 7. Phase 2: 3D label refinement (speck absorption + depth-jump barrier).
        auto grid{makeFlatGrid(6, 6, 2.0f)};
        std::vector<vm::Index> noisy_labels(36, 1);
        noisy_labels[14] = 2; // Single-vertex speck inside class 1 surface.
        noisy_labels[15] = 2; // 2-vertex speck.
        const vm::RefineConfig rcfg{2, 4, 0.08f, 0.0f};
        const auto refined{vm::refineLabels3d({grid.vertices, grid.faces}, noisy_labels, rcfg)};
        require(refined.refined_labels[14] == 1 && refined.refined_labels[15] == 1, "Speck vertices must be cleaned");
        require(refined.reassigned_vertices == 2, "Exactly 2 speck vertices reassigned");

        // Depth-jump barrier: vertex 0 pulled to z=4.0m with label 3 must NOT be overwritten by z=2.0m neighbors.
        grid.vertices[2] = 4.0f;
        std::vector<vm::Index> barrier_labels(36, 1);
        barrier_labels[0] = 3;
        const auto barrier_res{vm::refineLabels3d({grid.vertices, grid.faces}, barrier_labels, rcfg)};
        require(barrier_res.refined_labels[0] == 3, "Depth discontinuity must block label bleeding");

        // 8. Phase 2: 3D connected-component instance splitting (two disconnected patches of same class -> 2 instances).
        const auto patch_a{makeFlatGrid(4, 4, 1.5f, 0.0f)};
        const auto patch_b{makeFlatGrid(4, 4, 1.5f, 1.0f)};
        vm::Mesh combined{};
        combined.vertices = patch_a.vertices;
        combined.vertices.insert(combined.vertices.end(), patch_b.vertices.begin(), patch_b.vertices.end());
        combined.faces = patch_a.faces;
        const vm::Index offset{16};
        for (const vm::Index idx : patch_b.faces) {
            combined.faces.push_back(idx + offset);
        }
        std::vector<vm::Index> same_class(32, 2); // Both patches share semantic class 2.
        const auto split{vm::splitInstances3d({combined.vertices, combined.faces}, same_class, 8, 0)};
        require(split.instance_count == 2, "Two disconnected patches of same class must produce 2 instances");
        require(split.instance_ids[0] != split.instance_ids[16], "Patches must have distinct instance IDs");
        require(split.instance_classes.size() == 2 && split.instance_classes[0] == 2 && split.instance_classes[1] == 2,
                "Both instances must retain semantic class 2");

        std::cout << "All Phase 1 + Phase 2 native mesh, I/O, refinement, and instance checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

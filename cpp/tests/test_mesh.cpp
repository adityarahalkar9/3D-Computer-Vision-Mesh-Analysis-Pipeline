#include "visionmesh/mesh.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
void near(double a, double b, double epsilon = 1e-6) { require(std::abs(a-b) <= epsilon, "Numerical mismatch"); }
}
int main() {
    try {
        const std::vector<float> vertices{0,0,0, 1,0,0, 0,1,0, 0,0,1};
        const std::vector<vm::Index> tetra{0,2,1, 0,1,3, 0,3,2, 1,2,3};
        const auto result{vm::Analyze({vertices, tetra})};
        require(result.closed_edge_manifold, "Tetrahedron must be closed");
        require(result.boundary_edges.empty(), "Tetrahedron has no boundary");
        require(result.unique_edges == 6 && result.connected_components == 1, "Tetrahedron topology");
        near(result.signed_volume, 1./6.); near(result.surface_area, 1.5+std::sqrt(3.)/2.);
        const std::vector<vm::Index> triangle{0,1,2};
        const auto open{vm::Analyze({vertices, triangle})};
        near(open.surface_area, .5); require(open.boundary_edges.size() == 3, "Triangle boundary");
        require(open.isolated_vertices == 1 && open.connected_components == 2, "Isolated vertex included in components");
        const std::vector<vm::Index> degenerate{0,0,1};
        require(vm::Analyze({vertices, degenerate}).degenerate_faces == 1, "Degenerate face detection");
        const std::vector<vm::Index> duplicate{0,1,2, 2,1,0};
        require(vm::Analyze({vertices, duplicate}).duplicate_faces == 1, "Duplicate detection");
        const std::vector<vm::Index> nonmanifold{0,1,2, 1,0,3, 0,1,3};
        require(vm::Analyze({vertices, nonmanifold}).nonmanifold_edges == 1, "Nonmanifold edge detection");
        const std::vector<vm::Index> labels{0,1,1,0};
        require(vm::SegmentationEdges({vertices, triangle}, labels).size() == 2, "Label crossings");
        bool caught{};
        try { const std::vector<vm::Index> invalid{0,1,9}; vm::Analyze({vertices, invalid}); }
        catch (const std::out_of_range&) { caught = true; }
        require(caught, "Out-of-range face rejected");
        require(vm::Analyze({{}, {}}).vertex_count == 0, "Empty mesh supported");
        const auto path{std::filesystem::temp_directory_path()/"visionmesh_core_test.ply"};
        {
            std::ofstream output{path};
            output << "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
        }
        const auto loaded{vm::ReadPly(path.string().c_str())}; std::filesystem::remove(path);
        near(vm::Analyze({loaded.vertices, loaded.faces}).surface_area, .5);
        require(loaded.colors.size() == 9 && loaded.labels.size() == 3, "Default PLY attributes");
        std::cout << "All native mesh and PLY checks passed.\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}

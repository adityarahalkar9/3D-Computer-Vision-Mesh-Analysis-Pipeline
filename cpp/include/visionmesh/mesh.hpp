#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vm {
    using Index = std::int64_t;
    using Edge = std::array<Index, 2>;

    struct MeshView {
        std::span<const float> vertices;    // flattened N x 3, borrowed for this call
        std::span<const Index> faces;       // flattened M x 3
    };

    struct Analysis {
        std::size_t vertex_count{};
        std::size_t face_count{};
        std::size_t degenerate_faces{};
        std::size_t duplicate_faces{};
        std::size_t unique_edges{};
        std::size_t nonmanifold_edges{};
        std::size_t winding_conflicts{};
        std::size_t connected_components{};
        std::size_t isolated_vertices{};
        double surface_area{};
        double signed_volume{};
        bool closed_edge_manifold{};
        std::array<float, 3> bounds_min{};
        std::array<float, 3> bounds_max{};
        std::vector<float> normals;
        std::vector<Edge> boundary_edges;
    };

    struct Mesh {
        std::vector<float> vertices;
        std::vector<float> colors;
        std::vector<Index> faces;
        std::vector<Index> labels;
    };

    void validate(MeshView mesh);

    Analysis analyze(MeshView mesh, double area_epsilon = 1e-12);

    std::vector<Edge> segmentationEdges(MeshView mesh, std::span<const Index> labels);

    Mesh readPly(const char* filename);

    void writePly(const char* filename, const Mesh& mesh, bool binary = true);

    Mesh readStl(const char* filename);

    Mesh readMesh(const char* filename);
} // namespace vm

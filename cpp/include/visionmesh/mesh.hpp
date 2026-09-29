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
        std::size_t vertex_count{}, face_count{}, degenerate_faces{}, duplicate_faces{};
        std::size_t unique_edges{}, nonmanifold_edges{}, winding_conflicts{};
        std::size_t connected_components{}, isolated_vertices{};
        double surface_area{}, signed_volume{};
        bool closed_edge_manifold{};
        std::array<float, 3> bounds_min{}, bounds_max{};
        std::vector<float> normals;
        std::vector<Edge> boundary_edges;
    };

    void Validate(MeshView mesh);

    Analysis Analyze(MeshView mesh, double area_epsilon = 1e-12);

    std::vector<Edge> SegmentationEdges(MeshView mesh, std::span<const Index> labels);

    struct Mesh {
        std::vector<float> vertices, colors;
        std::vector<Index> faces, labels;
    };

    Mesh ReadPly(const char* filename);
}
#pragma once
#include "visionmesh/mesh.hpp"
#include <cstddef>
#include <span>
#include <vector>

namespace vm {
    struct RefineConfig {
        std::size_t iterations{2};
        std::size_t min_component_vertices{12};
        float max_relative_depth_jump{0.08f};
        float max_edge_length_m{0.0f}; // 0 disables absolute edge-length cutoff
    };

    struct RefineResult {
        std::vector<Index> refined_labels;
        std::size_t reassigned_vertices{};
        std::size_t absorbed_islands{};
    };

    struct InstanceSplitResult {
        std::vector<Index> instance_ids;
        std::vector<Index> instance_classes;       // indexed by (instance_id - 1)
        std::vector<std::size_t> instance_counts;  // vertex count per instance_id
        std::size_t instance_count{};
    };

    RefineResult refineLabels3d(
        MeshView mesh,
        std::span<const Index> labels,
        const RefineConfig& config = RefineConfig{}
    );

    InstanceSplitResult splitInstances3d(
        MeshView mesh,
        std::span<const Index> class_labels,
        std::size_t min_instance_vertices = 16,
        Index background_label = 0
    );
} // namespace vm

#include "visionmesh/refine.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vm {
    namespace {
        struct Adjacency {
            std::vector<std::size_t> offsets;
            std::vector<std::size_t> neighbors;
        };

        bool edgeAllowed(
            std::span<const float> vertices,
            std::size_t a,
            std::size_t b,
            float max_rel_depth_jump,
            float max_edge_len_sq
        ) noexcept {
            const float ax{vertices[3 * a]};
            const float ay{vertices[3 * a + 1]};
            const float az{vertices[3 * a + 2]};
            const float bx{vertices[3 * b]};
            const float by{vertices[3 * b + 1]};
            const float bz{vertices[3 * b + 2]};

            if (max_edge_len_sq > 0.0f) {
                const float dx{ax - bx};
                const float dy{ay - by};
                const float dz{az - bz};
                if (dx * dx + dy * dy + dz * dz > max_edge_len_sq) {
                    return false;
                }
            }
            if (max_rel_depth_jump > 0.0f) {
                const float min_z{std::min(std::abs(az), std::abs(bz))};
                if (min_z > 1e-6f && std::abs(az - bz) > max_rel_depth_jump * min_z) {
                    return false;
                }
            }
            return true;
        }

        Adjacency buildAdjacency(
            MeshView mesh,
            float max_rel_depth_jump,
            float max_edge_length_m
        ) {
            const std::size_t vcount{mesh.vertices.size() / 3};
            const float max_edge_len_sq{max_edge_length_m > 0.0f ? max_edge_length_m * max_edge_length_m : 0.0f};

            std::vector<std::pair<std::size_t, std::size_t>> directed;
            directed.reserve(mesh.faces.size() * 2);

            for (std::size_t i{0}; i < mesh.faces.size(); i += 3) {
                const std::size_t tri[3]{
                    static_cast<std::size_t>(mesh.faces[i]),
                    static_cast<std::size_t>(mesh.faces[i + 1]),
                    static_cast<std::size_t>(mesh.faces[i + 2])
                };
                for (std::size_t j{0}; j < 3; ++j) {
                    const std::size_t a{tri[j]};
                    const std::size_t b{tri[(j + 1) % 3]};
                    if (a == b) {
                        continue;
                    }
                    if (!edgeAllowed(mesh.vertices, a, b, max_rel_depth_jump, max_edge_len_sq)) {
                        continue;
                    }
                    directed.emplace_back(a, b);
                    directed.emplace_back(b, a);
                }
            }

            std::sort(directed.begin(), directed.end());
            directed.erase(std::unique(directed.begin(), directed.end()), directed.end());

            Adjacency adj{};
            adj.offsets.assign(vcount + 1, 0);
            for (const auto& [u, v] : directed) {
                ++adj.offsets[u + 1];
            }
            for (std::size_t i{0}; i < vcount; ++i) {
                adj.offsets[i + 1] += adj.offsets[i];
            }
            adj.neighbors.resize(directed.size());
            std::vector<std::size_t> cursor{adj.offsets};
            for (const auto& [u, v] : directed) {
                adj.neighbors[cursor[u]++] = v;
            }
            return adj;
        }

        Index majorityLabel(std::vector<Index>& votes, Index fallback) {
            if (votes.empty()) {
                return fallback;
            }
            std::sort(votes.begin(), votes.end());
            Index best_label{fallback};
            std::size_t best_count{0};
            std::size_t i{0};
            while (i < votes.size()) {
                const Index candidate{votes[i]};
                std::size_t j{i + 1};
                while (j < votes.size() && votes[j] == candidate) {
                    ++j;
                }
                const std::size_t count{j - i};
                if (count > best_count || (count == best_count && candidate == fallback)) {
                    best_count = count;
                    best_label = candidate;
                }
                i = j;
            }
            return best_label;
        }
    } // namespace

    RefineResult refineLabels3d(
        MeshView mesh,
        std::span<const Index> labels,
        const RefineConfig& config
    ) {
        validate(mesh);
        const std::size_t vcount{mesh.vertices.size() / 3};
        if (labels.size() != vcount) {
            throw std::invalid_argument("One label per vertex is required for refineLabels3d.");
        }

        RefineResult result{};
        result.refined_labels.assign(labels.begin(), labels.end());
        if (vcount == 0 || mesh.faces.empty()) {
            return result;
        }

        const Adjacency adj{buildAdjacency(mesh, config.max_relative_depth_jump, config.max_edge_length_m)};

        // 1. Iterative 3D neighborhood majority voting across smooth geometry edges.
        std::vector<Index> next_labels(vcount);
        std::vector<Index> votes;
        for (std::size_t iter{0}; iter < config.iterations; ++iter) {
            bool changed{false};
            for (std::size_t v{0}; v < vcount; ++v) {
                const std::size_t start{adj.offsets[v]};
                const std::size_t end{adj.offsets[v + 1]};
                const Index self_label{result.refined_labels[v]};
                if (start == end) {
                    next_labels[v] = self_label;
                    continue;
                }
                votes.clear();
                votes.push_back(self_label);
                for (std::size_t k{start}; k < end; ++k) {
                    votes.push_back(result.refined_labels[adj.neighbors[k]]);
                }
                const Index winner{majorityLabel(votes, self_label)};
                next_labels[v] = winner;
                if (winner != self_label) {
                    changed = true;
                }
            }
            result.refined_labels.swap(next_labels);
            if (!changed) {
                break;
            }
        }

        // 2. Small-island absorption: absorb tiny label specks into surrounding 3D neighbors.
        if (config.min_component_vertices > 1) {
            std::vector<std::uint8_t> visited(vcount, 0);
            std::vector<std::size_t> component;
            std::vector<Index> border_votes;
            std::queue<std::size_t> frontier;

            for (std::size_t seed{0}; seed < vcount; ++seed) {
                if (visited[seed] != 0) {
                    continue;
                }
                const Index comp_label{result.refined_labels[seed]};
                component.clear();
                border_votes.clear();
                visited[seed] = 1;
                frontier.push(seed);

                while (!frontier.empty()) {
                    const std::size_t u{frontier.front()};
                    frontier.pop();
                    component.push_back(u);
                    for (std::size_t k{adj.offsets[u]}; k < adj.offsets[u + 1]; ++k) {
                        const std::size_t nb{adj.neighbors[k]};
                        const Index nb_label{result.refined_labels[nb]};
                        if (nb_label == comp_label) {
                            if (visited[nb] == 0) {
                                visited[nb] = 1;
                                frontier.push(nb);
                            }
                        } else {
                            border_votes.push_back(nb_label);
                        }
                    }
                }

                if (component.size() < config.min_component_vertices && !border_votes.empty()) {
                    const Index replacement{majorityLabel(border_votes, comp_label)};
                    if (replacement != comp_label) {
                        for (const std::size_t v : component) {
                            result.refined_labels[v] = replacement;
                        }
                        ++result.absorbed_islands;
                    }
                }
            }
        }

        for (std::size_t i{0}; i < vcount; ++i) {
            if (result.refined_labels[i] != labels[i]) {
                ++result.reassigned_vertices;
            }
        }
        return result;
    }

    InstanceSplitResult splitInstances3d(
        MeshView mesh,
        std::span<const Index> class_labels,
        std::size_t min_instance_vertices,
        Index background_label
    ) {
        validate(mesh);
        const std::size_t vcount{mesh.vertices.size() / 3};
        if (class_labels.size() != vcount) {
            throw std::invalid_argument("One class label per vertex is required for splitInstances3d.");
        }

        InstanceSplitResult result{};
        result.instance_ids.assign(vcount, 0);
        if (vcount == 0 || mesh.faces.empty()) {
            return result;
        }

        // Build full face adjacency (depth discontinuities are already absent from mesh faces).
        const Adjacency adj{buildAdjacency(mesh, 0.0f, 0.0f)};

        std::vector<std::uint8_t> visited(vcount, 0);
        std::vector<std::size_t> component;
        std::queue<std::size_t> frontier;

        for (std::size_t seed{0}; seed < vcount; ++seed) {
            if (visited[seed] != 0 || class_labels[seed] == background_label) {
                continue;
            }
            const Index cls{class_labels[seed]};
            component.clear();
            visited[seed] = 1;
            frontier.push(seed);

            while (!frontier.empty()) {
                const std::size_t u{frontier.front()};
                frontier.pop();
                component.push_back(u);
                for (std::size_t k{adj.offsets[u]}; k < adj.offsets[u + 1]; ++k) {
                    const std::size_t nb{adj.neighbors[k]};
                    if (visited[nb] == 0 && class_labels[nb] == cls) {
                        visited[nb] = 1;
                        frontier.push(nb);
                    }
                }
            }

            if (component.size() >= min_instance_vertices) {
                ++result.instance_count;
                const Index id{static_cast<Index>(result.instance_count)};
                for (const std::size_t v : component) {
                    result.instance_ids[v] = id;
                }
                result.instance_classes.push_back(cls);
                result.instance_counts.push_back(component.size());
            }
        }

        return result;
    }
} // namespace vm

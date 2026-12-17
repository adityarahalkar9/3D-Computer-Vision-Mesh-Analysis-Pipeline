#include "visionmesh/mesh.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace vm {
    namespace {
        struct DisjointSet {
            std::vector<std::size_t> parent;
            std::vector<std::size_t> size;

            explicit DisjointSet(std::size_t count) : parent(count), size(count, 1) {
                std::iota(parent.begin(), parent.end(), std::size_t{0});
            }

            std::size_t find(std::size_t v) {
                while (parent[v] != v) {
                    parent[v] = parent[parent[v]];
                    v = parent[v];
                }
                return v;
            }

            void unite(std::size_t a, std::size_t b) {
                a = find(a);
                b = find(b);
                if (a == b) {
                    return;
                }
                if (size[a] < size[b]) {
                    std::swap(a, b);
                }
                parent[b] = a;
                size[a] += size[b];
            }
        };

        struct HalfEdgeRecord {
            Index lo{};
            Index hi{};
            std::int8_t orientation{};

            bool operator<(const HalfEdgeRecord& other) const noexcept {
                if (lo != other.lo) {
                    return lo < other.lo;
                }
                return hi < other.hi;
            }
        };

        inline Edge edgeKey(Index a, Index b) noexcept {
            return a < b ? Edge{a, b} : Edge{b, a};
        }
    } // namespace

    void validate(MeshView mesh) {
        if (mesh.vertices.size() % 3 != 0 || mesh.faces.size() % 3 != 0) {
            throw std::invalid_argument("Vertices and faces must have three columns.");
        }
        for (const float value : mesh.vertices) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Non-finite vertex coordinate.");
            }
        }
        const std::size_t count{mesh.vertices.size() / 3};
        for (const Index index : mesh.faces) {
            if (index < 0 || static_cast<std::size_t>(index) >= count) {
                throw std::out_of_range("Face index outside vertex array.");
            }
        }
    }

    Analysis analyze(MeshView mesh, double area_epsilon) {
        validate(mesh);
        if (!std::isfinite(area_epsilon) || area_epsilon < 0.0) {
            throw std::invalid_argument("Area epsilon must be finite and nonnegative.");
        }

        Analysis result{};
        result.vertex_count = mesh.vertices.size() / 3;
        result.face_count = mesh.faces.size() / 3;
        result.normals.resize(mesh.vertices.size(), 0.0f);
        if (result.vertex_count == 0) {
            return result;
        }

        for (std::size_t axis{0}; axis < 3; ++axis) {
            float lo{mesh.vertices[axis]};
            float hi{lo};
            for (std::size_t i{axis + 3}; i < mesh.vertices.size(); i += 3) {
                const float val{mesh.vertices[i]};
                if (val < lo) {
                    lo = val;
                }
                if (val > hi) {
                    hi = val;
                }
            }
            result.bounds_min[axis] = lo;
            result.bounds_max[axis] = hi;
        }

        DisjointSet sets{result.vertex_count};
        std::vector<std::uint8_t> used(result.vertex_count, 0);
        std::vector<double> normals(mesh.vertices.size(), 0.0);

        // Flat contiguous arrays instead of std::map/std::set tree allocations.
        std::vector<std::array<Index, 3>> sorted_faces;
        sorted_faces.reserve(result.face_count);

        std::vector<HalfEdgeRecord> half_edges;
        half_edges.reserve(result.face_count * 3);

        for (std::size_t i{0}; i < mesh.faces.size(); i += 3) {
            const Index f0{mesh.faces[i]};
            const Index f1{mesh.faces[i + 1]};
            const Index f2{mesh.faces[i + 2]};

            std::array<Index, 3> sorted{f0, f1, f2};
            if (sorted[0] > sorted[1]) {
                std::swap(sorted[0], sorted[1]);
            }
            if (sorted[1] > sorted[2]) {
                std::swap(sorted[1], sorted[2]);
            }
            if (sorted[0] > sorted[1]) {
                std::swap(sorted[0], sorted[1]);
            }
            sorted_faces.push_back(sorted);

            const std::size_t v0{static_cast<std::size_t>(f0) * 3};
            const std::size_t v1{static_cast<std::size_t>(f1) * 3};
            const std::size_t v2{static_cast<std::size_t>(f2) * 3};

            const double ax{mesh.vertices[v0]};
            const double ay{mesh.vertices[v0 + 1]};
            const double az{mesh.vertices[v0 + 2]};

            const double ux{static_cast<double>(mesh.vertices[v1]) - ax};
            const double uy{static_cast<double>(mesh.vertices[v1 + 1]) - ay};
            const double uz{static_cast<double>(mesh.vertices[v1 + 2]) - az};

            const double vx{static_cast<double>(mesh.vertices[v2]) - ax};
            const double vy{static_cast<double>(mesh.vertices[v2 + 1]) - ay};
            const double vz{static_cast<double>(mesh.vertices[v2 + 2]) - az};

            const double cx{uy * vz - uz * vy};
            const double cy{uz * vx - ux * vz};
            const double cz{ux * vy - uy * vx};

            const double length{std::sqrt(cx * cx + cy * cy + cz * cz)};
            if (length <= 2.0 * area_epsilon) {
                ++result.degenerate_faces;
                continue;
            }

            result.surface_area += 0.5 * length;
            result.signed_volume += (ax * cx + ay * cy + az * cz) / 6.0;

            used[static_cast<std::size_t>(f0)] = 1;
            used[static_cast<std::size_t>(f1)] = 1;
            used[static_cast<std::size_t>(f2)] = 1;

            normals[v0] += cx;
            normals[v0 + 1] += cy;
            normals[v0 + 2] += cz;
            normals[v1] += cx;
            normals[v1 + 1] += cy;
            normals[v1 + 2] += cz;
            normals[v2] += cx;
            normals[v2 + 1] += cy;
            normals[v2 + 2] += cz;

            const std::array<Index, 3> face{f0, f1, f2};
            for (std::size_t j{0}; j < 3; ++j) {
                const Index a_idx{face[j]};
                const Index b_idx{face[(j + 1) % 3]};
                if (a_idx < b_idx) {
                    half_edges.push_back(HalfEdgeRecord{a_idx, b_idx, 1});
                } else {
                    half_edges.push_back(HalfEdgeRecord{b_idx, a_idx, -1});
                }
                sets.unite(static_cast<std::size_t>(a_idx), static_cast<std::size_t>(b_idx));
            }
        }

        // Duplicate face count via in-place sort + linear scan.
        std::sort(sorted_faces.begin(), sorted_faces.end());
        for (std::size_t i{1}; i < sorted_faces.size(); ++i) {
            if (sorted_faces[i] == sorted_faces[i - 1]) {
                ++result.duplicate_faces;
            }
        }

        // Vertex normals, isolated vertices, and connected components.
        for (std::size_t i{0}; i < result.vertex_count; ++i) {
            if (used[i] == 0) {
                ++result.isolated_vertices;
            }
            if (sets.find(i) == i) {
                ++result.connected_components;
            }
            const double nx{normals[3 * i]};
            const double ny{normals[3 * i + 1]};
            const double nz{normals[3 * i + 2]};
            const double length{std::sqrt(nx * nx + ny * ny + nz * nz)};
            if (length > 0.0) {
                const double inv_length{1.0 / length};
                result.normals[3 * i] = static_cast<float>(nx * inv_length);
                result.normals[3 * i + 1] = static_cast<float>(ny * inv_length);
                result.normals[3 * i + 2] = static_cast<float>(nz * inv_length);
            }
        }

        // Edge incidence via in-place sort + linear run-length scan.
        std::sort(half_edges.begin(), half_edges.end());
        std::size_t edge_cursor{0};
        while (edge_cursor < half_edges.size()) {
            const Index lo{half_edges[edge_cursor].lo};
            const Index hi{half_edges[edge_cursor].hi};
            std::size_t count{0};
            int orientation_sum{0};
            while (edge_cursor < half_edges.size()
                   && half_edges[edge_cursor].lo == lo
                   && half_edges[edge_cursor].hi == hi) {
                ++count;
                orientation_sum += half_edges[edge_cursor].orientation;
                ++edge_cursor;
            }
            ++result.unique_edges;
            if (count == 1) {
                result.boundary_edges.push_back(Edge{lo, hi});
            } else if (count > 2) {
                ++result.nonmanifold_edges;
            } else if (orientation_sum != 0) {
                ++result.winding_conflicts;
            }
        }

        result.closed_edge_manifold = result.unique_edges > 0
            && result.boundary_edges.empty()
            && result.nonmanifold_edges == 0
            && result.winding_conflicts == 0
            && result.duplicate_faces == 0
            && result.degenerate_faces == 0
            && result.isolated_vertices == 0;
        return result;
    }

    std::vector<Edge> segmentationEdges(MeshView mesh, std::span<const Index> labels) {
        validate(mesh);
        if (labels.size() != mesh.vertices.size() / 3) {
            throw std::invalid_argument("One label per vertex is required.");
        }

        std::vector<Edge> crossings;
        crossings.reserve(mesh.faces.size() / 4);
        for (std::size_t i{0}; i < mesh.faces.size(); i += 3) {
            for (std::size_t j{0}; j < 3; ++j) {
                const Index a{mesh.faces[i + j]};
                const Index b{mesh.faces[i + (j + 1) % 3]};
                if (labels[static_cast<std::size_t>(a)] != labels[static_cast<std::size_t>(b)]) {
                    crossings.push_back(edgeKey(a, b));
                }
            }
        }
        std::sort(crossings.begin(), crossings.end());
        crossings.erase(std::unique(crossings.begin(), crossings.end()), crossings.end());
        return crossings;
    }

    Mesh readMesh(const char* filename) {
        std::string ext{std::filesystem::path{filename}.extension().string()};
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (ext == ".ply") {
            return readPly(filename);
        }
        if (ext == ".stl") {
            return readStl(filename);
        }
        throw std::runtime_error("Unsupported mesh format (expected .ply or .stl): " + std::string{filename});
    }
} // namespace vm

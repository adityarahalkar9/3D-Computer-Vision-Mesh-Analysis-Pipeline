#include "visionmesh/mesh.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace vm{
    namespace{
        struct DisjointSet{
            std::vector<std::size_t> parent, size;
            explicit DisjointSet(std::size_t n) : parent(n), size(n, 1){
                std::iota(parent.begin(), parent.end(), 0);
            }
            std::size_t Find(std::size_t v){
                while (parent[v] != v) { parent[v] = parent[parent[v]]; v = parent[v]; }
                return v;
            }
            void Unite(std::size_t a, std::size_t b){
                a = Find(a); b = Find(b);
                if (a == b) return;
                if (size[a] < size[b]) std::swap(a, b);
                parent[b] = a; size[a] += size[b];
            }
        };
        struct Incidence{
            std::size_t count{}; int orientation{};
        };
        Edge EdgeKey(Index a, Index b){
            return {std::min(a, b), std::max(a, b)};}
        }
        void Validate(MeshView mesh){
            if(mesh.vertices.size() % 3 || mesh.faces.size() % 3){
                throw std::invalid_argument("Vertices and faces must have three columns.");
            }
            for(const auto value : mesh.vertices){
                if(!std::isfinite(value)){
                    throw std::invalid_argument("Non-finite vertex coordinate.");
                }
            }
            const auto count{mesh.vertices.size() / 3};
            for(const auto index : mesh.faces){
                if(index < 0 || static_cast<std::size_t>(index) >= count){
                    throw std::out_of_range("Face index outside vertex array.");
                }
            }
        }

        Analysis Analyze(MeshView mesh, double area_epsilon){
            Validate(mesh);
            if(!std::isfinite(area_epsilon) || area_epsilon < 0){
                throw std::invalid_argument("Area epsilon must be finite and nonnegative.");
            }
            Analysis result{};
            result.vertex_count = mesh.vertices.size() / 3;
            result.face_count = mesh.faces.size() / 3;
            result.normals.resize(mesh.vertices.size(), 0.F);
            if(result.vertex_count == 0){
                return result;
            }
            for (std::size_t axis{}; axis < 3; ++axis){
                result.bounds_min[axis] = result.bounds_max[axis] = mesh.vertices[axis];
                for (std::size_t i{axis}; i < mesh.vertices.size(); i += 3){
                    result.bounds_min[axis] = std::min(result.bounds_min[axis], mesh.vertices[i]);
                    result.bounds_max[axis] = std::max(result.bounds_max[axis], mesh.vertices[i]);
                }
            }
            DisjointSet sets{result.vertex_count};
            std::vector<bool> used(result.vertex_count, false);
            std::map<Edge, Incidence> edges;
            std::set<std::array<Index, 3>> triangles;
            std::vector<double> normals(mesh.vertices.size(), 0.);
            for (std::size_t i{}; i < mesh.faces.size(); i += 3){
                std::array<Index, 3> face{mesh.faces[i], mesh.faces[i + 1], mesh.faces[i + 2]};
                auto sorted{face}; std::sort(sorted.begin(), sorted.end());
                if(!triangles.insert(sorted).second){ 
                    ++result.duplicate_faces; 
                }
                std::array<double, 3> a{}, u{}, v{}, cross{};
                for (std::size_t k{}; k < 3; ++k){
                    a[k] = mesh.vertices[3 * face[0] + k];
                    u[k] = mesh.vertices[3 * face[1] + k] - a[k];
                    v[k] = mesh.vertices[3 * face[2] + k] - a[k];
                }
                cross = {u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]};
                const double length{std::hypot(cross[0], cross[1], cross[2])};
                if (length <= 2. * area_epsilon){
                    ++result.degenerate_faces; continue; 
                }
                result.surface_area += .5 * length;
                result.signed_volume += (a[0]*cross[0]+a[1]*cross[1]+a[2]*cross[2]) / 6.;
                for (const auto index : face){
                    used[index] = true;
                    for (std::size_t k{}; k < 3; ++k) normals[3 * index + k] += cross[k];
                }
                for (std::size_t j{}; j < 3; ++j){
                    const auto a_index{face[j]}, b_index{face[(j + 1) % 3]};
                    auto& edge{edges[EdgeKey(a_index, b_index)]};
                    ++edge.count; edge.orientation += a_index < b_index ? 1 : -1;
                    sets.Unite(static_cast<std::size_t>(a_index), static_cast<std::size_t>(b_index));
                }
            }
            for (std::size_t i{}; i < result.vertex_count; ++i){
                if (!used[i]) ++result.isolated_vertices;
                if (sets.Find(i) == i) ++result.connected_components;
                const double length{std::hypot(normals[3*i], normals[3*i+1], normals[3*i+2])};
                if (length > 0.) 
                    for(std::size_t k{}; k < 3; ++k){
                        result.normals[3 * i + k] = static_cast<float>(normals[3 * i + k] / length);
                    }
            }
            result.unique_edges = edges.size();
            for (const auto& [key, incidence] : edges){
                if (incidence.count == 1) result.boundary_edges.push_back(key);
                if (incidence.count > 2) ++result.nonmanifold_edges;
                if (incidence.count == 2 && incidence.orientation != 0) ++result.winding_conflicts;
            }
            result.closed_edge_manifold = !edges.empty() && result.boundary_edges.empty()
                && result.nonmanifold_edges == 0 && result.winding_conflicts == 0
                && result.duplicate_faces == 0 && result.degenerate_faces == 0
                && result.isolated_vertices == 0;
            return result;
        }
        std::vector<Edge> SegmentationEdges(MeshView mesh, std::span<const Index> labels){
            Validate(mesh);
            if (labels.size() != mesh.vertices.size() / 3)
                throw std::invalid_argument("One label per vertex is required.");
            std::set<Edge> unique;
            for (std::size_t i{}; i < mesh.faces.size(); i += 3)
                for (std::size_t j{}; j < 3; ++j){
                    const auto a{mesh.faces[i+j]}, b{mesh.faces[i+(j+1)%3]};
                    if (labels[a] != labels[b]) unique.insert(EdgeKey(a, b));
                }
            return {unique.begin(), unique.end()};
        }
}

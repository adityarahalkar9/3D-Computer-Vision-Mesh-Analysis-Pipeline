#include "visionmesh/mesh.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include <stdexcept>

namespace py = pybind11;
template<class T> using Array = py::array_t<T, py::array::c_style>;
template<class T> void CheckArray(const Array<T>& array, int dimensions, py::ssize_t columns = 0) {
    if(array.ndim() != dimensions || (dimensions == 2 && array.shape(1) != columns)){
        throw std::invalid_argument("Incorrect array shape.");
    }
    if(reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T)){
        throw std::invalid_argument("Array storage must be naturally aligned.");
    }
}

vm::MeshView View(const Array<float>& vertices, const Array<vm::Index>& faces){
    CheckArray(vertices, 2, 3); CheckArray(faces, 2, 3);
    return {{vertices.data(), static_cast<std::size_t>(vertices.size())},
        {faces.data(), static_cast<std::size_t>(faces.size())}};
}

py::array_t<vm::Index> EdgeArray(const std::vector<vm::Edge>& edges) {
    py::array_t<vm::Index> result({static_cast<py::ssize_t>(edges.size()), py::ssize_t{2}});
    auto output{result.mutable_unchecked<2>()};
    for(std::size_t i{}; i < edges.size(); ++i){
        for(std::size_t j{}; j < 2; ++j) output(i, j) = edges[i][j];
    }
    return result;
}

PYBIND11_MODULE(_native, module){
    module.doc() = "Strict, synchronous, zero-copy CPU input views; outputs own their memory.";
    module.def("BufferAddress", [](const Array<float>& values){
        return reinterpret_cast<std::uintptr_t>(values.data());
    }, py::arg("values").noconvert());
    module.def("Analyze", [](const Array<float>& vertices, const Array<vm::Index>& faces, double epsilon){
        const auto mesh{View(vertices, faces)};
        vm::Analysis analysis{};
        { 
            py::gil_scoped_release release; analysis = vm::Analyze(mesh, epsilon); 
        }
        py::dict stats;
        stats["vertices"] = analysis.vertex_count; stats["faces"] = analysis.face_count;
        stats["degenerate_faces"] = analysis.degenerate_faces;
        stats["duplicate_faces"] = analysis.duplicate_faces;
        stats["unique_edges"] = analysis.unique_edges;
        stats["boundary_edges"] = analysis.boundary_edges.size();
        stats["nonmanifold_edges"] = analysis.nonmanifold_edges;
        stats["winding_conflicts"] = analysis.winding_conflicts;
        stats["connected_components"] = analysis.connected_components;
        stats["isolated_vertices"] = analysis.isolated_vertices;
        stats["surface_area"] = analysis.surface_area;
        stats["signed_volume"] = analysis.signed_volume;
        stats["closed_edge_manifold"] = analysis.closed_edge_manifold;
        stats["bounds_min"] = analysis.bounds_min; stats["bounds_max"] = analysis.bounds_max;
        py::array_t<float> normals({static_cast<py::ssize_t>(analysis.vertex_count), py::ssize_t{3}});
        if (!analysis.normals.empty()) std::memcpy(normals.mutable_data(), analysis.normals.data(), analysis.normals.size()*sizeof(float));
        py::dict result; result["stats"] = stats; result["normals"] = normals;
        result["boundary_edges"] = EdgeArray(analysis.boundary_edges);
        return result;
    }, py::arg("vertices").noconvert(), py::arg("faces").noconvert(), py::arg("area_epsilon") = 1e-12);

    module.def("SegmentationEdges", [](const Array<float>& vertices, const Array<vm::Index>& faces, const Array<vm::Index>& labels) {
        const auto mesh{View(vertices, faces)}; CheckArray(labels, 1);
        std::vector<vm::Edge> edges;
        { 
            py::gil_scoped_release release; edges = vm::SegmentationEdges(mesh, {labels.data(), static_cast<std::size_t>(labels.size())}); 
        }
        return EdgeArray(edges);
    }, py::arg("vertices").noconvert(), py::arg("faces").noconvert(), py::arg("labels").noconvert());
}

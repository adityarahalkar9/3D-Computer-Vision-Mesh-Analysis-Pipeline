#include "visionmesh/mesh.hpp"
#include "visionmesh/refine.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {
    template <class T>
    using Array = py::array_t<T, py::array::c_style>;

    template <class T>
    void checkArray(const Array<T>& array, int dimensions, py::ssize_t columns = 0) {
        if (array.ndim() != dimensions || (dimensions == 2 && array.shape(1) != columns)) {
            throw std::invalid_argument("Incorrect array shape.");
        }
        if (reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T) != 0) {
            throw std::invalid_argument("Array storage must be naturally aligned.");
        }
    }

    vm::MeshView toView(const Array<float>& vertices, const Array<vm::Index>& faces) {
        checkArray(vertices, 2, 3);
        checkArray(faces, 2, 3);
        return vm::MeshView{
            {vertices.data(), static_cast<std::size_t>(vertices.size())},
            {faces.data(), static_cast<std::size_t>(faces.size())}
        };
    }

    py::array_t<vm::Index> toEdgeArray(const std::vector<vm::Edge>& edges) {
        py::array_t<vm::Index> result({static_cast<py::ssize_t>(edges.size()), py::ssize_t{2}});
        auto output{result.mutable_unchecked<2>()};
        for (std::size_t i{0}; i < edges.size(); ++i) {
            output(i, 0) = edges[i][0];
            output(i, 1) = edges[i][1];
        }
        return result;
    }

    py::array_t<vm::Index> toIndex1d(const std::vector<vm::Index>& values) {
        py::array_t<vm::Index> out({static_cast<py::ssize_t>(values.size())});
        if (!values.empty()) {
            std::memcpy(out.mutable_data(), values.data(), values.size() * sizeof(vm::Index));
        }
        return out;
    }

    py::dict meshToDict(const vm::Mesh& mesh) {
        const auto vcount{static_cast<py::ssize_t>(mesh.vertices.size() / 3)};
        const auto fcount{static_cast<py::ssize_t>(mesh.faces.size() / 3)};
        py::array_t<float> vertices({vcount, py::ssize_t{3}});
        py::array_t<float> colors({vcount, py::ssize_t{3}});
        py::array_t<vm::Index> faces({fcount, py::ssize_t{3}});
        py::array_t<vm::Index> labels({vcount});
        if (!mesh.vertices.empty()) {
            std::memcpy(vertices.mutable_data(), mesh.vertices.data(), mesh.vertices.size() * sizeof(float));
        }
        if (!mesh.colors.empty()) {
            std::memcpy(colors.mutable_data(), mesh.colors.data(), mesh.colors.size() * sizeof(float));
        }
        if (!mesh.faces.empty()) {
            std::memcpy(faces.mutable_data(), mesh.faces.data(), mesh.faces.size() * sizeof(vm::Index));
        }
        if (!mesh.labels.empty()) {
            std::memcpy(labels.mutable_data(), mesh.labels.data(), mesh.labels.size() * sizeof(vm::Index));
        }
        py::dict out;
        out["vertices"] = vertices;
        out["colors"] = colors;
        out["faces"] = faces;
        out["labels"] = labels;
        return out;
    }
} // namespace

PYBIND11_MODULE(_native, module) {
    module.doc() = "Strict, synchronous, zero-copy CPU input views; outputs own their memory.";

    module.def("bufferAddress", [](const Array<float>& values) {
        return reinterpret_cast<std::uintptr_t>(values.data());
    }, py::arg("values").noconvert());

    module.def("analyze", [](const Array<float>& vertices, const Array<vm::Index>& faces, double epsilon) {
        const auto mesh{toView(vertices, faces)};
        vm::Analysis analysis{};
        {
            py::gil_scoped_release release;
            analysis = vm::analyze(mesh, epsilon);
        }
        py::dict stats;
        stats["vertices"] = analysis.vertex_count;
        stats["faces"] = analysis.face_count;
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
        stats["bounds_min"] = analysis.bounds_min;
        stats["bounds_max"] = analysis.bounds_max;

        py::array_t<float> normals({static_cast<py::ssize_t>(analysis.vertex_count), py::ssize_t{3}});
        if (!analysis.normals.empty()) {
            std::memcpy(normals.mutable_data(), analysis.normals.data(), analysis.normals.size() * sizeof(float));
        }

        py::dict result;
        result["stats"] = stats;
        result["normals"] = normals;
        result["boundary_edges"] = toEdgeArray(analysis.boundary_edges);
        return result;
    }, py::arg("vertices").noconvert(), py::arg("faces").noconvert(), py::arg("area_epsilon") = 1e-12);

    module.def("segmentationEdges", [](const Array<float>& vertices, const Array<vm::Index>& faces, const Array<vm::Index>& labels) {
        const auto mesh{toView(vertices, faces)};
        checkArray(labels, 1);
        std::vector<vm::Edge> edges;
        {
            py::gil_scoped_release release;
            edges = vm::segmentationEdges(mesh, {labels.data(), static_cast<std::size_t>(labels.size())});
        }
        return toEdgeArray(edges);
    }, py::arg("vertices").noconvert(), py::arg("faces").noconvert(), py::arg("labels").noconvert());

    module.def("refineLabels3d", [](
        const Array<float>& vertices,
        const Array<vm::Index>& faces,
        const Array<vm::Index>& labels,
        std::size_t iterations,
        std::size_t min_component_vertices,
        float max_relative_depth_jump,
        float max_edge_length_m
    ) {
        const auto mesh{toView(vertices, faces)};
        checkArray(labels, 1);
        const vm::RefineConfig config{
            iterations,
            min_component_vertices,
            max_relative_depth_jump,
            max_edge_length_m
        };
        vm::RefineResult res{};
        {
            py::gil_scoped_release release;
            res = vm::refineLabels3d(mesh, {labels.data(), static_cast<std::size_t>(labels.size())}, config);
        }
        py::dict out;
        out["refined_labels"] = toIndex1d(res.refined_labels);
        out["reassigned_vertices"] = res.reassigned_vertices;
        out["absorbed_islands"] = res.absorbed_islands;
        return out;
    },
    py::arg("vertices").noconvert(),
    py::arg("faces").noconvert(),
    py::arg("labels").noconvert(),
    py::arg("iterations") = 2,
    py::arg("min_component_vertices") = 12,
    py::arg("max_relative_depth_jump") = 0.08f,
    py::arg("max_edge_length_m") = 0.0f);

    module.def("splitInstances3d", [](
        const Array<float>& vertices,
        const Array<vm::Index>& faces,
        const Array<vm::Index>& class_labels,
        std::size_t min_instance_vertices,
        vm::Index background_label
    ) {
        const auto mesh{toView(vertices, faces)};
        checkArray(class_labels, 1);
        vm::InstanceSplitResult res{};
        {
            py::gil_scoped_release release;
            res = vm::splitInstances3d(
                mesh,
                {class_labels.data(), static_cast<std::size_t>(class_labels.size())},
                min_instance_vertices,
                background_label
            );
        }
        py::dict out;
        out["instance_ids"] = toIndex1d(res.instance_ids);
        out["instance_classes"] = res.instance_classes;
        out["instance_counts"] = res.instance_counts;
        out["instance_count"] = res.instance_count;
        return out;
    },
    py::arg("vertices").noconvert(),
    py::arg("faces").noconvert(),
    py::arg("class_labels").noconvert(),
    py::arg("min_instance_vertices") = 16,
    py::arg("background_label") = 0);

    module.def("readMesh", [](const std::string& filename) {
        vm::Mesh mesh{};
        {
            py::gil_scoped_release release;
            mesh = vm::readMesh(filename.c_str());
        }
        return meshToDict(mesh);
    }, py::arg("filename"));
}

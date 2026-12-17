#include "visionmesh/mesh.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vm {
    namespace {
        enum class PlyType {
            Int8,
            Uint8,
            Int16,
            Uint16,
            Int32,
            Uint32,
            Float32,
            Float64
        };

        struct VertexProperty {
            std::string name;
            PlyType type{PlyType::Float32};
        };

        PlyType parsePlyType(const std::string& token) {
            if (token == "char" || token == "int8") {
                return PlyType::Int8;
            }
            if (token == "uchar" || token == "uint8") {
                return PlyType::Uint8;
            }
            if (token == "short" || token == "int16") {
                return PlyType::Int16;
            }
            if (token == "ushort" || token == "uint16") {
                return PlyType::Uint16;
            }
            if (token == "int" || token == "int32") {
                return PlyType::Int32;
            }
            if (token == "uint" || token == "uint32") {
                return PlyType::Uint32;
            }
            if (token == "float" || token == "float32") {
                return PlyType::Float32;
            }
            if (token == "double" || token == "float64") {
                return PlyType::Float64;
            }
            throw std::runtime_error("Unsupported PLY scalar type: " + token);
        }

        std::size_t plyTypeSize(PlyType type) noexcept {
            switch (type) {
                case PlyType::Int8:
                case PlyType::Uint8:
                    return 1;
                case PlyType::Int16:
                case PlyType::Uint16:
                    return 2;
                case PlyType::Int32:
                case PlyType::Uint32:
                case PlyType::Float32:
                    return 4;
                case PlyType::Float64:
                    return 8;
            }
            return 0;
        }

        double readBinaryScalar(const char* ptr, PlyType type) {
            switch (type) {
                case PlyType::Int8: {
                    std::int8_t v{};
                    std::memcpy(&v, ptr, sizeof(v));
                    return static_cast<double>(v);
                }
                case PlyType::Uint8: {
                    std::uint8_t v{};
                    std::memcpy(&v, ptr, sizeof(v));
                    return static_cast<double>(v);
                }
                case PlyType::Int16: {
                    std::int16_t v{};
                    std::memcpy(&v, ptr, sizeof(v));
                    return static_cast<double>(v);
                }
                case PlyType::Uint16: {
                    std::uint16_t v{};
                    std::memcpy(&v, ptr, sizeof(v));
                    return static_cast<double>(v);
                }
                case PlyType::Int32: {
                    std::int32_t v{};
                    std::memcpy(&v, ptr, sizeof(v));
                    return static_cast<double>(v);
                }
                case PlyType::Uint32: {
                    std::uint32_t v{};
                    std::memcpy(&v, ptr, sizeof(v));
                    return static_cast<double>(v);
                }
                case PlyType::Float32: {
                    float v{};
                    std::memcpy(&v, ptr, sizeof(v));
                    return static_cast<double>(v);
                }
                case PlyType::Float64: {
                    double v{};
                    std::memcpy(&v, ptr, sizeof(v));
                    return v;
                }
            }
            throw std::runtime_error("Invalid PLY scalar type.");
        }

        Index readBinaryInt(std::ifstream& input, PlyType type) {
            std::array<char, 8> raw{};
            const std::size_t bytes{plyTypeSize(type)};
            if (!input.read(raw.data(), static_cast<std::streamsize>(bytes))) {
                throw std::runtime_error("Truncated binary PLY face data.");
            }
            const double val{readBinaryScalar(raw.data(), type)};
            if (!std::isfinite(val) || std::floor(val) != val) {
                throw std::runtime_error("Non-integer face index in binary PLY.");
            }
            return static_cast<Index>(val);
        }
    } // namespace

    Mesh readPly(const char* filename) {
        std::ifstream input{filename, std::ios::binary};
        if (!input) {
            throw std::runtime_error(std::string{"Cannot open PLY: "} + filename);
        }

        std::string line;
        if (!std::getline(input, line)) {
            throw std::runtime_error("Empty PLY file.");
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line != "ply") {
            throw std::runtime_error("Missing PLY magic.");
        }

        std::size_t vertex_count{};
        std::size_t face_count{};
        std::string element;
        std::vector<VertexProperty> properties;
        bool is_ascii{false};
        bool is_binary_le{false};
        bool ended{false};
        bool face_property{false};
        PlyType face_count_type{PlyType::Uint8};
        PlyType face_index_type{PlyType::Int32};

        while (std::getline(input, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            std::istringstream row{line};
            std::string token;
            row >> token;
            if (token == "format") {
                std::string format;
                std::string version;
                row >> format >> version;
                is_ascii = (format == "ascii" && version == "1.0");
                is_binary_le = (format == "binary_little_endian" && version == "1.0");
            } else if (token == "element") {
                std::uint64_t count{};
                row >> element >> count;
                if (!row || count > 20000000) {
                    throw std::runtime_error("PLY element count is invalid or exceeds 20 million.");
                }
                if (element == "vertex") {
                    vertex_count = static_cast<std::size_t>(count);
                } else if (element == "face") {
                    face_count = static_cast<std::size_t>(count);
                } else if (count != 0) {
                    throw std::runtime_error("Only vertex and face PLY elements are supported.");
                }
            } else if (token == "property") {
                std::string type_str;
                row >> type_str;
                if (element == "vertex") {
                    if (type_str == "list") {
                        throw std::runtime_error("Vertex list properties are unsupported.");
                    }
                    std::string name;
                    row >> name;
                    properties.push_back(VertexProperty{name, parsePlyType(type_str)});
                } else if (element == "face") {
                    std::string count_type_str;
                    std::string value_type_str;
                    std::string list_name;
                    row >> count_type_str >> value_type_str >> list_name;
                    if (type_str != "list"
                        || (list_name != "vertex_indices" && list_name != "vertex_index")
                        || face_property) {
                        throw std::runtime_error("Faces must contain one vertex_indices list and no other properties.");
                    }
                    face_count_type = parsePlyType(count_type_str);
                    face_index_type = parsePlyType(value_type_str);
                    face_property = true;
                }
            } else if (token == "end_header") {
                ended = true;
                break;
            }
        }

        if ((!is_ascii && !is_binary_le) || !ended || (face_count != 0 && !face_property)) {
            throw std::runtime_error("Expected ASCII 1.0 or binary_little_endian 1.0 PLY with triangle faces.");
        }

        const auto propertyIndex = [&](const std::string& name) -> int {
            for (std::size_t i{0}; i < properties.size(); ++i) {
                if (properties[i].name == name) {
                    return static_cast<int>(i);
                }
            }
            return -1;
        };

        const std::array<int, 3> positions{propertyIndex("x"), propertyIndex("y"), propertyIndex("z")};
        const std::array<int, 3> colors{propertyIndex("red"), propertyIndex("green"), propertyIndex("blue")};
        const int label_index{propertyIndex("label")};
        if (*std::min_element(positions.begin(), positions.end()) < 0) {
            throw std::runtime_error("PLY needs x, y, z properties.");
        }

        Mesh mesh{};
        mesh.vertices.reserve(3 * vertex_count);
        mesh.colors.reserve(3 * vertex_count);
        mesh.labels.reserve(vertex_count);
        mesh.faces.reserve(3 * face_count);

        if (is_ascii) {
            std::vector<double> values(properties.size());
            for (std::size_t i{0}; i < vertex_count; ++i) {
                if (!std::getline(input, line)) {
                    throw std::runtime_error("Truncated PLY vertices.");
                }
                std::istringstream row{line};
                for (double& value : values) {
                    if (!(row >> value) || !std::isfinite(value)) {
                        throw std::runtime_error("Invalid PLY scalar.");
                    }
                }
                for (std::size_t axis{0}; axis < 3; ++axis) {
                    const double position{values[static_cast<std::size_t>(positions[axis])]};
                    if (std::abs(position) > std::numeric_limits<float>::max()) {
                        throw std::runtime_error("Vertex exceeds float range.");
                    }
                    mesh.vertices.push_back(static_cast<float>(position));
                    mesh.colors.push_back(colors[axis] < 0
                                              ? 0.7f
                                              : static_cast<float>(
                                                    std::clamp(values[static_cast<std::size_t>(colors[axis])], 0.0, 255.0) / 255.0));
                }
                const double label{label_index < 0 ? 0.0 : values[static_cast<std::size_t>(label_index)]};
                if (label < 0.0 || label > 2147483647.0 || std::floor(label) != label) {
                    throw std::runtime_error("Invalid PLY label.");
                }
                mesh.labels.push_back(static_cast<Index>(label));
            }
            for (std::size_t i{0}; i < face_count; ++i) {
                if (!std::getline(input, line)) {
                    throw std::runtime_error("Truncated PLY faces.");
                }
                std::istringstream row{line};
                int count{};
                Index a{};
                Index b{};
                Index c{};
                if (!(row >> count) || count != 3 || !(row >> a >> b >> c)) {
                    throw std::runtime_error("PLY faces must be triangles.");
                }
                mesh.faces.insert(mesh.faces.end(), {a, b, c});
            }
        } else {
            // Binary little-endian fast path.
            std::vector<std::size_t> offsets(properties.size(), 0);
            std::size_t stride{0};
            for (std::size_t i{0}; i < properties.size(); ++i) {
                offsets[i] = stride;
                stride += plyTypeSize(properties[i].type);
            }

            std::vector<char> vertex_buffer(vertex_count * stride);
            if (vertex_count > 0 && !input.read(vertex_buffer.data(), static_cast<std::streamsize>(vertex_buffer.size()))) {
                throw std::runtime_error("Truncated binary PLY vertices.");
            }

            for (std::size_t i{0}; i < vertex_count; ++i) {
                const char* base{vertex_buffer.data() + i * stride};
                for (std::size_t axis{0}; axis < 3; ++axis) {
                    const std::size_t p_idx{static_cast<std::size_t>(positions[axis])};
                    const double position{readBinaryScalar(base + offsets[p_idx], properties[p_idx].type)};
                    if (!std::isfinite(position) || std::abs(position) > std::numeric_limits<float>::max()) {
                        throw std::runtime_error("Invalid binary PLY vertex coordinate.");
                    }
                    mesh.vertices.push_back(static_cast<float>(position));
                    if (colors[axis] < 0) {
                        mesh.colors.push_back(0.7f);
                    } else {
                        const std::size_t c_idx{static_cast<std::size_t>(colors[axis])};
                        const double c_val{readBinaryScalar(base + offsets[c_idx], properties[c_idx].type)};
                        mesh.colors.push_back(static_cast<float>(std::clamp(c_val, 0.0, 255.0) / 255.0));
                    }
                }
                if (label_index < 0) {
                    mesh.labels.push_back(0);
                } else {
                    const std::size_t l_idx{static_cast<std::size_t>(label_index)};
                    const double label{readBinaryScalar(base + offsets[l_idx], properties[l_idx].type)};
                    if (!std::isfinite(label) || label < 0.0 || label > 2147483647.0 || std::floor(label) != label) {
                        throw std::runtime_error("Invalid binary PLY label.");
                    }
                    mesh.labels.push_back(static_cast<Index>(label));
                }
            }

            // Fast block read when face records are standard (uchar count + 3 x int32).
            if (face_count > 0 && face_count_type == PlyType::Uint8 && face_index_type == PlyType::Int32) {
                constexpr std::size_t record_bytes{1 + 3 * sizeof(std::int32_t)};
                std::vector<char> face_buffer(face_count * record_bytes);
                if (!input.read(face_buffer.data(), static_cast<std::streamsize>(face_buffer.size()))) {
                    throw std::runtime_error("Truncated binary PLY faces.");
                }
                for (std::size_t i{0}; i < face_count; ++i) {
                    const char* ptr{face_buffer.data() + i * record_bytes};
                    const auto count{static_cast<std::uint8_t>(ptr[0])};
                    if (count != 3) {
                        throw std::runtime_error("PLY faces must be triangles.");
                    }
                    std::int32_t tri[3]{};
                    std::memcpy(tri, ptr + 1, sizeof(tri));
                    mesh.faces.insert(mesh.faces.end(), {static_cast<Index>(tri[0]), static_cast<Index>(tri[1]), static_cast<Index>(tri[2])});
                }
            } else {
                for (std::size_t i{0}; i < face_count; ++i) {
                    const Index count{readBinaryInt(input, face_count_type)};
                    if (count != 3) {
                        throw std::runtime_error("PLY faces must be triangles.");
                    }
                    const Index a{readBinaryInt(input, face_index_type)};
                    const Index b{readBinaryInt(input, face_index_type)};
                    const Index c{readBinaryInt(input, face_index_type)};
                    mesh.faces.insert(mesh.faces.end(), {a, b, c});
                }
            }
        }

        validate({mesh.vertices, mesh.faces});
        return mesh;
    }

    void writePly(const char* filename, const Mesh& mesh, bool binary) {
        validate({mesh.vertices, mesh.faces});
        const std::size_t vertex_count{mesh.vertices.size() / 3};
        const std::size_t face_count{mesh.faces.size() / 3};
        const bool has_colors{mesh.colors.size() == mesh.vertices.size()};
        const bool has_labels{mesh.labels.size() == vertex_count};

        std::ofstream output{filename, std::ios::binary};
        if (!output) {
            throw std::runtime_error(std::string{"Cannot open PLY for writing: "} + filename);
        }

        output << "ply\n"
               << (binary ? "format binary_little_endian 1.0\n" : "format ascii 1.0\n")
               << "comment VisionMesh camera coordinates: x right y down z forward; metres\n"
               << "element vertex " << vertex_count << "\n"
               << "property float x\nproperty float y\nproperty float z\n"
               << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
               << "property int label\n"
               << "element face " << face_count << "\n"
               << "property list uchar int vertex_indices\n"
               << "end_header\n";

        if (binary) {
            constexpr std::size_t vertex_stride{3 * sizeof(float) + 3 * sizeof(std::uint8_t) + sizeof(std::int32_t)};
            std::vector<char> vbuf(vertex_count * vertex_stride);
            for (std::size_t i{0}; i < vertex_count; ++i) {
                char* dst{vbuf.data() + i * vertex_stride};
                std::memcpy(dst, &mesh.vertices[3 * i], 3 * sizeof(float));
                dst += 3 * sizeof(float);
                for (std::size_t c{0}; c < 3; ++c) {
                    const float cf{has_colors ? std::clamp(mesh.colors[3 * i + c], 0.0f, 1.0f) : 0.7f};
                    const auto u8{static_cast<std::uint8_t>(std::lround(cf * 255.0f))};
                    std::memcpy(dst + c, &u8, 1);
                }
                dst += 3;
                const auto lbl{static_cast<std::int32_t>(has_labels ? mesh.labels[i] : 0)};
                std::memcpy(dst, &lbl, sizeof(lbl));
            }
            if (!vbuf.empty()) {
                output.write(vbuf.data(), static_cast<std::streamsize>(vbuf.size()));
            }

            constexpr std::size_t face_stride{1 + 3 * sizeof(std::int32_t)};
            std::vector<char> fbuf(face_count * face_stride);
            for (std::size_t i{0}; i < face_count; ++i) {
                char* dst{fbuf.data() + i * face_stride};
                const std::uint8_t three{3};
                std::memcpy(dst, &three, 1);
                const std::int32_t tri[3]{
                    static_cast<std::int32_t>(mesh.faces[3 * i]),
                    static_cast<std::int32_t>(mesh.faces[3 * i + 1]),
                    static_cast<std::int32_t>(mesh.faces[3 * i + 2])
                };
                std::memcpy(dst + 1, tri, sizeof(tri));
            }
            if (!fbuf.empty()) {
                output.write(fbuf.data(), static_cast<std::streamsize>(fbuf.size()));
            }
        } else {
            for (std::size_t i{0}; i < vertex_count; ++i) {
                const int r{has_colors ? static_cast<int>(std::lround(std::clamp(mesh.colors[3 * i], 0.0f, 1.0f) * 255.0f)) : 179};
                const int g{has_colors ? static_cast<int>(std::lround(std::clamp(mesh.colors[3 * i + 1], 0.0f, 1.0f) * 255.0f)) : 179};
                const int b{has_colors ? static_cast<int>(std::lround(std::clamp(mesh.colors[3 * i + 2], 0.0f, 1.0f) * 255.0f)) : 179};
                const Index lbl{has_labels ? mesh.labels[i] : 0};
                output << mesh.vertices[3 * i] << ' ' << mesh.vertices[3 * i + 1] << ' ' << mesh.vertices[3 * i + 2]
                       << ' ' << r << ' ' << g << ' ' << b << ' ' << lbl << '\n';
            }
            for (std::size_t i{0}; i < face_count; ++i) {
                output << "3 " << mesh.faces[3 * i] << ' ' << mesh.faces[3 * i + 1] << ' ' << mesh.faces[3 * i + 2] << '\n';
            }
        }

        if (!output) {
            throw std::runtime_error(std::string{"Failed writing PLY: "} + filename);
        }
    }
} // namespace vm

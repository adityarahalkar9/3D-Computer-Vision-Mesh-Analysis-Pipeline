#include "visionmesh/mesh.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vm {
    namespace {
        struct RawVertex {
            std::uint32_t bx{};
            std::uint32_t by{};
            std::uint32_t bz{};
            float x{};
            float y{};
            float z{};
            std::size_t corner_index{};

            bool samePos(const RawVertex& other) const noexcept {
                return bx == other.bx && by == other.by && bz == other.bz;
            }

            bool operator<(const RawVertex& other) const noexcept {
                if (bx != other.bx) {
                    return bx < other.bx;
                }
                if (by != other.by) {
                    return by < other.by;
                }
                return bz < other.bz;
            }
        };

        std::uint32_t canonicalFloatBits(float value) noexcept {
            // Canonicalize -0.0f to +0.0f so identical vertices weld cleanly.
            if (value == 0.0f) {
                value = 0.0f;
            }
            std::uint32_t bits{};
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }

        Mesh weldTriangleSoup(std::vector<RawVertex>& raw_corners) {
            Mesh mesh{};
            if (raw_corners.empty()) {
                return mesh;
            }
            if (raw_corners.size() % 3 != 0) {
                throw std::runtime_error("STL triangle soup has incomplete triangle.");
            }

            const std::size_t total_corners{raw_corners.size()};
            std::sort(raw_corners.begin(), raw_corners.end());

            mesh.faces.resize(total_corners, 0);
            mesh.vertices.reserve(total_corners);
            mesh.colors.reserve(total_corners);
            mesh.labels.reserve(total_corners / 3);

            Index next_id{0};
            for (std::size_t i{0}; i < total_corners; ++i) {
                if (i == 0 || !raw_corners[i].samePos(raw_corners[i - 1])) {
                    mesh.vertices.push_back(raw_corners[i].x);
                    mesh.vertices.push_back(raw_corners[i].y);
                    mesh.vertices.push_back(raw_corners[i].z);
                    mesh.colors.push_back(0.72f);
                    mesh.colors.push_back(0.75f);
                    mesh.colors.push_back(0.80f);
                    mesh.labels.push_back(0);
                    ++next_id;
                }
                mesh.faces[raw_corners[i].corner_index] = next_id - 1;
            }

            validate({mesh.vertices, mesh.faces});
            return mesh;
        }
    } // namespace

    Mesh readStl(const char* filename) {
        std::ifstream input{filename, std::ios::binary | std::ios::ate};
        if (!input) {
            throw std::runtime_error(std::string{"Cannot open STL: "} + filename);
        }

        const std::streamoff file_size{input.tellg()};
        if (file_size < 0) {
            throw std::runtime_error("Cannot determine STL file size.");
        }
        input.seekg(0, std::ios::beg);

        bool is_binary{false};
        std::uint32_t binary_tri_count{0};
        if (file_size >= 84) {
            std::array<char, 84> header{};
            if (input.read(header.data(), 84)) {
                std::memcpy(&binary_tri_count, header.data() + 80, sizeof(binary_tri_count));
                const std::uint64_t expected_size{84ULL + 50ULL * static_cast<std::uint64_t>(binary_tri_count)};
                if (expected_size == static_cast<std::uint64_t>(file_size)) {
                    is_binary = true;
                }
            }
        }

        std::vector<RawVertex> raw_corners;
        if (is_binary) {
            if (binary_tri_count > 20000000U) {
                throw std::runtime_error("STL triangle count exceeds 20 million.");
            }
            raw_corners.reserve(static_cast<std::size_t>(binary_tri_count) * 3);
            std::vector<char> body(static_cast<std::size_t>(binary_tri_count) * 50);
            if (!body.empty() && !input.read(body.data(), static_cast<std::streamsize>(body.size()))) {
                throw std::runtime_error("Truncated binary STL body.");
            }
            for (std::size_t t{0}; t < binary_tri_count; ++t) {
                const char* rec{body.data() + t * 50};
                // Skip 12-byte facet normal; read 3 vertices (36 bytes).
                for (std::size_t v{0}; v < 3; ++v) {
                    float pos[3]{};
                    std::memcpy(pos, rec + 12 + v * 12, sizeof(pos));
                    if (!std::isfinite(pos[0]) || !std::isfinite(pos[1]) || !std::isfinite(pos[2])) {
                        throw std::runtime_error("Non-finite vertex in binary STL.");
                    }
                    raw_corners.push_back(RawVertex{
                        canonicalFloatBits(pos[0]),
                        canonicalFloatBits(pos[1]),
                        canonicalFloatBits(pos[2]),
                        pos[0],
                        pos[1],
                        pos[2],
                        t * 3 + v
                    });
                }
            }
        } else {
            // ASCII STL parser.
            input.clear();
            input.seekg(0, std::ios::beg);
            std::string line;
            std::size_t corner_idx{0};
            while (std::getline(input, line)) {
                std::istringstream row{line};
                std::string token;
                if (!(row >> token)) {
                    continue;
                }
                if (token == "vertex") {
                    float x{};
                    float y{};
                    float z{};
                    if (!(row >> x >> y >> z) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                        throw std::runtime_error("Invalid vertex in ASCII STL.");
                    }
                    raw_corners.push_back(RawVertex{
                        canonicalFloatBits(x),
                        canonicalFloatBits(y),
                        canonicalFloatBits(z),
                        x,
                        y,
                        z,
                        corner_idx++
                    });
                }
            }
        }

        return weldTriangleSoup(raw_corners);
    }
} // namespace vm

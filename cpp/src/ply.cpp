#include "visionmesh/mesh.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vm{
    Mesh ReadPly(const char* filename){
        std::ifstream input{filename};
        if(!input) {
            throw std::runtime_error(std::string{"Cannot open PLY: "} + filename);
        }
        std::string line;
        std::getline(input, line);

        if (!line.empty() && line.back() == '\r') line.pop_back();
        if(line != "ply"){
            throw std::runtime_error("Missing PLY magic.");
        }

        std::size_t vertex_count{}, face_count{};
        std::string element;
        std::vector<std::string> properties;
        bool ascii{}, ended{}, face_property{};

        while (std::getline(input, line)){
            std::istringstream row{line}; std::string token; row >> token;
            if (token == "format"){ 
                std::string format, version; row >> format >> version; ascii = format == "ascii" && version == "1.0"; 
            }
            else if (token == "element"){
                std::uint64_t count{}; row >> element >> count;
                if(!row || count > 20000000){
                    throw std::runtime_error("PLY element count is invalid or exceeds 20 million.");
                }
                if(element == "vertex"){
                    vertex_count = static_cast<std::size_t>(count);
                }
                else if(element == "face"){ 
                    face_count = static_cast<std::size_t>(count); 
                }
                else if(count){
                    throw std::runtime_error("Only vertex and face PLY elements are supported.");
                }
            } 
            else if (token == "property"){
                std::string type, name; row >> type >> name;
                if (element == "vertex"){
                    if(type == "list"){
                        throw std::runtime_error("Vertex list properties are unsupported.");
                    }
                    properties.push_back(name);
                } 
                else if (element == "face"){
                    std::string value_type, list_name; row >> value_type >> list_name;
                    if(type != "list" || (list_name != "vertex_indices" && list_name != "vertex_index")
                       || face_property){
                        throw std::runtime_error("Faces must contain one vertex_indices list and no other properties.");
                    }
                    face_property = true;
                }
            } 
            else if (token == "end_header"){ 
                ended = true; 
                break; 
            }
        }
        if(!ascii || !ended || (face_count && !face_property)){
            throw std::runtime_error("Expected ASCII PLY 1.0 with triangle faces. Convert binary PLY first.");
        }
        const auto PropertyIndex = [&](const std::string& name) -> int{
            const auto found{std::find(properties.begin(), properties.end(), name)};
            return found == properties.end() ? -1 : static_cast<int>(found - properties.begin());
        };
        const std::array<int, 3> positions{PropertyIndex("x"), PropertyIndex("y"), PropertyIndex("z")};
        const std::array<int, 3> colors{PropertyIndex("red"), PropertyIndex("green"), PropertyIndex("blue")};
        const int label_index{PropertyIndex("label")};
        if(*std::min_element(positions.begin(), positions.end()) < 0){
            throw std::runtime_error("PLY needs x, y, z properties.");
        }
        Mesh mesh{};
        mesh.vertices.reserve(3*vertex_count); mesh.colors.reserve(3*vertex_count); mesh.labels.reserve(vertex_count);
        for (std::size_t i{}; i < vertex_count; ++i){
            if(!std::getline(input, line)){
                throw std::runtime_error("Truncated PLY vertices.");
            }
            std::istringstream row{line}; std::vector<double> values(properties.size());
            for(auto& value : values) if(!(row >> value) || !std::isfinite(value)){
                throw std::runtime_error("Invalid PLY scalar.");
            }
            for (std::size_t axis{}; axis < 3; ++axis){
                const double position{values[positions[axis]]};
                if(std::abs(position) > std::numeric_limits<float>::max()){
                    throw std::runtime_error("Vertex exceeds float range.");
                }
                mesh.vertices.push_back(static_cast<float>(position));
                mesh.colors.push_back(colors[axis] < 0 ? .7F : static_cast<float>(std::clamp(values[colors[axis]], 0., 255.) / 255.));
            }
            const double label{label_index < 0 ? 0. : values[label_index]};
            if(label < 0 || label > 2147483647. || std::floor(label) != label){
                throw std::runtime_error("Invalid PLY label.");
            }
            mesh.labels.push_back(static_cast<Index>(label));
        }
        mesh.faces.reserve(3*face_count);
        for (std::size_t i{}; i < face_count; ++i){
            if(!std::getline(input, line)){
                throw std::runtime_error("Truncated PLY faces.");
            }
            std::istringstream row{line}; int count{}; Index a{}, b{}, c{};
            if(!(row >> count) || count != 3 || !(row >> a >> b >> c)){
                throw std::runtime_error("PLY faces must be triangles.");
            }
            mesh.faces.insert(mesh.faces.end(), {a, b, c});
        }
        Validate({mesh.vertices, mesh.faces});
        return mesh;
    }
}

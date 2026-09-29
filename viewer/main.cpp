#include "renderer.hpp"
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cout << "Usage: visionmesh_viewer mesh.ply [--validation] [--frames N] [--shaders DIR]\n"
                      << "Left drag orbit | Right drag pan | Wheel zoom | 1 RGB | 2 labels | B boundary\n"
                      << "S label-crossing edges | W wireframe | P points | R Reload | Home reset | Esc exit\n";
            return 0;
        }
        std::filesystem::path mesh{std::filesystem::absolute(argv[1])};
        auto shaders{std::filesystem::absolute(argv[0]).parent_path()/"shaders"};
        bool validation{}; int frames{};
        for (int i{2}; i < argc; ++i) {
            const std::string argument{argv[i]};
            if (argument == "--validation") validation = true;
            else if (argument == "--frames" && i+1 < argc) frames = std::stoi(argv[++i]);
            else if (argument == "--shaders" && i+1 < argc) shaders = argv[++i];
            else throw std::runtime_error("Unknown or incomplete argument: " + argument);
        }
        vm::Renderer renderer;
        renderer.Run(mesh, shaders, validation, frames);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "VisionMesh: " << error.what() << '\n'; return 1;
    }
}

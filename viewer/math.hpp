#pragma once
#include <array>
#include <cmath>
#include <algorithm>

namespace vm {
struct Vec3 { float x{}, y{}, z{}; };
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
inline Vec3 operator*(Vec3 a, float b) { return {a.x*b, a.y*b, a.z*b}; }
inline float Dot(Vec3 a, Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline Vec3 Cross(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
inline Vec3 Normalized(Vec3 a) { return a*(1.F/std::max(std::sqrt(Dot(a, a)), 1e-12F)); }
struct Mat4 { std::array<float, 16> data{}; };
inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 c{};
    for (int column{}; column < 4; ++column)
        for (int row{}; row < 4; ++row)
            for (int k{}; k < 4; ++k) c.data[column*4+row] += a.data[k*4+row]*b.data[column*4+k];
    return c;
}
inline Mat4 LookAt(Vec3 eye, Vec3 center) {
    const Vec3 forward{Normalized(center-eye)}, right{Normalized(Cross(forward, {0.F, 1.F, 0.F}))}, up{Cross(right, forward)};
    return {{right.x, up.x, -forward.x, 0.F,
        right.y, up.y, -forward.y, 0.F,
        right.z, up.z, -forward.z, 0.F,
        -Dot(right, eye), -Dot(up, eye), Dot(forward, eye), 1.F}};
}
inline Mat4 Perspective(float aspect) {
    constexpr float near{.005F}, far{500.F};
    const float f{1.F/std::tan(.785398163F/2.F)};
    // Right-handed, depth 0..1, Vulkan viewport Y correction.
    return {{f/aspect, 0.F, 0.F, 0.F, 0.F, -f, 0.F, 0.F,
        0.F, 0.F, far/(near-far), -1.F, 0.F, 0.F, far*near/(near-far), 0.F}};
}
} // namespace vm

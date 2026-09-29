#version 450
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 rgb;
layout(location=3) in vec3 semantic;
layout(push_constant) uniform Push { mat4 mvp; vec4 settings; } pc;
layout(location=0) out vec3 color;
void main() {
    gl_Position = pc.mvp * vec4(position, 1.0);
    gl_PointSize = 1.0;
    vec3 chosen = pc.settings.x > 0.5 ? semantic : rgb;
    float lighting = length(normal) > 0.01 ? 0.35 + 0.65 * abs(dot(normalize(normal), normalize(vec3(0.4, 0.6, 1.0)))) : 1.0;
    color = pc.settings.y > 0.5 ? rgb : chosen * lighting;
}

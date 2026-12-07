// Eight pairs of checked 48-bit addresses fit the minimum Vulkan push
// constant limit. Each triple holds two low words and both high halves.
layout(push_constant) uniform route_parameters {
    uint ncols;
    uint stride_d;
    uint batch_stride_b;
    uint batch_stride_d;
    uint fusion_flags;
    uint pair;
    uint addresses[24];
} p;


uvec2 route_address() {
    uint route_pass = gl_LocalInvocationID.y;
    uint i = 3 * gl_WorkGroupID.y;
    return uvec2(p.addresses[i + route_pass], (p.addresses[i + 2] >> (16 * route_pass)) & 65535u);
}

void get_offsets(out uint a, out uint b, out uint d) {
    a = 0;
    b = gl_WorkGroupID.y * p.batch_stride_b;
    d = gl_WorkGroupID.y * p.batch_stride_d;
}

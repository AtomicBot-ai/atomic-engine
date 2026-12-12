// Metal CPU/GPU hand-off (#629). Two indirectly bound tables change between graph replays.
#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>

namespace m = strata::gpu::metal;

static void bind_table(Buffer& table, Buffer& row, int value) {
    row.put(&value, sizeof(value));
    const void* ptr = row.ptr;
    table.put(&ptr, sizeof(ptr));
    ck(m::register_indirect(table.ptr, &ptr, 1));
}

int main() {
    g::Stream stream;
    ck(g::stream_create(&stream));
    m::set_scoped_residency(true);
    m::set_optimize(true);
    Buffer left(sizeof(void*)), right(sizeof(void*)), a(128), b(128), replacement(128), result(128);
    bind_table(left, a, 17);
    bind_table(right, b, 25);
    std::string err;
    auto* pipeline = m::pipeline("bell_pair", R"(
        #include <metal_stdlib>
        using namespace metal;
        struct Args { device void* l; device void* r; device int* out; };
        kernel void read_pair(constant Args& a [[buffer(0)]]) {
            *a.out = static_cast<device int* device const*>(a.l)[0][0] +
                     static_cast<device int* device const*>(a.r)[0][0];
        }
    )", "read_pair", err);
    if (!pipeline) throw std::runtime_error(err);
    const void* args[] = {left.ptr, right.ptr, result.ptr};
    const m::Access modes[] = {m::Access::R, m::Access::R, m::Access::W};
    m::Resources deps{args, 3, true, left.ptr, modes, nullptr, true, right.ptr};
    auto read_pair = [&] {
        ck(m::dispatch(stream, pipeline, args, sizeof(args), {1,1,1}, {1,1,1}, 0, deps));
    };
    read_pair();
    ck(g::stream_synchronize(stream));
    if (result.read<int>(1)[0] != 42) return 1;

    g::Graph graph;
    g::GraphExec exec;
    ck(g::begin_capture(stream));
    ck(m::bell_record_signal(stream, 1));
    ck(m::bell_record_wait(stream, 2));
    for (int i = 0; i < 4; ++i) read_pair();
    ck(m::bell_record_signal(stream, 3));
    ck(m::bell_record_wait(stream, 4));
    ck(m::submit(stream));
    ck(g::end_capture(stream, &graph));
    ck(g::graph_instantiate(&exec, graph));
    ck(g::graph_destroy(graph));

    uint64_t last = 0;
    for (int pass = 0; pass < 3; ++pass) {
        if (pass == 1) bind_table(right, replacement, 83);
        if (pass == 2) bind_table(left, b, 19);
        const uint64_t base = m::bell_begin_pass(stream, 2);
        if (base < last || m::bell_wait_host(stream, base + 1, 1)) return 2;
        last = base + 4;
        // Never block the stream on a missing acknowledgement, even on a failed check.
        const auto launch = g::graph_launch(exec, stream);
        bool ok = launch == g::kSuccess && m::bell_wait_host(stream, base + 1, 2000);
        if (ok && pass != 1) {
            m::bell_signal_host(stream, base + 2);
            ok = m::bell_wait_host(stream, base + 3, 2000);
        }
        if (ok && pass != 1) m::bell_signal_host(stream, last);
        else m::bell_unwind_host(stream, last);
        ck(g::stream_synchronize(stream));
        const int expected[] = {42, 100, 102};
        const int value = result.read<int>(1)[0];
        std::printf("pass %d base %llu value %d unwind %d\n", pass, (unsigned long long)base, value, pass == 1);
        if (!ok || value != expected[pass]) return 3;
    }
    ck(g::graph_exec_destroy(exec));
    ck(g::stream_destroy(stream));
    return 0;
}

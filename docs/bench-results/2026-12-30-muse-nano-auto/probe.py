from pathlib import Path
p=Path("engine/src/poly/main.cpp")
s=p.read_text()
a="            if (flush) flush_tokens();\n            ++r.produced;"
assert s.count(a)==1
p.write_text(s.replace(a,"""            if (flush) flush_tokens();
            if (!r.produced) {
                FILE* f = std::fopen("first.f32", "ab");
                const size_t n = engine.n_vocab();
                if (!picked_from || !f || std::fwrite(picked_from, sizeof(float), n, f) != n || std::fclose(f))
                    throw std::runtime_error("first logits");
            }
            ++r.produced;"""))
p=Path("engine/src/poly/nemochonk.cu")
s=p.read_text()
s=s.replace("    bool stream_iq = false;", "    bool first_probe = false;\n    bool stream_iq = false;")
s=s.replace("        decoding = true;\n        return count;", "        first_probe = true;\n        decoding = true;\n        return count;")
a="        project(head, x, device_logits);"
assert s.count(a)==1
p.write_text(s.replace(a,a+"""
        if (first_probe) {
            first_probe = false;
            check(cudaMemcpyAsync(host_logits.data(), device_logits, Vocab*sizeof(float), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            FILE* f = std::fopen("first.f32","ab");
            if (!f || std::fwrite(host_logits.data(),sizeof(float),Vocab,f) != Vocab || std::fclose(f))
                throw std::runtime_error("first logits");
        }"""))

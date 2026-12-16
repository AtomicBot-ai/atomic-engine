"""Stage Atomic Engine notices before hashing and check them independently of the manifest."""

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NOTICES = HERE / "notices"
COMMON = {
    "LICENSE": REPO / "LICENSE",
    "licenses/THIRD_PARTY_NOTICES.txt": NOTICES / "THIRD_PARTY_NOTICES.txt",
    "licenses/ggml-LICENSE": REPO / "engine/third_party/ggml/LICENSE",
    # The unmodified Apache 2.0 text already checked into the repository.
    "licenses/Apache-2.0.txt": REPO / "terminal/data/dflash2-tuned/LICENSE",
}
CUDA = {
    "licenses/Basalt-LICENSE": NOTICES / "Basalt-LICENSE",
    "licenses/CUDA-13.0.2-LICENSE.txt": NOTICES / "CUDA-13.0.2-LICENSE.txt",
}
# tools/maya/build.py stages these from project-maya 58ad9406 and the vendored sources.
MAYA = {
    "licenses/maya-LICENSE": "574cffb7c57769a9271043ac0c2b07c5e7e7621cfb81081b901d8981e791d121",
    "licenses/maya-LICENSE.deepseek-v41": "6e4c38e1172f42fdbff13edf9a7a017679fb82b0fde415a3e8b3c31c6ed4a4e4",
    "licenses/maya-ggml-LICENSE": REPO / "engine/third_party/strata-ggml/LICENSE",
    "licenses/maya-stb-LICENSE": REPO / "engine/third_party/stb/LICENSE",
}


def stage(folder, backend):
    (folder / "licenses").mkdir(exist_ok=True)
    for name, source in (COMMON | CUDA if backend == "cuda" else COMMON).items():
        (folder / name).write_bytes(source.read_bytes())


def digest(path):
    # Git on Windows can check out the upstream notices with CRLF.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if not data.strip():
        raise ValueError(f"Empty license file: {path}")
    return hashlib.sha256(data).hexdigest()


def verify(folder, backend):
    required = COMMON | CUDA | MAYA if backend == "cuda" else COMMON
    for name, source in required.items():
        path = folder / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing license file: {name}")
        expected = digest(source) if isinstance(source, Path) else source
        if digest(path) != expected:
            raise ValueError(f"Incorrect license file: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("backend", choices=("metal", "cuda"))
    args = parser.parse_args()
    stage(args.folder, args.backend)

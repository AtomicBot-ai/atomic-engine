"""Package a local Muse RC. No GGUFs, CUDA redistributables or publication."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
ASSETS = {
    "selector.bin": "5c2ed6ace943e37b8d10f9283cc309a750961dddf0fe604dbb551bcb28535f62",
    "vocab.bin": "bc3028e36dee650f7a4a46186f19748c51d7afe2751792cdc510e52e1591f400",
    "muse-rep.bin": "3402d8c060eff697dbdfa1c5d4180cfd7245f287ba57107ae863466087bf910c",
}
BACKENDS = {"macos-arm64": "metal", "linux-x86_64": "cuda12-sm86", "windows-x64": "cuda13-sm89"}
PLATFORM_ASSETS = {
    "macos-arm64": ("selector.bin", "vocab.bin"),
    "linux-x86_64": ("muse-rep.bin", "selector.bin"),
    "windows-x64": ("muse-rep.bin",),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--platform", choices=BACKENDS, required=True)
    ap.add_argument("--worker", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    apple = a.platform == "macos-arm64"
    exe = "strata-poly.exe" if a.platform == "windows-x64" else "strata-poly"
    files = {exe: a.worker, "README.md": ROOT / "docs/MUSE_GLIMMER.md"}
    if not a.worker.is_file() or not a.worker.stat().st_size:
        ap.error("Missing worker")
    if apple and b"@executable_path/metal/muse.metal" not in a.worker.read_bytes():
        ap.error("Build the Metal worker with STRATA_POLY_BUNDLED_SHADERS=ON")
    for name in PLATFORM_ASSETS[a.platform]:
        path = a.assets / name
        if not path.is_file() or digest(path) != ASSETS[name]:
            ap.error(f"Missing or incompatible asset {name}")
        files["muse-assets/" + name] = path
    if apple:
        for src, dst in [("src/poly", ""), ("kernels", "kernels/"), ("src/engine/msl", "engine-msl/")]:
            for path in (ROOT / "engine/metal" / src).glob("*.metal"):
                files["metal/" + dst + path.name] = path
        for name in ["ggml-common.h", "strata-quant-common.h"]:
            files["metal/" + name] = ROOT / "engine/include/strata/quant/strata-quant-common.h"
        for name in ["expert-profile.bin", "draft_vocab.bin"]:
            files["metal/data/" + name] = ROOT / "terminal/data" / name
    include = ["LICENSE", "terminal/requirements.txt", "terminal/serve", "terminal/strata_control",
               "terminal/strata_cli", "terminal/tools/strata_tokenizer.py", "terminal/tools/gguf_reader.py",
               "tools/muse_auto.py", "tools/muse_prompt.py", "engine/third_party/*/LICENSE*",
               "engine/third_party/*/NOTICE*"]
    paths = subprocess.check_output(["git", "ls-files", "--", *include], cwd=ROOT, text=True)
    for name in paths.splitlines():
        path = ROOT / name
        if path.name.startswith("test_") or path.name.endswith("_test.py"):
            continue
        if path.is_symlink() or path.suffix in (".gguf", ".pem", ".key", ".log", ".pyc"):
            ap.error(f"Unwanted runtime file {name}")
        files[name] = path
    for name in ("tools/muse_auto.py", "terminal/serve/server.py", "terminal/tools/strata_tokenizer.py"):
        if name not in files:
            ap.error(f"Missing tracked file {name}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "engine", "terminal", "tools", "docs/MUSE_GLIMMER.md"],
                      cwd=ROOT).returncode:
        ap.error("Use a clean candidate commit for the manifest")
    manifest = {"candidate": "muse-auto-rc1", "source": revision, "platform": a.platform,
                "backend": BACKENDS[a.platform], "sha256": {k: digest(v) for k, v in sorted(files.items())}}
    root = "muse-auto-rc1-" + a.platform
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / (root + ".zip")
    if dest.exists():
        ap.error(f"Output exists: {dest}")
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        archive = Path(tmp) / dest.name
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
            z.writestr(root + "/BUILD.json", json.dumps(manifest, indent=2))
            for name, path in sorted(files.items()):
                z.write(path, root + "/" + name)
        with zipfile.ZipFile(archive) as z:
            for name, expected in manifest["sha256"].items():
                if hashlib.sha256(z.read(root + "/" + name)).hexdigest() != expected:
                    raise RuntimeError(f"Corrupted entry {name}")
        archive.rename(dest)
    print(digest(dest), dest.name)


if __name__ == "__main__":
    main()

"""Build the pinned Project Maya worker in a dedicated tree and stage its runtime files."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

REVISION = "58ad9406b09306780e809c23f8ec70463f398b73"
HERE = Path(__file__).resolve().parent


GGML_REVISION = "3cf03257f219afbe7334045ff7c6a06ac68c627d"


def checkout(src, url, revision):
    if not (src / ".git").exists():
        subprocess.run(["git", "init", src], check=True)

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "core.autocrlf=false", "-C", src, *args], text=True, encoding="utf-8"
        ).strip()

    if subprocess.run(["git", "-C", src, "cat-file", "-e", revision], stderr=subprocess.DEVNULL).returncode:
        git("fetch", "--depth=1", url, revision)
    git("checkout", "--detach", revision)
    if git("rev-parse", "HEAD") != revision:
        raise RuntimeError(f"Unexpected revision in {src}")
    return git


def build(root, stage, archs, jobs):
    src = root / "source"
    out = root / "build"
    git = checkout(src, "https://github.com/mw00/project-maya.git", REVISION)
    # The in-tree ggml subset lacks Maya's MMQ sources. Use the same commit as Maya's CMake.
    if os.environ.get("ATOMIC_MAYA_GGML"):
        ggml = Path(os.environ["ATOMIC_MAYA_GGML"]).resolve()
        revision = subprocess.check_output(["git", "-C", ggml, "rev-parse", "HEAD"], text=True).strip()
        if revision != GGML_REVISION:
            raise RuntimeError("Unexpected ggml revision")
    else:
        ggml = root / "llama.cpp"
        checkout(ggml, "https://github.com/ggml-org/llama.cpp.git", GGML_REVISION)
    patch = HERE / "atomic.patch"
    if not git("status", "--porcelain", "--untracked-files=no"):
        git("apply", patch)
    else:
        git("apply", "--reverse", "--check", patch)
    subprocess.run(["cmake", "-S", src, "-B", out, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                    # Debug CUDA probes use a shared MSVC PDB that sccache rejects.
                    "-DCMAKE_TRY_COMPILE_CONFIGURATION=Release",
                    "-DMAYA_ENABLE_CUDA=ON", "-DMAYA_PORTABLE=ON", "-DMAYA_BUILD_TESTS=OFF",
                    "-DMAYA_GGML_DIR=" + ggml.as_posix(),
                    "-DCMAKE_CUDA_ARCHITECTURES=" + archs, "-DATOMIC_MAYA_DIR=" + HERE.as_posix()], check=True)
    subprocess.run(["cmake", "--build", out, "--target", "maya-ds4", "-j", jobs], check=True)
    program = "maya-ds4.exe" if os.name == "nt" else "maya-ds4"
    binary = out / program
    subprocess.run([binary, "--version"], check=True)
    help_text = subprocess.check_output([binary, "--help"], stderr=subprocess.STDOUT)
    if not all(flag in help_text for flag in (b"--serve", b"--vision", b"--pack-info")):
        raise RuntimeError("Incompatible Maya CLI")
    stage.mkdir(exist_ok=True, parents=True)
    shutil.copy2(binary, stage)
    # The worker looks for this fallback beside its executable on the first load.
    (stage / "data").mkdir(exist_ok=True)
    shutil.copy2(src / "data" / "expert-profile-ds4.bin", stage / "data")
    licenses = stage / "licenses"
    licenses.mkdir(exist_ok=True)
    for name in ("LICENSE", "LICENSE.deepseek-v41"):
        shutil.copy2(src / name, licenses / ("maya-" + name))
    shutil.copy2(HERE.parents[1] / "engine/third_party/strata-ggml/LICENSE", licenses / "maya-ggml-LICENSE")
    shutil.copy2(HERE.parents[1] / "engine/third_party/stb/LICENSE", licenses / "maya-stb-LICENSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("archs")
    parser.add_argument("jobs")
    args = parser.parse_args()
    build(args.root.resolve(), args.stage, args.archs.replace(",", ";"), args.jobs)

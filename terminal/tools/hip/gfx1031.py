"""Build Atomic Engine for one Windows RX 6700 XT and test HIP without a model.

Use an x64 Developer PowerShell with CMake, Ninja and ROCM_PATH, or pass
--tools for a local MSVC/Windows SDK/ROCm toolchain. No setup or downloads.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

from dll_closure import dll_closure, pe_imports

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build" / "hip-gfx1031"
BIN = BUILD / "bin"
TESTS = ("hip_intrinsics", "hip_gemm_f16_io_parity", "iq_avx2_parity", "poly_hip_iq4_nl_kv_test")


def local_toolchain(tools: Path) -> Path:
    vc, = (tools / "msvc/Contents/VC/Tools/MSVC").iterdir()
    sdk = tools / "sdk/c"
    headers, = (sdk / "Include").iterdir()
    scripts = tools / "hip/Scripts"
    os.environ["INCLUDE"] = os.pathsep.join(map(str, (
        vc / "include", headers / "ucrt", headers / "shared", headers / "um", headers / "winrt")))
    os.environ["LIB"] = os.pathsep.join(map(str, (
        vc / "lib/x64", sdk / "um/x64", sdk / "ucrt/x64")))
    os.environ["PATH"] = os.pathsep.join(map(str, (
        scripts, vc / "bin/Hostx64/x64", sdk / "bin" / headers.name / "x64", os.environ["PATH"])))
    return Path(subprocess.check_output(
        [scripts / "python.exe", "-m", "rocm_sdk", "path", "--root"], text=True).strip())


def build(rocm: Path, jobs: int) -> None:
    root = rocm.as_posix()
    llvm = f"{root}/lib/llvm"
    subprocess.run([
        "cmake", "-S", ROOT / "engine", "-B", BUILD, "-G", "Ninja",
        f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={BIN.as_posix()}",
        "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_PORTABLE=ON",
        "-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_ENABLE_CUDA=OFF", "-DCMAKE_HIP_ARCHITECTURES=gfx1031",
        "-DSTRATA_BUILD_POLY=ON", "-DSTRATA_BUILD_TESTS=ON", "-DSTRATA_BUILD_SPLIT=OFF",
        f"-DCMAKE_C_COMPILER={llvm}/bin/clang.exe", f"-DCMAKE_CXX_COMPILER={llvm}/bin/clang++.exe",
        f"-DCMAKE_HIP_COMPILER={llvm}/bin/clang++.exe", f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root}",
        f"-DCMAKE_PREFIX_PATH={root}",
        f'-DCMAKE_HIP_FLAGS=--rocm-path="{root}" --rocm-device-lib-path="{llvm}/amdgcn/bitcode"',
    ], check=True)
    subprocess.run(["cmake", "--build", BUILD, "-j", str(jobs), "--target",
                    "strata-device", *TESTS, "strata-poly"], check=True)
    # Windows searches System32 before PATH. Stage the matching runtime
    # beside the worker. rocBLAS looks for device code in ../.kpack.
    imports = ["amd_comgr.dll"]
    for target in ("strata-device", *TESTS, "strata-poly"):
        imports.extend(pe_imports(BIN / f"{target}.exe"))
    for name in dll_closure(rocm / "bin", imports):
        shutil.copy2(rocm / "bin" / name, BIN / name)
    library = rocm / "bin/rocblas/library"
    for file in library.glob("*gfx1031*"):
        dest = BIN / "rocblas/library" / file.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if file.is_dir():
            shutil.copytree(file, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(file, dest)
    (BUILD / ".kpack").mkdir(exist_ok=True)
    shutil.copy2(rocm / ".kpack/blas_lib_gfx1031.kpack", BUILD / ".kpack")


def check() -> None:
    device = BIN / "strata-device.exe"
    subprocess.run([device, "--list-devices"], check=True, timeout=60)
    result = subprocess.run([device, "--selftest"], stdout=subprocess.PIPE, timeout=60)
    print(result.stdout.decode(errors="replace"), flush=True)
    result.check_returncode()
    if not re.search(rb"HIP arch\s+gfx1031\b", result.stdout) or b"selftest OK" not in result.stdout:
        raise SystemExit("Expected the HIP device self-test to pass on gfx1031.")
    for test in TESTS:
        subprocess.run([BIN / f"{test}.exe"], check=True, timeout=120)
    # The worker returns usage status 2 for --help.
    help_text = subprocess.run([BIN / "strata-poly.exe", "--help"], capture_output=True, timeout=60)
    usage = help_text.stderr + help_text.stdout
    if help_text.returncode not in (0, 2) or b"usage: strata-poly" not in usage or b"--kv iq4_nl" not in usage:
        raise SystemExit(f"strata-poly --help failed ({help_text.returncode}): {help_text.stderr[:500]!r}")
    print("strata-poly, gfx1031 HIP and AVX2 checks passed without a model.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, help="local tools directory with msvc, sdk and hip")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="test the existing build only")
    args = parser.parse_args()
    if args.check:
        check()
        return
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not args.tools and not os.environ.get("ROCM_PATH"):
        parser.error("set ROCM_PATH or supply --tools")
    rocm = local_toolchain(args.tools.resolve()) if args.tools else Path(os.environ["ROCM_PATH"])
    if not (rocm / ".kpack/blas_lib_gfx1031.kpack").is_file():
        parser.error(f"ROCm gfx1031 kernel pack missing in {rocm}")
    os.environ.update(HIP_PLATFORM="amd", HIP_PATH=str(rocm), ROCM_PATH=str(rocm))
    os.environ["PATH"] = os.pathsep.join(map(str, (rocm / "bin", rocm / "lib/llvm/bin", os.environ["PATH"])))
    build(rocm, args.jobs)
    check()


if __name__ == "__main__":
    main()

"""Local inputs and runtime checks specific to the CUDA DS41 R2 profile."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

from . import retired


# tools/research/ds41-r2/fresh/model.json, AtomicChat b2a70d8f (draft 9186e7a5).
# Check the small first shard in full and the sizes and headers of the large files.
SHARD = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-{:05d}-of-00007.gguf"
SIZES = (5779232, 455086304, 110595290592, 37857465952, 37282531776, 36755743168, 26039645760)
FIRST_SHA = "6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff"
DRAFT_SIZE = 8506279680
MICRO_SIZE = 583356
MICRO_SHA = "59d18299467d1a79f02b4c857a66101bbc2be816a7cee8ab4191d318d0196934"


def check_model(model: Path) -> None:
    from tools.gguf_reader import GGUFFile

    if model.name != SHARD.format(1):
        raise ValueError(f"--ds41-model must point to {SHARD.format(1)}")
    tensors = {}
    for i, size in enumerate(SIZES, 1):
        path = model.with_name(SHARD.format(i))
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incorrect shard {i}/7 (expected {size} bytes): {path}")
        if i == 1 and hashlib.sha256(path.read_bytes()).hexdigest() != FIRST_SHA:
            raise ValueError(f"Wrong SHA-256 for the first 1214 shard: {path}")
        gguf = GGUFFile(path)
        if gguf.metadata.get("split.no", i - 1) != i - 1 or gguf.metadata.get("split.count", 7) != 7:
            raise ValueError(f"Wrong GGUF shard number or count: {path}")
        for t in gguf.tensors:
            if t.name in tensors or gguf.data_start + t.offset + (t.expected_bytes() or 1) > size:
                raise ValueError(f"Duplicate or truncated tensor {t.name} in {path}")
            tensors[t.name] = t.type_name
    if (tensors.get("per_layer_token_embd.weight") != "IQ4_NL"
            or not any(k.endswith("_exps.weight") and v == "IQ2_XXS" for k, v in tensors.items())):
        raise ValueError("Expected 1214 IQ2_XXS experts and embedded IQ4_NL Engram")


def check_draft(draft: Path) -> None:
    from tools.gguf_reader import GGUFFile

    if not draft.is_file() or draft.stat().st_size != DRAFT_SIZE:
        raise ValueError(f"Expected the 1214 DSpark GGUF ({DRAFT_SIZE} bytes): {draft}")
    spark = GGUFFile(draft)
    if (spark.metadata.get("general.architecture") != "dflash"
            or spark.metadata.get("dflash.block_size") != 5
            or spark.metadata.get("dflash.target_layers") != [37, 38, 39]
            or any(spark.data_start + t.offset + (t.expected_bytes() or 1) > DRAFT_SIZE for t in spark.tensors)
            or not any(t.name.endswith("_exps.weight") and t.type_name == "MXFP4" for t in spark.tensors)):
        raise ValueError(f"Expected 1214 DSpark-3 MXFP4: {draft}")


def check_micro(micro: Path | None) -> None:
    if micro is not None and (not micro.is_file() or micro.stat().st_size != MICRO_SIZE
                              or hashlib.sha256(micro.read_bytes()).hexdigest() != MICRO_SHA):
        raise ValueError(f"Expected the original Predictor1214 MICRO calibrated for B40 ({MICRO_SHA[:12]}): {micro}")


def check_weights(model: Path, draft: Path, micro: Path | None) -> None:
    check_model(model)
    check_draft(draft)
    check_micro(micro)


def check_platform(*, shared=False) -> None:
    if sys.platform == "win32":
        if platform.machine().lower() not in ("amd64", "x86_64") or sys.maxsize <= 2**32:
            raise ValueError("The local ds41-r2 Windows build requires Windows x64 and 64-bit Python")
    elif sys.platform == "linux" and platform.machine() == "x86_64" and hasattr(os, "sched_getaffinity"):
        libc, version = platform.libc_ver()
        if not shared and (libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 38)):
            raise ValueError("This ds41-r2 package requires glibc 2.38 or newer")
    else:
        raise ValueError("ds41-r2 requires Linux x86-64 or a local Windows x64 build with CUDA 13")
    if any(k.startswith("STRATA_POLY_DS41") or k == "MICRO_V2_CUTOFF" for k in os.environ):
        raise ValueError("Clear STRATA_POLY_DS41* and MICRO_V2_CUTOFF overrides before using ds41-r2")


def choose_gpu(cards: list, index: int | None, min_driver: int, *, shared=False) -> int:
    if index is not None and type(index) is not int:
        raise ValueError("ds41-r2 uses one GPU. Choose it with --gpu N")
    # Windows includes compute_75 PTX for JIT. The pinned Linux archive targets sm_120 only.
    portable = shared or sys.platform == "win32"
    eligible = [g for g in cards if (index is None or g["index"] == index)
                and (int(g["arch"]) >= 75 if portable else g["arch"] == "120")
                and int(g["driver"].split(".")[0]) >= min_driver]
    if not eligible:
        capability = "7.5+" if portable else "12.0"
        raise ValueError(f"ds41-r2 requires NVIDIA compute capability {capability} and driver {min_driver}+ (check nvidia-smi)")
    return max(eligible, key=lambda g: g["vram_gb"])["index"]


def check_libraries(exe: Path, lib_dirs: list[str]) -> None:
    """Inspect only the verified binary, with the same library search path the server uses."""
    env = dict(os.environ, LC_ALL="C")
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    check = subprocess.run(["ldd", str(exe.parent / "libexec" / "strata-poly")],
                           capture_output=True, text=True, env=env)
    missing = [line.strip() for line in check.stdout.splitlines() if "not found" in line]
    if check.returncode or missing:
        raise ValueError("Check CUDA 13, cuBLAS and the system libraries: " +
                         (", ".join(missing) or check.stderr.strip() or check.stdout.strip()))


def check_endpoint(cfg: dict) -> None:
    key = cfg.get("api_key")
    if (cfg.get("host", "127.0.0.1") not in ("127.0.0.1", "localhost", "::1")
            and not (isinstance(key, str) and any(k.strip() for k in key.split(",")))):
        raise ValueError("Supply --api-key when serving ds41-r2 outside localhost")


def launcher_args(a, *, shared: bool = False) -> list[str]:
    """Format the paths already checked or fetched by setup."""
    if a.ds41_mode in ("b35", "b40") and not a.ds41_micro:
        raise ValueError(f"--ds41-mode {a.ds41_mode} requires --ds41-micro")
    model = a.ds41_model.expanduser().resolve()
    draft = a.ds41_draft.expanduser().resolve()
    micro = a.ds41_micro.expanduser().resolve() if a.ds41_micro else None
    args = ["--model", str(model), "--draft", str(draft)]
    if micro:
        args += ["--micro", str(micro)]
    if a.ds41_mode:
        args += ["--mode", a.ds41_mode]
    if a.ds41_no_dynamic_cache:
        args.append("--no-dynamic-cache")
    if shared and a.context is not None:
        args += ["--max-context", str(a.context)]
    return args


def check_saved(cfg: dict) -> None:
    from serve.ds41_tokenizer import validate_assets
    from . import ds41_package

    if not retired.is_ds41_r2(cfg):
        raise ValueError("Invalid ds41-r2 launch configuration")
    exe = Path(cfg["exe"])
    if cfg.get("engine_platform") == retired.DS41_POLY:
        ds41_package.validate_poly(exe, ds41_package.poly_binding(cfg))
    elif sys.platform == "win32":
        ds41_package.validate_windows(exe, ds41_package.windows_binding(cfg))
    else:
        ds41_package.validate(exe)
        check_libraries(exe, cfg.get("lib_dirs", []))
    validate_assets(Path(cfg["tokenizer"]))
    args = cfg["args"]
    micro = Path(args[args.index("--micro") + 1]) if "--micro" in args else None
    check_weights(Path(args[1]), Path(args[3]), micro)


def poly_args(args: list[str], env: dict | None) -> list[str]:
    opts = retired.ds41_options(args, shared=True)
    if opts is None:
        raise ValueError("Invalid DeepSeek 1214 arguments")
    if any(k.upper().startswith("STRATA_POLY_DS41") or k.upper() == "MICRO_V2_CUTOFF"
           for k in (env if env is not None else os.environ)):
        raise ValueError("Clear inherited DS41 overrides before starting the shared worker")
    if "--micro" in opts:
        check_micro(Path(opts["--micro"]))
    if "--expert-threads" in opts:
        return list(args)
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (
        getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    return [*args, "--expert-threads", str(min(16, max(1, available)))]

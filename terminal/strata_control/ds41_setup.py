"""Local inputs and runtime checks specific to the CUDA DS41 R2 profile."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import retired, sysinfo


# Shipped inside terminal as the standalone kits need not contain docs/.
# The setup test checks these pins against docs/ds41-r2-weights.json.
@dataclass(frozen=True)
class ModelPack:
    revision: str
    types_sha256: str
    shards: tuple[tuple[int, str], ...]


_VARIANT_REVISION = "105c215a3fefb12563734760e2799ed9c1cc8430"
PACKS = {
    "IQ1_M": ModelPack(
        _VARIANT_REVISION,
        "226ad835d27daa8a0f4c12adfbb3c8e5cd0aa0b3e4634aa8dc625bcc003852d5",
        (
            (5779232, "30c77997638e5dcff515f7653ea112e469901ee284594a60ca10a05bc6335e5c"),
            (455086304, "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
            (110595290592, "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
            (32985007296, "f1f75f1902bc38b4b529a8bf5aa201cbfeff0b65f863252fdc9a69de7b6a25d8"),
            (32221841856, "c2c9d58b1f379e9d792c69a4e39e55b3c43341e6d6faf258f168e46f7a8a0cd8"),
            (32085238592, "6a424176f0221f9249a250d351b3fe886e5429bbfddcd35da64b883959ea3085"),
            (23125526112, "d2dd519f7adf69251ef02a8a5c789f2e71000a09fb4259940b6b075cb22a84d6"),
        ),
    ),
    "IQ2_XXS": ModelPack(
        "b2a70d8f89091a067b597504f0c937904c83813a",
        "e4bd85b121f94785fbd41925eb41c0c50eccc5cb5aea1213951c85194bdbde9d",
        (
            (5779232, "6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff"),
            (455086304, "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
            (110595290592, "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
            (37857465952, "fe767d9528510fe33c1b41b0580cfbb66cfdbb8c1cae5c203542ca7bcc02fc09"),
            (37282531776, "fedaafc99b59a9366ea97a25bc9bc00e5c8e117fa1f6ce939f4921e0781f9417"),
            (36755743168, "94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3"),
            (26039645760, "5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e"),
        ),
    ),
    "IQ2_XS": ModelPack(
        _VARIANT_REVISION,
        "536d14d2a7733a833fd0111fa9a0c72c5c4efeea95ea5d16415b8554b20424c6",
        (
            (5779232, "5ef51ba8a14107cb4d9f331f2cc2aa6135c35804747b59e8c71d39bf2e4182fa"),
            (455086304, "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
            (110595290592, "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
            (48206071360, "0748bdc91ad7b6f1682f310576c588240c64092481d30266bfb9477ae97bc336"),
            (48308041888, "adf70c61c3e41cbb74faab159f796ba5b3d4d86adca45f4c75db8427cd59b7a4"),
            (47699866560, "827e3f0aeb9d9bfeaad5920a711c233ca7e1cf5771900fc5bfd91b2df8277e9d"),
            (36896523616, "2e6b88991ec7d2a73e2b91520ecf08cc64d1d62ed2b3d599b43a80c132bb5b7d"),
        ),
    ),
    "Q2_K-Fast": ModelPack(
        _VARIANT_REVISION,
        "3cc60da8e96cd4516a40841be0c71ef3406c75f0a0f3c0f9e81aaad1e5250877",
        (
            (5779232, "ae90552d2c00f310c0488c5fb4dc6819c1773b27c51b0fe40c9bf9ccec58b41c"),
            (455086304, "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
            (110595290592, "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
            (48968643904, "6516c79565c8fe215890e872975281201458207124fb4ea69d700867d1e0ea53"),
            (48874817440, "5221c75c3660224dc50ed5f585fba58c7407b885c9ab4faa050b14b0ddc1adb2"),
            (48209663168, "6a6647d06d6c829b08c46d67513c93fa64372d4c729a2249dffd3508f19d990b"),
            (46594336416, "d7cfdb1dafd22b659466d27a4d3b67873d76bab1590d5dbb13fda52a254df845"),
        ),
    ),
}

DRAFT_SIZE = 8506279680
MICRO_SIZE = 583356
MICRO_SHA = "59d18299467d1a79f02b4c857a66101bbc2be816a7cee8ab4191d318d0196934"


def select_quant(quant: str | None, model: Path | None, *, shared: bool) -> str:
    if model is not None:
        actual = retired.ds41_model_quant(model)
        if actual is None:
            raise ValueError("--ds41-model must point to the first 1214 GSQ-RCO shard (-00001-of-00007.gguf)")
        if quant is not None and quant != actual:
            raise ValueError(f"--ds41-quant {quant} conflicts with --ds41-model {model.name} ({actual})")
        quant = actual
    if quant is None:
        quant = retired.DS41_DEFAULT_QUANT
    if quant not in PACKS:
        raise ValueError(f"Unknown --ds41-quant {quant}")
    if not shared and quant != retired.DS41_DEFAULT_QUANT:
        raise ValueError(f"{quant} requires the shared strata-poly CUDA worker. Standalone R2 supports IQ2_XXS only.")
    return quant


def types_sha256(tensors: dict[str, str]) -> str:
    # Canonical name -> type map across all shards, independent of header order.
    return hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_model(model: Path) -> None:
    from tools.gguf_reader import GGUFFile

    quant = select_quant(None, model, shared=True)
    pack = PACKS[quant]
    tensors = {}
    # Full SHA checks run on acquisition. On restart read only shard one and
    # the remaining headers, not the entire 231-304 GB model.
    for i, (size, sha) in enumerate(pack.shards, 1):
        path = model.with_name(retired.ds41_shard(quant, i))
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incorrect shard {i}/7 (expected {size} bytes): {path}")
        if i == 1 and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Wrong SHA-256 for the first 1214 shard: {path}")
        gguf = GGUFFile(path)
        if gguf.metadata.get("split.no", i - 1) != i - 1 or gguf.metadata.get("split.count", 7) != 7:
            raise ValueError(f"Wrong GGUF shard number or count: {path}")
        for t in gguf.tensors:
            if t.name in tensors or gguf.data_start + t.offset + (t.expected_bytes() or 1) > size:
                raise ValueError(f"Duplicate or truncated tensor {t.name} in {path}")
            tensors[t.name] = t.type_name
    if tensors.get("per_layer_token_embd.weight") != "IQ4_NL" or types_sha256(tensors) != pack.types_sha256:
        raise ValueError(f"Expected the 1214 {quant} tensor layout and embedded IQ4_NL Engram")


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
        if sysinfo.machine().lower() not in ("amd64", "x86_64") or sys.maxsize <= 2**32:
            raise ValueError("The local ds41-r2 Windows build requires Windows x64 and 64-bit Python")
    elif sys.platform == "linux" and sysinfo.machine() == "x86_64" and hasattr(os, "sched_getaffinity"):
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
    # The HTTP run scripts also start the worker directly without setup.
    check_weights(Path(args[1]), Path(args[3]), Path(opts["--micro"]) if "--micro" in opts else None)
    if "--expert-threads" in opts:
        return list(args)
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (
        getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    return [*args, "--expert-threads", str(min(16, max(1, available)))]

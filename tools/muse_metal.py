"""Run one Muse 1.5 IQ4_XS + DFlash2 Metal worker over stdin/stdout."""
import argparse
import hashlib
import json
import os
from pathlib import Path

TARGET = "Muse-Glimmer-1.5-30B-IQ4_XS.gguf"
DRAFT = "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
SELECTOR_SHA = "5c2ed6ace943e37b8d10f9283cc309a750961dddf0fe604dbb551bcb28535f62"
VOCAB_SHA = "bc3028e36dee650f7a4a46186f19748c51d7afe2751792cdc510e52e1591f400"


def checked(path, size, digest=None):
    path = path.resolve(strict=True)
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Unexpected size for {path.name}")
    if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return str(path)


def worker(worker_path, models, assets, full_vocab=False):
    target = checked(models / TARGET, 15218454048)
    draft = checked(models / DRAFT, 1573620736)
    selector = checked(assets / "selector.bin", 6544, SELECTOR_SHA)
    options = {
        "STRATA_SPEC_FIXED": "1",
        "STRATA_POLY_DCUT_FORCE_MAX": "1",
        "STRATA_AUTO_DF2_WINDOW": "0",
        "STRATA_POLY_OMNI_TREE": "0",
        "STRATA_DCUT": "1",
        "STRATA_MUSE_MMA": "0",
        "STRATA_MUSE_TREE_WEIGHTS": selector,
    }
    # Preserve the operator's memory policy when isolating the Metal preset.
    if "STRATA_POLY_MEMORY" in os.environ:
        options["STRATA_POLY_MEMORY"] = os.environ["STRATA_POLY_MEMORY"]
    for flag in ("FUSE_TREE", "PREFILL", "PACK8", "KV_SPLIT", "IQ4_FRAGMENTS",
                 "QKV8", "PAIR8", "POST8", "DIRECT_SLOTS", "DRAFT_SPLIT", "TREE_REPEAT",
                 "IQ4_SPLIT", "SHARED_INPUT", "ATTN_VEC4", "DRAFT_FRAGMENTS"):
        options["STRATA_MUSE_" + flag] = "1"
    if not full_vocab:
        options["STRATA_MUSE_DRAFT_IDS"] = checked(assets / "vocab.bin", 70659 * 4, VOCAB_SHA)
    cmd = [str(worker_path.resolve(strict=True)), "--model", target, "--serve",
           "--max-context", "4096", "--prompt-batch", "128", "--lookup", "0",
           "--eos-ids", "200008,200001", "--draft-model", draft, "--window", "8"]
    return cmd, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True, help="Path to the Metal strata-poly executable")
    parser.add_argument("--models", type=Path, required=True, help="Folder with the two AtomicChat GGUFs")
    parser.add_argument("--assets", type=Path, required=True, help="Folder with selector.bin and vocab.bin")
    parser.add_argument("--full-vocab", action="store_true", help="Disable draft vocabulary reduction")
    parser.add_argument("--show", action="store_true", help="Print the command and settings without loading Muse")
    args = parser.parse_args()
    try:
        cmd, options = worker(args.worker, args.models, args.assets, args.full_vocab)
        if args.show:
            print(json.dumps({"cmd": cmd, "env": options}, indent=2))
            return
        env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_", "LLAMA_ARG_"))}
        os.execve(cmd[0], cmd, {**env, **options})
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

"""Start the packaged Muse 1.5 text worker or a localhost-only API."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
METAL = "Muse-Glimmer-1.5-30B-IQ4_XS.gguf"
CUDA = "Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf"
DRAFT = "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
FILES = {
    METAL: (15218454048, "a9694bc8c0644247357c9c1cdb41e3b30828b8195f453dd87dd2140a618246f7"),
    CUDA: (7459970848, "73128cf07789c8706d76da7e21aed62902595e654564fb075b0b94702f28b50d"),
    DRAFT: (1573620736, "ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a"),
}


def model_file(path, check):
    size, digest = FILES[path.name]
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Expected AtomicChat Muse 1.5 file {path} ({size} bytes)")
    if check:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=ROOT / ("strata-poly.exe" if os.name == "nt" else "strata-poly"))
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--no-draft", action="store_true", help="Single-token decoding, including on CUDA")
    parser.add_argument("--check-models", action="store_true", help="Also hash the GGUFs before launch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt", help="Print one final answer")
    mode.add_argument("--api", type=int, metavar="PORT", help="Run the text API on 127.0.0.1")
    mode.add_argument("--show", action="store_true", help="Print the worker arguments without loading the model")
    parser.add_argument("--max-new", type=int, default=256, help="Output budget for --prompt")
    a = parser.parse_args()
    if a.context < 2 or (a.api is not None and not 1 <= a.api <= 65535):
        parser.error("Use a context of at least two tokens and a port in 1..65535")
    mac = sys.platform == "darwin"
    models = a.models.resolve()
    try:
        exe = a.worker.resolve(strict=True)
        target = model_file(models / (METAL if mac else CUDA), a.check_models)
        if mac and not a.no_draft and (models / DRAFT).exists():
            model_file(models / DRAFT, a.check_models)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    args = ["--model", str(target), "--auto", "--max-context", str(a.context),
            "--eos-ids", "200008,200001"]
    if a.no_draft:
        args.append("--no-draft")
    if a.show:
        print(json.dumps([str(exe), "--serve", *args], ensure_ascii=False))
        return 0
    if a.prompt is not None:
        from muse_prompt import prepare, answer
        tokenizer, ids, _ = prepare(target, a.prompt, "low")
        if a.max_new < 1 or len(ids) + a.max_new > a.context:
            parser.error("Reserve enough context for the formatted prompt and the requested output")
        # Exercise the same window policy and stop handling as the server.
        frame = "GEN %d temperature=0 %s\nQUIT\n" % (a.max_new, ",".join(map(str, ids)))
        run = subprocess.run([str(exe), "--serve", *args], input=frame.encode(), stdout=subprocess.PIPE)
        lines = run.stdout.decode("utf-8", errors="replace").splitlines()
        if run.returncode or not any(line.startswith("DONE ") for line in lines):
            print(next((line for line in lines if line.startswith("ERR")), "Muse worker failed"), file=sys.stderr)
            return run.returncode or 1
        reply = answer(tokenizer.decode([int(line.split()[1]) for line in lines if line.startswith("T ")]))
        if not reply:
            parser.error("No final message. Increase --max-new or inspect the worker log")
        print(reply)
        return 0
    if a.api is None:
        os.execv(str(exe), [str(exe), "--serve", *args])
    sys.path.insert(0, str(ROOT / "terminal" / "tools"))
    sys.path.insert(0, str(ROOT / "terminal"))
    from strata_tokenizer import extract
    from serve import server
    with tempfile.TemporaryDirectory(prefix="muse-auto-") as tmp:
        extract(target, tmp)
        config = {"exe": str(exe), "args": args, "cwd": str(exe.parent),
                  "tokenizer": str(Path(tmp) / "tokenizer"), "model_name": "muse-glimmer-1.5",
                  "backend": "metal" if mac else "cuda", "sampling": {"temperature": 0.0},
                  "parallel": 1, "layer_split": "off"}
        cfg = Path(tmp) / "muse.json"
        cfg.write_text(json.dumps(config), encoding="utf-8")
        return server.main(["--engine", "strata", "--config", str(cfg), "--host", "127.0.0.1",
                            "--port", str(a.api), "--tokenizer", config["tokenizer"]])


if __name__ == "__main__":
    sys.exit(main())

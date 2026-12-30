"""Run with the first-logit probe from the Qwen4 deterministic prefill study."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-30-prefill-vast"))
from bench import prompts, run


def cases(batch, trial):
    yield "warmup", batch[0][:256], 0
    yield "p1", batch[1], 0
    yield "p2", batch[2], 0
    yield "short", batch[3][:512], 0
    yield "p3", batch[4], 0
    yield "double", batch[5] + batch[2], 0


for family in sys.argv[1:]:
    model = Path({"lfm": "lfm.gguf", "q36": "q36.gguf",
                  "q4": "Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf"}[family])
    batch = prompts(model)
    for fixed in (False, True):
        trial = "fixed" if fixed else "normal"
        args = ["--prompt-batch", "2048"] if family == "lfm" and not fixed else []
        for mode in (("auto", "base") if fixed else ("base", "auto")):
            path = Path(f"{family}-{mode}-{trial}.json")
            if path.exists():
                continue
            extra = ["--auto"] if fixed and mode == "auto" else []
            result = run(family, model, batch, mode, trial, deterministic=fixed,
                         args=args + extra, requests=cases, length=16)
            result.update(args=args + extra, deterministic=fixed)
            path.write_text(json.dumps(result) + "\n")

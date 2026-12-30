"""Run on Metal in the same directory as the staging study, with two instrumented builds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-30-metal-prefill"))
from metal import cases, prompts, run


def measure(model, binary, mode, trial):
    batch = prompts(Path(model + ".gguf"))
    requests = [("warm", batch[0] + batch[3], 0), ("fresh", batch[1] + batch[4], 0)]
    requests.extend(c for c in cases(batch, trial) if c[0] in ("double", "left", "right"))
    run(model, {"q4": 768, "lfm": 512}[model], batch, mode, trial,
        binary="build/" + binary, inputs=requests)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    for model in sys.argv[1:]:
        for binary, mode, trial in [
            ("before", "auto", 1), ("before", "off", 1), ("after", "off", 1),
            ("after", "auto", 1), ("after", "auto", 2), ("before", "auto", 2),
        ]:
            measure(model, binary, mode, trial)

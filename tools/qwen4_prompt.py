"""Run one greedy Qwen4 text request through the native token-ID interface."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal" / "tools"))
from strata_tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", help="path to strata-poly")
    parser.add_argument("model", type=Path, help="target GGUF or its first shard")
    parser.add_argument("prompt")
    parser.add_argument("options", nargs=argparse.REMAINDER, help="native worker options")
    args = parser.parse_args()
    tok = Tokenizer.from_gguf(args.model)
    start = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
    end = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    ids = tok.encode(start, parse_special=True) + tok.encode(args.prompt) + tok.encode(end, parse_special=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt.ids"
        path.write_text(",".join(map(str, ids)), encoding="ascii")
        result = subprocess.run([args.worker, "--model", str(args.model), "--tokens", "@" + str(path),
                                 *args.options], stdout=subprocess.PIPE)
    if result.returncode:
        return result.returncode
    output = [int(x) for x in result.stdout.strip().split(b",") if x]
    print(tok.decode(output).removesuffix("<|im_end|>"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

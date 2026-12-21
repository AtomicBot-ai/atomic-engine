"""One text turn with AtomicChat NemoChonk Nano and the opt-in CUDA build of strata-poly."""
import argparse
import codecs
import subprocess
import sys
from pathlib import Path

# Windows embedded Python may already have another release's tools on its path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from strata_tokenizer import Tokenizer  # noqa: E402


def prompt_ids(tokenizer, prompt, effort="low"):
    if tokenizer.pre != "tekken-num3" or effort not in ("low", "high", "max"):
        raise ValueError("expected NemoChonk's tekken-num3 tokenizer and low, high or max effort")
    # Keep user text separate from the model's control tokens even if it contains [/INST].
    settings = '<s>[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS][INST]'
    return (tokenizer.encode(settings, parse_special=True) + tokenizer.encode(prompt)
            + [tokenizer.ids["[/INST]"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--effort", choices=["low", "high", "max"], default="low")
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--prefill-batch", type=int, default=1, help="tokens per prompt batch (1-256)")
    parser.add_argument("prompt")
    args = parser.parse_args()
    if not 1 <= args.prefill_batch <= 256:
        parser.error("--prefill-batch must be between 1 and 256")
    tokenizer = Tokenizer.from_gguf(args.model)
    ids = prompt_ids(tokenizer, args.prompt, args.effort)
    if args.max_new < 1 or len(ids) + args.max_new > 2048:
        parser.error("keep the prompt and requested output within 2048 tokens")
    cmd = [str(args.engine.resolve()), "--nemochonk", "--model", str(args.model),
           "--prefill-batch", str(args.prefill_batch), "--tokens", ",".join(map(str, ids)),
           "--max-new", str(args.max_new)]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    thinking = False
    answered = False
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="ascii") as proc:
        for line in proc.stdout:
            if line.startswith("T "):
                token = int(line[2:])
                if token == tokenizer.ids["[THINK]"]:
                    thinking = True
                elif token == tokenizer.ids["[/THINK]"]:
                    thinking = False
                elif token != tokenizer.ids["</s>"] and not thinking:
                    chunk = decoder.decode(tokenizer.token_bytes(token))
                    answered |= bool(chunk.strip())
                    print(chunk, end="", flush=True)
        print(decoder.decode(b"", final=True))
        status = proc.wait()
        if not status and not answered:
            print("No final answer. Check the generation budget.", file=sys.stderr)
            return 1
        return status


if __name__ == "__main__":
    sys.exit(main())

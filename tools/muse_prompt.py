"""One text turn with AtomicChat Muse Glimmer 1.5 and the native Metal worker."""
import argparse
from datetime import date
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
sys.path.insert(0, str(ROOT / "terminal"))
from gguf_reader import GGUFFile
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer


def prepare(model, prompt, effort):
    md = GGUFFile(model).metadata
    if md.get("general.architecture") != "muse-glimmer" or md.get("tokenizer.ggml.pre") != "llama4":
        raise ValueError("expected a Muse Glimmer text GGUF with the llama4 tokenizer")
    tokenizer = Tokenizer.from_gguf(model)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "chat.jinja"
        path.write_text(md["tokenizer.chat_template"], encoding="utf-8")
        template = ChatTemplate(path).template
    text = template.render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True,
                           bos_token=md["tokenizer.ggml.tokens"][md["tokenizer.ggml.bos_token_id"]],
                           current_date=date.today().isoformat(), reasoning_effort=effort)
    ids = tokenizer.encode(text, parse_special=True)
    stops = [md["tokenizer.ggml." + name + "_token_id"] for name in ("eot", "eos")]
    return tokenizer, ids, stops


def answer(text):
    # The prompt ends with the assistant role. Further messages repeat the role.
    for message in text.split("<|start|>assistant"):
        prefix = " to=user<|message|>"
        if message.startswith(prefix):
            return message[len(prefix):].split("<|eot|>")[0].split("<|end_of_text|>")[0]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker")
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="low")
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--window", type=int, choices=range(2, 9), default=8)
    args = parser.parse_args()
    tokenizer, ids, stops = prepare(args.model, args.prompt, args.effort)
    if args.max_new < 1 or len(ids) + args.max_new > args.max_context:
        parser.error("reserve enough context for the formatted prompt and a positive --max-new")
    options = ["--draft-model", str(args.draft_model), "--window", str(args.window)] if args.draft_model else [
        "--no-draft", "--window", "1"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt.ids"
        path.write_text(",".join(map(str, ids)), encoding="ascii")
        result = subprocess.run([args.worker, "--model", str(args.model), "--tokens", "@" + str(path),
                                 "--max-context", str(args.max_context), "--prompt-batch", "128",
                                 "--max-new", str(args.max_new), "--lookup", "0",
                                 "--eos-ids", ",".join(map(str, stops)), *options], stdout=subprocess.PIPE)
    if result.returncode:
        return result.returncode
    output = [int(x) for x in result.stdout.strip().split(b",") if x]
    reply = answer(tokenizer.decode(output))
    if reply is None:
        print("No final user message within the token budget.", file=sys.stderr)
        return 1
    print(reply)
    return 0


if __name__ == "__main__":
    sys.exit(main())

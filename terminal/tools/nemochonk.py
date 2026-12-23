"""One text turn with AtomicChat NemoChonk Nano and an opt-in CUDA or Metal build of strata-poly."""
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
    parser.add_argument("--auto", action="store_true", help="plan Nano settings from model and hardware")
    window = parser.add_mutually_exclusive_group()
    window.add_argument("--max-context", type=int, help="fixed combined prompt and output limit (minimum 2)")
    window.add_argument("--context-cap", type=int, help="upper bound for --auto (minimum 2)")
    parser.add_argument("--prefill-batch", type=int, help="tokens per prompt batch (1-256, up to 2048 with --mx-prefill)")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--dflash2", type=Path, help="TensorFold Nano model.safetensors, quantized to Q4 at load")
    method.add_argument("--no-draft", action="store_true", help="disable automatic proposals")
    method.add_argument("--lookup", type=int, choices=range(1, 17), help="minimum repeated suffix length")
    parser.add_argument("--gpu-pick", action="store_true", help="select greedy tokens and DFlash2 shortlists on CUDA")
    parser.add_argument("--draft-tree", action="store_true", help="allow DFlash2 alternative branches")
    parser.add_argument("--draft-adaptive", action="store_true", help="reduce DFlash2 work after rejections")
    parser.add_argument("--draft-tokens", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--cpu-experts", type=int, metavar="THREADS",
                        help="run cold IQ2_S, IQ3_S, MXFP4, Q4_K and Q6_K projections on AVX2 workers during decode")
    parser.add_argument("--cpu-fused", action="store_true",
                        help="keep the activation and intermediate Q8_1 on the CPU for cold experts")
    parser.add_argument("--cpu-vnni", action="store_true", help="use AVX-VNNI for cold IQ2_S dots")
    parser.add_argument("--cpu-skip-zero", action="store_true", help="skip zero IQ2_S groups in the down projection")
    parser.add_argument("--cpu-adaptive", action="store_true",
                        help="learn how many cold experts to upload per layer during single-token decode")
    parser.add_argument("--cpu-limit", type=int, choices=range(1, 11),
                        help="maximum CPU jobs per projection during single-token decode")
    parser.add_argument("--mx-prefill", action="store_true", help="MXFP4 prefill on SM80+, locks up to 24 GiB of additional host RAM")
    parser.add_argument("--iq2s-tc", action="store_true", help="group repeated prompt experts on CUDA SM80+")
    parser.add_argument("--async-load", action="store_true", help="overlap Windows expert reads and GPU work")
    parser.add_argument("--profile-nano", action="store_true", help="time fused CPU work and router waits")
    parser.add_argument("--expert-cache", action="store_true", help="cache frequently selected expert weights")
    parser.add_argument("--stage-decode", action="store_true", help="group expert uploads during single-token decode")
    parser.add_argument("prompt")
    args = parser.parse_args()
    if args.prefill_batch is not None and not 1 <= args.prefill_batch <= (2048 if args.auto or args.mx_prefill else 256):
        parser.error("--prefill-batch accepts 1 to 256, or up to 2048 with --mx-prefill")
    if args.context_cap is not None and not args.auto:
        parser.error("--context-cap requires --auto")
    if args.max_context is None and not args.auto:
        args.max_context = 2048
    limit = args.context_cap if args.context_cap is not None else args.max_context
    if limit is not None and limit < 2:
        parser.error("context must be at least 2 tokens")
    tokenizer = Tokenizer.from_gguf(args.model)
    ids = prompt_ids(tokenizer, args.prompt, args.effort)
    if args.max_new < 1 or (limit is not None and len(ids) + args.max_new > limit):
        parser.error("keep the prompt and requested output within the context limit")
    cmd = [str(args.engine.resolve()), "--nemochonk", "--model", str(args.model)]
    if args.auto:
        cmd.append("--auto")
        if args.context_cap is not None:
            cmd.extend(["--context-cap", str(args.context_cap)])
    if args.no_draft:
        cmd.append("--no-draft")
    if args.prefill_batch is not None:
        cmd.extend(["--prefill-batch", str(args.prefill_batch)])
    tokens = ",".join(map(str, ids))
    # Long ID lists can exceed the OS limit for a single argument.
    use_pipe = len(ids) > 2048
    if args.max_context is not None and (args.auto or args.max_context != 2048):
        cmd.extend(["--max-context", str(args.max_context)])
    if use_pipe:
        cmd.append("--serve")
    else:
        cmd.extend(["--tokens", tokens, "--max-new", str(args.max_new)])
    if (args.draft_tree or args.draft_adaptive) and not args.dflash2:
        parser.error("--draft-tree and --draft-adaptive require --dflash2")
    if args.gpu_pick:
        cmd.append("--gpu-pick")
    if args.draft_tree:
        cmd.append("--draft-tree")
    if args.draft_adaptive:
        cmd.append("--draft-adaptive")
    if args.dflash2:
        cmd.extend(["--dflash2", str(args.dflash2)])
    if args.lookup:
        cmd.extend(["--lookup", str(args.lookup)])
    if args.lookup or args.dflash2:
        cmd.extend(["--draft-tokens", str(args.draft_tokens)])
    if args.cpu_experts is not None:
        if not 1 <= args.cpu_experts <= 64:
            parser.error("--cpu-experts must be between 1 and 64")
        cmd.extend(["--cpu-experts", str(args.cpu_experts)])
    if (args.cpu_vnni or args.cpu_skip_zero) and not (args.auto or args.cpu_fused):
        parser.error("--cpu-vnni and --cpu-skip-zero require --cpu-fused")
    if args.cpu_vnni:
        cmd.append("--cpu-vnni")
    if args.cpu_skip_zero:
        cmd.append("--cpu-skip-zero")
    if args.cpu_fused:
        if args.cpu_experts is None and not args.auto:
            parser.error("--cpu-fused requires --cpu-experts")
        cmd.append("--cpu-fused")
    if args.cpu_adaptive:
        if not (args.auto or args.cpu_fused) or args.cpu_limit is not None:
            parser.error("--cpu-adaptive requires --cpu-fused and excludes --cpu-limit")
        cmd.append("--cpu-adaptive")
    if args.cpu_limit is not None:
        if args.cpu_experts is None and not args.auto:
            parser.error("--cpu-limit requires --cpu-experts")
        cmd.extend(["--cpu-limit", str(args.cpu_limit)])
    if args.mx_prefill:
        cmd.append("--mx-prefill")
    if args.iq2s_tc:
        cmd.append("--iq2s-tc")
    if args.async_load:
        cmd.append("--async-load")
    if args.profile_nano:
        cmd.append("--profile-nano")
    if args.expert_cache:
        cmd.append("--expert-cache")
    if args.stage_decode:
        cmd.append("--stage-decode")
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    thinking = False
    answered = False
    with subprocess.Popen(cmd, stdin=subprocess.PIPE if use_pipe else None,
                          stdout=subprocess.PIPE, text=True, encoding="ascii") as proc:
        if use_pipe:
            ready = proc.stdout.readline().split()
            if len(ready) < 2 or ready[0] != "READY" or not ready[1].isdigit():
                proc.stdin.close()
                return proc.wait() or 1
            if int(ready[1]) < len(ids) + args.max_new:
                proc.stdin.write("QUIT\n")
                proc.stdin.close()
                print(f"Prompt and output exceed selected context of {ready[1]} tokens.", file=sys.stderr)
                return 1
            proc.stdin.write(f"GEN {args.max_new} temperature=0 {tokens}\nQUIT\n")
            proc.stdin.close()
        for line in proc.stdout:
            if line.startswith("ERR "):
                print(line.strip(), file=sys.stderr)
                return 1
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

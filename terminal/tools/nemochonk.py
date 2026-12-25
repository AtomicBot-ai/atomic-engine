"""Text generation and Metal chat with AtomicChat NemoChonk Nano and an opt-in CUDA or Metal build of strata-poly."""
import argparse
import codecs
import signal
import subprocess
import sys
from pathlib import Path

# Windows embedded Python may already have another release's tools on its path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from strata_tokenizer import Tokenizer  # noqa: E402


EFFORTS = ("low", "high", "max")


def prompt_ids(tokenizer, prompt, effort="low", history=()):
    if tokenizer.pre != "tekken-num3" or effort not in EFFORTS:
        raise ValueError("expected NemoChonk's tekken-num3 tokenizer and low, high or max effort")
    # Keep user text separate from the model's control tokens even if it contains [/INST].
    settings = '<s>[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]'
    ids = tokenizer.encode(settings, parse_special=True)

    def instruction(text):
        ids.append(tokenizer.ids["[INST]"])
        ids.extend(tokenizer.encode(text))
        ids.append(tokenizer.ids["[/INST]"])

    for user, answer in history:
        instruction(user)
        ids.extend(tokenizer.encode(answer))
        ids.append(tokenizer.ids["</s>"])
    instruction(prompt)
    return ids


class Reply:
    """Keep the raw continuation separate from the text used in the next turn."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.raw = []
        self.visible = []
        self.thinking = False
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token):
        self.raw.append(token)
        if token == self.tok.ids["[THINK]"]:
            self.thinking = True
        elif token == self.tok.ids["[/THINK]"]:
            self.thinking = False
        elif token == self.tok.ids["</s>"]:
            return self.decoder.decode(b"", final=True)
        elif not self.thinking:
            self.visible.append(token)
            return self.decoder.decode(self.tok.token_bytes(token))
        return ""


def stream_turn(proc, ids, limit, reply):
    # The worker is in a separate session. Keep reading until DONE even if
    # Ctrl-C arrives halfway through a token, before accepting another GEN.
    sent = stopping = stopped = False

    def stop(signum, frame):
        nonlocal stopping, stopped
        stopping = True
        if sent and not stopped:
            stopped = True
            proc.stdin.write("STOP\n")
            proc.stdin.flush()

    previous = signal.signal(signal.SIGINT, stop)
    try:
        proc.stdin.write(f"GEN {limit} temperature=0 " + ",".join(map(str, ids)) + "\n")
        proc.stdin.flush()
        sent = True
        if stopping:
            stop(None, None)
        for line in proc.stdout:
            if line.startswith("T "):
                chunk = reply.push(int(line[2:]))
                if reply.thinking and (len(reply.raw) == 1 or len(reply.raw) % 512 == 0):
                    print(f"Thinking… {len(reply.raw)} tokens generated. "
                          "Press Ctrl-C to pause.", file=sys.stderr)
                if chunk:
                    print(chunk, end="", flush=True)
            elif line.startswith("DONE "):
                fields = line.split()
                print()
                generated, ms = int(fields[1]), float(fields[4])
                speed = f" decode={1000*(generated-1)/ms:.2f} tok/s" if generated > 1 and ms > 0 else ""
                print(f"finish={fields[5]} reused={fields[8]} read={fields[14]} "
                      f"generated={generated}{speed}", file=sys.stderr)
                return fields[5]
            elif line.startswith("ERR "):
                raise RuntimeError(line.strip())
        raise RuntimeError("Nano worker stopped before DONE")
    finally:
        signal.signal(signal.SIGINT, previous)


def chat(cmd, tok, effort, limit):
    history = []
    pending = None
    with subprocess.Popen(cmd + ["--chat-cache"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="ascii", start_new_session=True) as proc:
        try:
            ready = proc.stdout.readline().split()
            if len(ready) < 3 or ready[0] != "READY" or "stop" not in ready:
                raise RuntimeError("Expected a Metal Nano worker with STOP support")
            context = int(ready[1])
            print(f"NemoChonk context={context} effort={effort}. Ctrl-C to stop. "
                  "/continue, /answer, /effort low|high|max, /reset, /quit", file=sys.stderr)
            while True:
                try:
                    line = input("> " if sys.stdin.isatty() else "")
                except (EOFError, KeyboardInterrupt):
                    break
                if not line.strip():
                    continue
                if line == "/quit":
                    break
                if line == "/reset":
                    proc.stdin.write("CLEAR\n")
                    proc.stdin.flush()
                    if proc.stdout.readline().strip() != "CLEARED":
                        raise RuntimeError("Nano cache reset failed")
                    history.clear()
                    pending = None
                    continue
                if line.split()[0] == "/effort":
                    parts = line.split()
                    if len(parts) != 2 or parts[1] not in EFFORTS:
                        print("Use /effort low|high|max", file=sys.stderr)
                    elif effort != parts[1]:
                        effort = parts[1]
                        pending = None
                        print(f"effort={effort}", file=sys.stderr)
                    continue
                if line in ("/continue", "/answer"):
                    if pending is None:
                        print("No interrupted turn.", file=sys.stderr)
                        continue
                    user, prompt, reply = pending
                    if line == "/answer":
                        if not reply.thinking:
                            print("No open reasoning block. Use /continue.", file=sys.stderr)
                            continue
                        if len(prompt) + len(reply.raw) + 1 >= context:
                            print("No room left for an answer.", file=sys.stderr)
                            continue
                        reply.push(tok.ids["[/THINK]"])
                else:
                    user, prompt, reply = line, prompt_ids(tok, line, effort, history), Reply(tok)
                ids = prompt + reply.raw
                available = context - len(ids)
                if available <= 0:
                    print("Context full. Use /reset or start with a larger window.", file=sys.stderr)
                    continue
                reason = stream_turn(proc, ids, min(limit, available) if limit else available, reply)
                if reason in ("length", "cancel"):
                    if len(prompt) + len(reply.raw) >= context:
                        pending = None
                        print("Context full. Turn discarded. Use /reset or a larger window.", file=sys.stderr)
                        continue
                    pending = user, prompt, reply
                    can_close = reply.thinking and len(prompt) + len(reply.raw) + 1 < context
                    hint = " or /answer to end reasoning" if can_close else ""
                    print("Use /continue to resume" + hint + ".", file=sys.stderr)
                else:
                    pending = None
                    answer = tok.decode(reply.visible)
                    if answer.strip() and not reply.thinking:
                        history.append((user, answer))
                    else:
                        print("No final answer. Turn discarded.", file=sys.stderr)
        except (RuntimeError, BrokenPipeError) as error:
            print(error, file=sys.stderr)
            return 1
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--effort", choices=EFFORTS, default="low")
    parser.add_argument("--max-new", type=int, help="output per request (default 256, remaining context in chat)")
    parser.add_argument("--answer-reserve", type=int,
                        help="override the Auto answer reserve in tokens (0 disables)")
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
    parser.add_argument("--chat", action="store_true", help="interactive Metal chat with a resident prefix cache")
    parser.add_argument("prompt", nargs="?")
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
    if args.chat != (args.prompt is None):
        parser.error("provide a prompt or use --chat")
    if not args.chat and args.max_new is None:
        args.max_new = 256
    if args.max_new is not None and args.max_new < 1:
        parser.error("--max-new must be positive")
    if args.answer_reserve is not None and not 0 <= args.answer_reserve <= 2147483647:
        parser.error("--answer-reserve must be a nonnegative 32-bit integer")
    tokenizer = Tokenizer.from_gguf(args.model)
    ids = [] if args.chat else prompt_ids(tokenizer, args.prompt, args.effort)
    if not args.chat and limit is not None and len(ids) + args.max_new > limit:
        parser.error("keep the prompt and requested output within the context limit")
    cmd = [str(args.engine.resolve()), "--nemochonk", "--model", str(args.model)]
    if args.auto:
        cmd.append("--auto")
        if args.context_cap is not None:
            cmd.extend(["--context-cap", str(args.context_cap)])
    if args.answer_reserve is not None:
        cmd.extend(["--answer-reserve", str(args.answer_reserve)])
    if args.no_draft:
        cmd.append("--no-draft")
    if args.prefill_batch is not None:
        cmd.extend(["--prefill-batch", str(args.prefill_batch)])
    tokens = ",".join(map(str, ids))
    # Long ID lists can exceed the OS limit for a single argument.
    use_pipe = args.chat or len(ids) > 2048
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
    if args.chat:
        return chat(cmd, tokenizer, args.effort, args.max_new)
    reply = Reply(tokenizer)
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
                chunk = reply.push(int(line[2:]))
                answered |= bool(chunk.strip())
                if chunk:
                    print(chunk, end="", flush=True)
        print(reply.decoder.decode(b"", final=True))
        status = proc.wait()
        if not status and not answered:
            print("No final answer. Check the generation budget.", file=sys.stderr)
            return 1
        return status


if __name__ == "__main__":
    sys.exit(main())

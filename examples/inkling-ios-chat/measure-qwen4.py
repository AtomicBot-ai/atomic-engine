#!/usr/bin/env python3
"""Run one non-sensitive Qwen4Chat smoke conversation on an iPhone."""

import argparse
import base64
import json
from pathlib import Path
import subprocess


def run(device, bundle, options, output, allow_wireless=False):
    cli = ["xcrun", "devicectl", "device"]
    info = subprocess.check_output(cli + ["info", "details", "--device", device,
                                          "--quiet", "--json-output", "-", "--timeout", "30"])
    transport = json.loads(info)["result"]["connectionProperties"]["transportType"]
    if transport != "wired" and not (allow_wireless and transport == "localNetwork"):
        raise RuntimeError("Connect via USB or opt in to a local network launch with --allow-wireless")
    if bundle in {"app.atomicchat.com", "app.atomicchat.backgroundtest"}:
        raise ValueError("This runner expects a separate Qwen4Chat test app")
    timeout = "2400" if options.get("QwenScript") else "900"
    command = cli + ["process", "launch", "--terminate-existing", "--console",
                     "--device", device, "--timeout", timeout, bundle, "--"]
    for key, value in options.items():
        if value is not None:
            command.extend(["-" + key, str(value)])
    script = json.loads(base64.b64decode(options["QwenScript"])) if options.get("QwenScript") else []
    left = len(script) or (2 if options.get("QwenFollowUp") else 1)
    stats = None
    expected = []
    if options.get("QwenNoCache") == "YES":
        expected.append("Qwen4 expert F_NOCACHE=1")
    if options.get("QwenSecondChance") == "YES":
        expected.append("Qwen4 expert second chance enabled")
    if options.get("QwenPrefetch") is not None:
        expected.append(f"prefetch={options['QwenPrefetch']} ready=")
    profile = options.get("QwenMillieProfile")
    if options.get("QwenNoDraft") == "YES" or profile == "plain":
        expected.append("Millie draft disabled")
        if profile == "stock":
            profile = "plain"
    if profile in ("stock", "plain", "overlap"):
        expected.append(f"Qwen4 backend Millie profile={profile}")
    with output.open("x", encoding="utf-8") as log:
        print(json.dumps(options, ensure_ascii=False), file=log, flush=True)
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", bufsize=1)
        try:
            for line in proc.stdout:
                print(line, end="", file=log, flush=True)
                expected = [marker for marker in expected if marker not in line]
                if line.startswith(("Qwen4 ", "Millie stats ", "ERROR:")):
                    print(line.rstrip(), flush=True)
                if line.startswith("Millie stats "):
                    stats = json.loads(line.removeprefix("Millie stats "))
                if line.startswith("Qwen4 result "):
                    result = json.loads(line.removeprefix("Qwen4 result "))
                    step = script[-left] if script else {}
                    if step.get("expectFull"):
                        if stats or result["text"] or not result["status"].startswith("Context full ("):
                            raise RuntimeError("Expected a preflight rejection with history preserved")
                    elif result["status"] not in ("Reply complete", "Reply length limit reached") or not result["text"]:
                        raise RuntimeError(result["status"])
                    elif script:
                        if not stats or not stats["completed"]:
                            raise RuntimeError("Missing complete Millie turn")
                        if stats["promptTokens"] + stats["estimatedTokens"] > step["context"]:
                            raise RuntimeError("Exceeded the configured context")
                        if bool(stats["thinkingStarted"]) != bool(step.get("thinking")):
                            raise RuntimeError("Reasoning mode mismatch")
                        if stats["thinkingTokens"] > step.get("thinking", 0):
                            raise RuntimeError("Exceeded the thinking budget")
                        if stats["promptTokensReused"] + stats["promptTokensDecoded"] != stats["promptTokens"]:
                            raise RuntimeError("Inconsistent prefix counters")
                        if "expectImageHits" in step and stats.get("atomicImageHits") != step["expectImageHits"]:
                            raise RuntimeError("Unexpected image encoder cache count")
                        if "expectReuse" in step and bool(stats["promptTokensReused"]) != step["expectReuse"]:
                            raise RuntimeError("Unexpected prefix reuse")
                        if "expectHistory" in step and stats.get("historyAction") != step["expectHistory"]:
                            raise RuntimeError(f"Unexpected history action {stats.get('historyAction')}")
                        if "expectPinned" in step and stats.get("historyPhotoPinned") != step["expectPinned"]:
                            raise RuntimeError("Unexpected photo retention")
                        if "expectBefore" in step and stats.get("historyBefore") != step["expectBefore"]:
                            raise RuntimeError("Unexpected token count before reduction")
                        if step.get("history", "off") == "off" and "historyAction" in stats:
                            raise RuntimeError("Unexpected history processing")
                        if "expectPrefill" in step and stats.get("prefillMode") != step["expectPrefill"]:
                            raise RuntimeError("Unexpected prefill mode")
                        if step.get("prefillRows") and stats.get("prefillMode") == "wide":
                            if stats["prefillBatchRows"] > step["prefillRows"]:
                                raise RuntimeError("Exceeded the requested prefill width")
                        for literal in step.get("expectText", []):
                            if literal.casefold() not in result["text"].casefold():
                                raise RuntimeError(f"Expected {literal!r} in the visible answer")
                    stats = None
                    left -= 1
                    if not left:
                        if expected:
                            raise RuntimeError(f"Missing enabled experiment markers: {expected}")
                        return
                if line.startswith("Qwen4 load ") and "Ready available=" not in line:
                    raise RuntimeError(line.strip())
            raise RuntimeError(f"No complete response, see {output}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--allow-wireless", action="store_true",
                        help="Allow launching the already installed app on a paired iPhone over the LAN")
    parser.add_argument("--bundle", default="com.atomicengine.qwen4")
    parser.add_argument("--output", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--script", type=Path, help="Local JSON array of synthetic Millie turns")
    parser.add_argument("--follow-up")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--budget", type=int, default=4096, help="Engine budget in MiB")
    parser.add_argument("--microbatch", choices=[64, 128, 256], type=int, default=64)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--nocache", action="store_true")
    parser.add_argument("--second-chance", action="store_true")
    parser.add_argument("--prefetch", choices=[0, 4], type=int,
                        help="Override automatic expert prefetch in the lab build")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--no-draft", action="store_true", help="Run the Millie comparison without a draft")
    parser.add_argument("--millie-profile", choices=("atomic", "stock", "plain", "overlap"),
                        help="Select the backend in a dual Qwen4Chat build")
    parser.add_argument("--cooldown", action="store_true", help="Wait for a nominal or fair thermal state")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.tokens <= 128 or not 4096 <= args.budget <= 6144:
        parser.error("Use 1..128 tokens and an engine budget of 4096..6144 MiB")
    if args.reuse and not args.follow_up:
        parser.error("--reuse requires --follow-up")
    if args.no_draft and args.millie_profile in ("atomic", "overlap"):
        parser.error("Use --millie-profile stock for a dual-build control without DFlash")
    encoded = None
    if args.script:
        if args.millie_profile != "plain" or args.follow_up:
            parser.error("--script requires --millie-profile plain and replaces --follow-up")
        steps = json.loads(args.script.read_text(encoding="utf-8"))
        if not isinstance(steps, list) or not steps:
            parser.error("Provide at least one test turn")
        for step in steps:
            if not isinstance(step, dict) or not isinstance(step.get("prompt"), str) or not step["prompt"].strip():
                parser.error("A step needs a text prompt")
            step["prompt"] = step["prompt"].strip()
            if step.get("context") not in (1024, 2048, 4096, 8192, 16384, 32768):
                parser.error("Choose a supported context size between 1024 and 32768")
            tokens = step.setdefault("tokens", args.tokens)
            thinking = step.get("thinking", 0)
            if not 1 <= tokens <= 512 or thinking < 0 or (thinking and thinking + 2 > tokens):
                parser.error("Reserve a closing token and visible output after thinking")
            if step.get("image") not in (None, "red-circle", "blue-square"):
                parser.error("Unknown test image")
            if step.get("replaceImage") not in (None, "red-circle", "blue-square"):
                parser.error("Unknown replacement image")
            if step.get("prefillRows", 0) not in (0, 64, 128, 256):
                parser.error("Invalid prefill experiment width")
            if step.get("history", "off") not in ("off", "trim", "summary"):
                parser.error("Choose off, trim or summary for history")
            if step.get("idle") and step.get("history") != "summary":
                parser.error("Idle preparation requires local summaries")
            if "restore" in step and (step is not steps[0] or step.get("liveSearch") or "history" not in step):
                parser.error("Only restore text fixtures on the first offline step with a history policy")
            if "liveSearch" in step and type(step["liveSearch"]) is not bool:
                parser.error("liveSearch must be true or false")
            if ("callBody" in step) != ("toolResult" in step):
                parser.error("Supply both callBody and toolResult")
        args.prompt = steps[0]["prompt"]
        encoded = base64.b64encode(json.dumps(steps, ensure_ascii=False).encode()).decode()
    run(args.device, args.bundle, {
        "QwenScript": encoded,
        "SmokePrompt": args.prompt, "QwenFollowUp": args.follow_up, "QwenOutput": args.tokens,
        "QwenBudgetMiB": args.budget, "QwenChatProfile": "YES", "QwenMeasurePrompt": "YES",
        "QwenMicrobatch": args.microbatch,
        "QwenProfile": "YES" if args.profile else "NO",
        "QwenNoCache": "YES" if args.nocache else "NO",
        "QwenSecondChance": "YES" if args.second_chance else "NO",
        "QwenPrefetch": args.prefetch,
        "QwenSplitPLE": "YES" if args.split else "NO",
        "QwenNoDraft": "YES" if args.no_draft else "NO",
        "QwenMillieProfile": args.millie_profile,
        "QwenWaitForCool": "YES" if args.cooldown else "NO",
        "QwenReuse": "YES" if args.reuse else "NO",
    }, args.output, args.allow_wireless)

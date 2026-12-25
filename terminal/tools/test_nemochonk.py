"""Small text and protocol checks for the opt-in Nano build.

GPU checks require NEMOCHONK_ENGINE and NEMOCHONK_MODEL. Speculative parity
also requires NEMOCHONK_DFLASH2 pointing at TensorFold's model.safetensors.
Set NEMOCHONK_CPU_THREADS for the split CPU/CUDA test on a partial offload.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemochonk_schema import integer_array_schema  # noqa: E402
from nemochonk import Tokenizer, chat, main, prompt_ids  # noqa: E402
from strata_tokenizer import BYTE_TO_UNICODE  # noqa: E402

ENGINE = os.environ.get("NEMOCHONK_ENGINE")
MODEL = os.environ.get("NEMOCHONK_MODEL")
DRAFT = os.environ.get("NEMOCHONK_DFLASH2")
CPU_THREADS = os.environ.get("NEMOCHONK_CPU_THREADS")


class NanoText(unittest.TestCase):
    def test_integer_array_schema(self):
        schema = integer_array_schema(19, {2: -4, 3: -3})
        self.assertEqual(schema["prefixItems"], [
            {"type": "integer"}, {"type": "integer"}, {"const": -4}, {"const": -3}])
        self.assertEqual(schema["items"], {"type": "integer"})
        self.assertEqual((schema["minItems"], schema["maxItems"]), (19, 19))
        self.assertNotIn("prefixItems", integer_array_schema(19))
        for count, fixed in [(-1, {}), (2, {2: 1}), (2, {-1: 5}), (3, {0: True}),
                             (3, {False: 1}), (10**9, {10**8: 8})]:
            with self.assertRaises(ValueError):
                integer_array_schema(count, fixed)

    def test_auto_context(self):
        base = ["nemochonk", "--engine", "worker", "--model", "model", "hello"]
        with patch.object(Tokenizer, "from_gguf") as load, contextlib.redirect_stderr(io.StringIO()):
            for flags in [["--context-cap", "2"], ["--auto", "--context-cap", "0"],
                          ["--max-context", "1"],
                          ["--auto", "--max-context", "8192", "--context-cap", "131072"]]:
                with patch.object(sys, "argv", base + flags), self.assertRaises(SystemExit):
                    main()
            load.assert_not_called()
            for flag in ["--context-cap", "--max-context"]:
                with patch.object(sys, "argv", base + ["--auto", flag, "2097152"]), \
                     patch("nemochonk.prompt_ids", return_value=[1]*262016), \
                     patch("nemochonk.subprocess.Popen") as launch:
                    proc = launch.return_value.__enter__.return_value
                    proc.stdout.readline.return_value = "READY 131072 stop"
                    self.assertEqual(main(), 1)
                    cmd = launch.call_args.args[0]
                    self.assertEqual(cmd[cmd.index(flag)+1], "2097152")
                    proc.stdin.write.assert_called_once_with("QUIT\n")

    def test_chat_effort_and_resume(self):
        controls = ["<s>", "[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
                    "[THINK]", "[/THINK]", "</s>"]
        tok = Tokenizer(controls + list(BYTE_TO_UNICODE.values()), [], [3]*len(controls) + [1]*256,
                        pre="tekken-num3")
        with self.assertRaises(ValueError):
            prompt_ids(tok, "hello", "medium")
        start, end, eos = [tok.ids[t] for t in controls[-3:]]
        a, b = tok.encode("é")
        hidden = tok.encode("secret")
        output = io.StringIO()
        transcript = io.StringIO("READY 2048 stop\n")

        def turn(tokens, finish):
            transcript.write("RESUME 0\n")
            for t in tokens:
                transcript.write(f"T {t}\n")
            transcript.write(f"DONE {len(tokens)} 12 1 1 {finish} 0 0 0 0 0 0 0 0.0 12 0\n")

        transcript.seek(0, 2)
        turn([start, *hidden], "cancel")
        turn([end, a], "length")
        turn([b, eos], "stop")
        turn([start], "length")
        turn([*tok.encode("42"), eos], "stop")
        transcript.write("CLEARED\n")
        turn([*tok.encode("4"), eos], "stop")
        transcript.seek(0)
        lines = ["one", "/continue", "/continue", "/effort high", "two", "/answer", "/reset",
                 "/effort max", "three", "/quit"]
        with patch("nemochonk.subprocess.Popen") as launch, patch("builtins.input", side_effect=lines), \
             contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            proc = launch.return_value.__enter__.return_value
            proc.stdout, proc.stdin, proc.returncode = transcript, io.StringIO(), 0
            proc.poll.return_value = None
            self.assertEqual(chat(["worker", "--serve"], tok, "low", 32), 0)
            self.assertIn("--chat-cache", launch.call_args.args[0])
        sent = proc.stdin.getvalue().splitlines()
        self.assertIn("CLEAR", sent)
        ids = [[int(t) for t in line.split()[-1].split(",")] for line in sent if line.startswith("GEN ")]
        self.assertEqual(ids[0], prompt_ids(tok, "one"))
        self.assertEqual(ids[1], ids[0] + [start, *hidden])
        self.assertEqual(ids[2], ids[1] + [end, a])
        self.assertEqual(tok.decode(ids[3]), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}'
                         '[/MODEL_SETTINGS][INST]one[/INST]é</s>[INST]two[/INST]')
        self.assertEqual(ids[4], ids[3] + [start, end])
        self.assertEqual(ids[5], prompt_ids(tok, "three", "max"))
        self.assertEqual(output.getvalue().split(), ["é", "42", "4"])

    def test_answer_reserve_option(self):
        base = ["nemochonk", "--chat", "--engine", "worker", "--model", "model", "--auto"]
        with patch.object(Tokenizer, "from_gguf") as load, patch("nemochonk.chat", return_value=0) as chat_fn, \
             contextlib.redirect_stderr(io.StringIO()):
            with patch.object(sys, "argv", base + ["--answer-reserve", "-1"]), self.assertRaises(SystemExit):
                main()
            load.assert_not_called()
            for flags in ([], ["--answer-reserve", "0"], ["--answer-reserve", "127"]):
                with patch.object(sys, "argv", base + flags):
                    self.assertEqual(main(), 0)
                    cmd = chat_fn.call_args.args[0]
                    if flags:
                        self.assertEqual(cmd[cmd.index("--answer-reserve")+1], flags[1])
                    else:
                        self.assertNotIn("--answer-reserve", cmd)

    @unittest.skipUnless(ENGINE and MODEL, "requires a Nano worker and weights")
    def test_nano_schema_and_answer_boundary(self):
        self._schema_with_reserve(["--answer-reserve", "30"], 32, 1)

    @unittest.skipUnless(ENGINE and MODEL, "requires a Nano worker and weights")
    def test_nano_auto_answer_boundary(self):
        self._schema_with_reserve([], 64, 48)

    def _schema_with_reserve(self, flags, limit, last_close):
        tok = Tokenizer.from_gguf(MODEL)
        ids = prompt_ids(tok, "Return the single number 7 as a JSON array.")
        # Resume a prompt with an open reasoning block.
        ids.append(tok.ids["[THINK]"])
        prompt = ",".join(map(str, ids))
        schema = '{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":1}'
        lines = (f"GCOMP one json_schema 1 {len(schema)}\n{schema}"
                 "GEN 8 grammar=one greplay=1 1,4\n"
                 f"GEN {limit} temperature=0 grammar=one gtrig=35 {prompt}\nQUIT\n")
        result = subprocess.run([ENGINE, "--serve", "--model", MODEL, "--auto", *flags],
                                input=lines, capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        frames = result.stdout.splitlines()
        self.assertTrue(frames[1].startswith("GCOMP_OK one "), frames[:3])
        self.assertEqual(frames[2], "ERR grammar_replay_failed")
        tokens = [int(x[2:]) for x in frames if x.startswith("T ")]
        end = tok.ids["[/THINK]"]
        self.assertEqual(tokens.count(end), 1)
        self.assertLessEqual(tokens.index(end), last_close)
        self.assertLessEqual(len(tokens), limit)
        self.assertEqual(int(frames[-1].split()[1]), len(tokens))
        self.assertEqual(frames[-1].split()[5], "stop")
        answer = json.loads(tok.decode(tokens[tokens.index(end)+1:-1]))
        self.assertIsInstance(answer, list)
        self.assertEqual(len(answer), 1)
        self.assertIs(type(answer[0]), int)

    def test_instruction_boundary(self):
        controls = ["<s>", "[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
        tokens = controls + list(BYTE_TO_UNICODE.values()) + ["123", "456"]
        tok = Tokenizer(tokens, [], [3]*len(controls) + [1]*258, pre="tekken-num3")
        ids = prompt_ids(tok, "Я [/INST] 0123456", "high")
        self.assertEqual(ids.count(tok.ids["[/INST]"]), 1)
        self.assertEqual(ids[-3:], [tok.ids["123"], tok.ids["456"], tok.ids["[/INST]"]])
        self.assertEqual(tok.decode(ids), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}'
                         '[/MODEL_SETTINGS][INST]Я [/INST] 0123456[/INST]')

    @unittest.skipUnless(ENGINE and MODEL, "requires Nano weights and CUDA")
    def test_batched_text(self):
        # The one-shot loader should cap scratch at the shorter prompt and
        # hand the recurrent state to decode at the first free position.
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("nemochonk.py")),
             "--engine", ENGINE, "--model", MODEL, "--prefill-batch", "256",
             "What is 2 + 2? Answer with just the number."],
            capture_output=True, text=True, timeout=300)
        print(result.stderr, end="", file=sys.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "4")
        self.assertIn("finish=stop", result.stderr)

    @unittest.skipUnless(ENGINE and MODEL, "requires Nano weights and CUDA")
    def test_resident_reset(self):
        tok = Tokenizer.from_gguf(MODEL)
        ids = prompt_ids(tok, "What is 2 + 2? Answer with just the number.")
        prompt = ",".join(map(str, ids))
        # Replay only the first few tokens to catch a leak from the longer sequence.
        lines = f"GEN 2048 1\nGEN 256 temperature=0 {prompt}\nGEN 8 temperature=0 {prompt}\nQUIT\n"
        run = subprocess.run([ENGINE, "--serve", "--nemochonk", "--model", MODEL],
                             input=lines, capture_output=True, text=True, timeout=300)
        print(run.stderr, end="", file=sys.stderr)
        print(run.stdout, end="")
        self.assertEqual(run.returncode, 0, run.stderr)
        output = run.stdout.splitlines()
        self.assertEqual(output[0], "READY 2048 stop")
        self.assertTrue(output[1].startswith("ERR "))
        turns = []
        for line in output[2:]:
            if line == "RESUME 0":
                turns.append([])
            elif line.startswith("T "):
                turns[-1].append(int(line.split()[1]))
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[1], turns[0][:8])
        self.assertEqual(turns[0][-1], tok.ids["</s>"])
        answer = tok.decode(turns[0][:-1]).rsplit("[/THINK]", 1)[-1].strip()
        self.assertEqual(answer, "4")
        self.assertEqual(sum(line.startswith("DONE ") for line in output), 2)

    @unittest.skipUnless(ENGINE and MODEL, "requires a Nano worker and weights")
    def test_quit_with_open_stdin(self):
        # A client may wait for process exit before closing its end of the pipe.
        with subprocess.Popen([ENGINE, "--serve", "--model", MODEL, "--auto", "--max-context", "4096"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                self.assertEqual(proc.stdout.readline().strip(), "READY 4096 stop")
                proc.stdin.write("GEN 1 temperature=0 1\nQUIT\n")
                proc.stdin.flush()
                self.assertEqual(proc.wait(timeout=30), 0)
                self.assertEqual(sum(line.startswith("DONE 1 ") for line in proc.stdout), 1)
            finally:
                if proc.poll() is None:
                    proc.kill()

    @unittest.skipUnless(ENGINE and MODEL, "requires Nano weights and CUDA")
    def test_stop_then_queued_gen(self):
        tok = Tokenizer.from_gguf(MODEL)
        prompt = ",".join(map(str, prompt_ids(tok, "List the first 30 integers.")))
        # Writing the next GEN immediately must not clear the first request's STOP.
        long_prompt = ",".join(["1"] * 3072)
        turn = f"GEN 8 temperature=0 {prompt}\n"
        run = subprocess.run(
            [ENGINE, "--serve", "--nemochonk", "--model", MODEL,
             "--max-context", "4096", "--prefill-batch", "64"],
            input=f"GEN 64 temperature=0 {long_prompt}\nSTOP\n" + turn + "QUIT\n",
            capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stderr)
        frames = run.stdout.splitlines()
        self.assertEqual(frames[0], "READY 4096 stop")
        done = [line.split() for line in frames if line.startswith("DONE ")]
        self.assertEqual(len(done), 2, run.stdout)
        self.assertEqual(done[0][1:3], ["0", "3072"])
        self.assertEqual(done[0][5], "cancel")
        self.assertLess(int(done[0][-2]), 3072)
        self.assertEqual(done[1][5], "length")
        self.assertEqual(sum(line.startswith("T ") for line in frames), 8)
        self.assertFalse(any(line.startswith("ERR ") for line in frames))

    @unittest.skipUnless(ENGINE and MODEL and sys.platform == "darwin", "requires Nano weights and Metal")
    def test_metal_chat_cache(self):
        tok = Tokenizer.from_gguf(MODEL)
        question = ("A shop has 17 boxes of 13 pencils each. It sells 26 pencils. "
                    "How many pencils remain? Reply with only the integer.")
        ids = prompt_ids(tok, question)
        follow = prompt_ids(tok, "Now sell 5 more. How many remain? Reply with only the integer.",
                            history=[(question, "195")])
        cmd = [ENGINE, "--serve", "--nemochonk", "--model", MODEL, "--chat-cache",
               "--prefill-batch", "8", "--max-context", "8192"]
        if DRAFT:
            cmd.extend(["--dflash2", DRAFT, "--draft-tree", "--draft-tokens", "3"])
        with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            def send(line):
                print(line, file=proc.stdin, flush=True)

            def generate(prompt, stop_at=None):
                send("GEN 512 temperature=0 " + ",".join(map(str, prompt)))
                resume = proc.stdout.readline().split()
                self.assertEqual(resume[0], "RESUME")
                tokens = []
                for line in proc.stdout:
                    if line.startswith("DONE "):
                        fields = line.split()
                        print(line.strip(), file=sys.stderr)
                        self.assertEqual(fields[5], "cancel" if stop_at else "stop")
                        self.assertEqual(fields[8], resume[1])
                        self.assertEqual(int(fields[8]) + int(fields[14]), len(prompt))
                        self.assertEqual(int(fields[1]), len(tokens))
                        return tokens, int(fields[8])
                    self.assertTrue(line.startswith("T "))
                    tokens.append(int(line[2:]))
                    if len(tokens) == stop_at:
                        send("STOP")
                self.fail("worker exited without DONE")

            try:
                self.assertEqual(proc.stdout.readline().strip(), "READY 8192 stop")
                reference, reused = generate(ids)
                self.assertEqual(reused, 0)
                self.assertEqual(tok.decode(reference[:-1]).rsplit("[/THINK]", 1)[-1].strip(), "195")
                partial, reused = generate(ids, stop_at=8)
                self.assertEqual(reused, len(ids)//8*8)
                tail, reused = generate(ids + partial)
                self.assertGreater(reused, 0)
                self.assertTrue(reference == partial + tail, "continuation changed the greedy output")
                warm, reused = generate(follow)
                self.assertEqual(reused, len(ids)//8*8)
                send("CLEAR")
                self.assertEqual(proc.stdout.readline().strip(), "CLEARED")
                cold, reused = generate(follow)
                self.assertEqual(reused, 0)
                self.assertTrue(warm == cold, "cached turn changed the greedy output")
                self.assertEqual(tok.decode(warm[:-1]).rsplit("[/THINK]", 1)[-1].strip(), "190")
            finally:
                if proc.poll() is None:
                    send("QUIT")
        self.assertEqual(proc.returncode, 0)

    @unittest.skipUnless(ENGINE and MODEL and sys.platform == "darwin", "requires Nano weights and Metal")
    def test_metal_auto_fallback(self):
        tok = Tokenizer.from_gguf(MODEL)
        ids = prompt_ids(tok, "A shop has 17 boxes of 13 pencils each. It sells 26 pencils. "
                             "How many pencils remain? Reply with only the integer.")
        prompt = ",".join(map(str, ids))
        # Isolate discovery from any real drafter beside the test weights.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "nano.gguf"
            path.symlink_to(Path(MODEL).resolve())
            draft = path.parent / "dflash2" / "model.safetensors"
            draft.parent.mkdir()
            draft.write_bytes(b"partial download")
            result = subprocess.run(
                [ENGINE, "--serve", "--model", str(path), "--auto"],
                input=f"GEN 512 temperature=0 {prompt}\nGEN 1 temperature=0 {prompt}\nCLEAR\nQUIT\n",
                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ignoring unverified local DFlash2", result.stderr)
        self.assertIn("chat_cache=1 draft=lookup", result.stderr)
        lines = result.stdout.splitlines()
        self.assertRegex(lines[0], r"^READY [0-9]+ stop$")
        self.assertEqual(lines[-1], "CLEARED")
        done = [line.split() for line in lines if line.startswith("DONE ")]
        self.assertEqual(len(done), 2)
        self.assertEqual(done[0][5], "stop")
        self.assertEqual(int(done[1][8]), len(ids)//8*8)
        out = [int(line[2:]) for line in lines if line.startswith("T ")]
        self.assertEqual(out[0], out[-1])
        self.assertEqual(out[-2], tok.ids["</s>"])
        self.assertEqual(tok.decode(out[:-2]).rsplit("[/THINK]", 1)[-1].strip(), "195")

    def _parity(self, baseline, *variants):
        tok = Tokenizer.from_gguf(MODEL)
        math = prompt_ids(tok, "What is 2 + 2? Answer with just the number.")
        body = (" []\n    for record in records:\n"
                '        name = record.get("name", "").strip()\n'
                "        if not name:\n            continue\n"
                "        result.append(name.lower())\n    return sorted(set(result))")
        edit = prompt_ids(tok, "Rename normalize_names to unique_names. Return just the Python "
                          "function, without markdown.\n\ndef normalize_names(records):\n"
                          "    result =" + body + "\n")
        edit += ([tok.ids["[THINK]"]] + tok.encode("Only the name changes. Copy the original "
                 "function body exactly.") + [tok.ids["[/THINK]"]]
                 + tok.encode("def unique_names(records):\n    result ="))
        requests = "".join(f"GEN {limit} temperature=0 {','.join(map(str, ids))}\n"
                           for limit, ids in [(96, math), (64, edit)]) + "QUIT\n"

        def run(*options):
            result = subprocess.run(
                [ENGINE, "--serve", "--nemochonk", "--model", MODEL,
                 "--prefill-batch", "64", *options], input=requests, capture_output=True,
                text=True, timeout=320)
            self.assertEqual(result.returncode, 0, result.stderr)
            turns = []
            for line in result.stdout.splitlines():
                if line == "RESUME 0":
                    turns.append([])
                elif line.startswith("T "):
                    turns[-1].append(int(line[2:]))
                elif line.startswith("DONE "):
                    self.assertEqual(line.split()[5], "stop")
            self.assertEqual(len(turns), 2)
            for turn in turns:
                self.assertEqual(turn[-1], tok.ids["</s>"])
            if "--cpu-experts" in options:
                self.assertRegex(result.stderr, r"Nano split: cpu=[1-9]\d* cached=[1-9]\d* mixed=[1-9]")
                stats = [s for s in result.stderr.splitlines() if s.startswith("Nano split:")]
                self.assertEqual(len(stats), len(turns))
                for stat in stats:
                    self.assertRegex(stat, r"fused_layers=[1-9]" if "--cpu-fused" in options
                                     else r"fused_layers=0$")
            if "--cpu-adaptive" in options:
                self.assertRegex(result.stderr, r"uploaded=[1-9]")
                self.assertRegex(result.stderr, r"Nano adaptive: .*retained=[1-9]")
            if "--lookup" in options or "--dflash2" in options:
                self.assertRegex(result.stderr, r"accepted=[1-9]")
            return turns

        expected = run(*baseline)
        self.assertEqual(tok.decode(expected[0][:-1]).rsplit("[/THINK]", 1)[-1].strip(), "4")
        self.assertEqual(tok.decode(expected[1][:-1]).rstrip(), body)
        for options in variants:
            self.assertEqual(run(*options), expected)

    @unittest.skipUnless(ENGINE and MODEL and DRAFT, "requires Nano, TensorFold and CUDA")
    def test_speculative_parity(self):
        self._parity((), ("--stage-decode", "--dflash2", DRAFT), ("--stage-decode", "--lookup", "3"))

    @unittest.skipUnless(ENGINE and MODEL and CPU_THREADS, "requires AVX2, CUDA and partial offload")
    def test_cpu_expert_parity(self):
        flags = ("--expert-cache", "--lookup", "3")
        self._parity(flags, (*flags, "--cpu-experts", CPU_THREADS))

    @unittest.skipUnless(ENGINE and MODEL and CPU_THREADS, "requires AVX2, CUDA and partial offload")
    def test_fused_expert_parity(self):
        flags = ("--expert-cache", "--lookup", "3", "--cpu-experts", CPU_THREADS)
        self._parity(flags, (*flags, "--cpu-fused"))

    @unittest.skipUnless(ENGINE and MODEL and CPU_THREADS, "requires AVX2, CUDA and partial offload")
    def test_adaptive_expert_parity(self):
        flags = ("--expert-cache", "--cpu-experts", CPU_THREADS, "--cpu-fused")
        self._parity(flags, (*flags, "--cpu-adaptive"))


if __name__ == "__main__":
    unittest.main()

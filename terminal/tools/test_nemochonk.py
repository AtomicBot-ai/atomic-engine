"""Small text and protocol checks for the opt-in Nano build.

GPU checks require NEMOCHONK_ENGINE and NEMOCHONK_MODEL. Speculative parity
also requires NEMOCHONK_DFLASH2 pointing at TensorFold's model.safetensors.
Set NEMOCHONK_CPU_THREADS for the split CPU/CUDA test on a partial offload.
"""
import contextlib
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemochonk import Tokenizer, main, prompt_ids  # noqa: E402
from strata_tokenizer import BYTE_TO_UNICODE  # noqa: E402

ENGINE = os.environ.get("NEMOCHONK_ENGINE")
MODEL = os.environ.get("NEMOCHONK_MODEL")
DRAFT = os.environ.get("NEMOCHONK_DFLASH2")
CPU_THREADS = os.environ.get("NEMOCHONK_CPU_THREADS")


class NanoText(unittest.TestCase):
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

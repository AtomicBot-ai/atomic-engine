"""Small text and protocol checks for the opt-in Nano build.

The GPU check runs only when NEMOCHONK_ENGINE and NEMOCHONK_MODEL are set.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemochonk import Tokenizer, prompt_ids  # noqa: E402
from strata_tokenizer import BYTE_TO_UNICODE  # noqa: E402

ENGINE = os.environ.get("NEMOCHONK_ENGINE")
MODEL = os.environ.get("NEMOCHONK_MODEL")


class NanoText(unittest.TestCase):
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
        self.assertEqual(output[0], "READY 2048")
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


if __name__ == "__main__":
    unittest.main()

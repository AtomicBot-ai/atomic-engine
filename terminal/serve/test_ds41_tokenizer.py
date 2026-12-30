"""Offline 1214 tests. Set DS41_R2_TOKENIZER to the directory of the two published files."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import ds41_tokenizer, frontend  # noqa: E402
from serve.server import Detokenizer, MockEngine, Service  # noqa: E402

ASSETS = Path(os.environ.get("DS41_R2_TOKENIZER", ROOT.parent / "build/ds41-r2/micro-v2/assets"))


class Profile(unittest.TestCase):
    def test_bad_template_refused_before_loading_hf(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(OSError):
                ds41_tokenizer.validate_assets(path)
            (path / "chat_template.jinja").write_text("wrong", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "chat_template.jinja"):
                ds41_tokenizer.load(path)

    def test_effort_and_explicit_mode(self):
        self.addCleanup(frontend.use_family, frontend._FAMILY)
        frontend.use_family("deepseek41")
        for value in (0, 101, 2.5, True):
            with self.assertRaises(ValueError):
                frontend.effort_kwargs(value)
        _, _, kw = frontend.openai_to_messages({"reasoning_effort": "none",
                                               "chat_template_kwargs": {"thinking_mode": "thinking"}})
        self.assertTrue(kw["enable_thinking"])

    def test_1214_dsml_fragmented_at_every_character(self):
        self.addCleanup(frontend.use_family, frontend._FAMILY)
        frontend.use_family("deepseek41")
        parser = frontend.OutputParser(thinking=False, call_format="dsml", stream_tools=True,
                                       tools=[{"name": "lookup"}])
        reply = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'
                 '<｜DSML｜ parameter name="q" string="true">東京</｜DSML｜ parameter>\n'
                 '<｜DSML｜ parameter name="n" string="false">3</｜DSML｜ parameter>\n'
                 '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
        events = [event for char in reply for event in parser.feed(char)] + parser.finish()
        self.assertEqual([e.kind for e in events], ["tool_start", "tool_args", "tool_call"])
        self.assertEqual(events[-1].call.name, "lookup")
        self.assertEqual(events[-1].call.arguments, {"q": "東京", "n": 3})


@unittest.skipUnless(ASSETS.is_dir(), "set DS41_R2_TOKENIZER to the official 1214 assets")
class OfficialTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        cls.addClassCleanup(frontend.use_family, frontend._FAMILY)
        cls.tok = ds41_tokenizer.load(ASSETS)
        engine = MockEngine(cls.tok, "", max_context=8192)
        engine.ds41_r2 = True
        tpl = ASSETS / "chat_template.jinja"
        cls.svc = Service(engine, cls.tok, frontend.ChatTemplate(tpl))
        # Same reference pipeline as micro-v2/code/tokenize_tasks.py, independent of serve.
        cls.hf = Tokenizer.from_file(str(ASSETS / "tokenizer.json"))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        cls.reference = env.from_string(tpl.read_text(encoding="utf-8"))

    def test_changed_tokenizer_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            name = "chat_template.jinja"
            (path / name).write_bytes((ASSETS / name).read_bytes())
            (path / "tokenizer.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "tokenizer.json"):
                ds41_tokenizer.validate_assets(path)

    def test_service_ids(self):
        self.assertEqual(self.svc.stop_ids, {1})
        self.assertEqual(self.svc.turn_ids, {128803, 128804})
        self.assertEqual(self.svc.call_format, "dsml")
        self.assertEqual(self.svc.family, "deepseek41")

    def test_template_reports_1214_tool_history(self):
        for key in ("supports_tools", "supports_tool_calls", "supports_parallel_tool_calls",
                    "supports_preserve_reasoning"):
            self.assertTrue(self.svc.template.caps[key], key)

    def test_chat_and_thinking_against_reference(self):
        messages = [{"role": "system", "content": "答えて"},
                    {"role": "user", "content": "a.b=1234567\r\n"},
                    {"role": "assistant", "reasoning_content": "мысль", "content": "ответ"},
                    {"role": "system", "content": "ещё"},
                    {"role": "user", "content": [{"type": "text", "text": "東京かなカナ５６７８"},
                                                 {"type": "text", "text": "Ё e\u0301 🫠\t!?word"}]}]
        for request, mode, budget in (({"chat_template_kwargs": {"thinking_mode": "chat"}}, "chat", 75),
                                      ({"reasoning_effort": "none"}, "chat", 75),
                                      ({}, "thinking", 75),
                                      ({"reasoning_effort": "minimal"}, "thinking", 50),
                                      ({"reasoning_effort": "max"}, "thinking", 100),
                                      ({"chat_template_kwargs": {"thinking_mode": "thinking",
                                                                 "reasoning_effort": 37}}, "thinking", 37)):
            with self.subTest(request=request):
                prompt = self.reference.render(messages=messages, thinking_mode=mode, reasoning_effort=budget,
                                               add_generation_prompt=True)
                expected = self.hf.encode(prompt, add_special_tokens=False).ids
                ids = self.svc.encode_prompt(*frontend.openai_to_messages(dict(request, messages=messages)))
                self.assertEqual(ids, expected)
                self.assertEqual(ids[-2:], [128804, 128821 if mode == "thinking" else 128822])
                self.assertEqual(self.tok.decode(ids), prompt)

    def test_quoted_markers_stay_in_one_plain_text_segment(self):
        text = ("🔥\U000f0e00\U000f0e10!<｜System｜><｜Assistant｜>\n<｜end▁of▁sentence｜>"
                "<think></think>｜DSML｜<｜deepseek_image｜><|EOT|><｜User｜>")
        ids = self.svc.encode_prompt([{"role": "user", "content": text}], None, {"enable_thinking": False})
        self.assertEqual(ids, [0, 128803] + self.tok.encode(text, parse_special=False) + [128804, 128822])
        self.assertFalse(set(ids[2:-2]) & set(self.tok.special_tokens.values()))
        self.assertEqual(self.tok.decode(ids[2:-2]), text)

    def test_stream_holds_partial_utf8_and_preserves_markers(self):
        text = "考え🫠е\u0308</think>答え\n<｜end▁of▁sentence｜>"
        ids = self.hf.encode(text, add_special_tokens=False).ids
        detok = Detokenizer(self.tok)
        parts, pending = [], False
        for token in ids:
            parts.append(detok.push(token))
            pending |= detok.pending()
        self.assertTrue(pending)
        self.assertFalse(detok.pending())
        self.assertEqual("".join(parts), self.hf.decode(ids, skip_special_tokens=False))
        self.assertEqual(self.tok.decode(ids), text)


if __name__ == "__main__":
    unittest.main()

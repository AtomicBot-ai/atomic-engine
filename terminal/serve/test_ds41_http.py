"""DS41 R2 through the normal HTTP handler and a resident pipe stub. No socket or GPU."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend, runconfig, server  # noqa: E402
from strata_control import ds41_package  # noqa: E402

ASSETS = Path(os.environ.get("DS41_R2_TOKENIZER", Path(__file__).resolve().parents[2] / "build/ds41-r2/micro-v2/assets")).resolve()
STUB = r"""
import json, sys, struct
replies = iter(json.loads(sys.argv[1]))
print("INFO grammar=1 logit_bias=1 batch_slots=0 bin_tok=1")
print("READY 8192 stop", flush=True)
while True:
    line = sys.stdin.buffer.readline().decode().strip()
    if not line or line == "QUIT":
        break
    if line == "STOP":
        continue
    op, n, temp, ids = line.split()
    assert (op, temp) == ("GEN", "temperature=0")
    if ids.startswith("bin="):
        size = int(ids[4:])
        prompt = struct.unpack(f"<{size}i", sys.stdin.buffer.read(4 * size))
    else:
        prompt = list(map(int, ids.split(",")))
    with open("requests", "a") as out:
        print(json.dumps([int(n), prompt]), file=out)
    tokens = next(replies)[:int(n)]
    for token in tokens:
        print("T", token)
    print("DONE", len(tokens), len(prompt), 1, 1, "stop" if tokens[-1] == 1 else "length", 0, 0, 0, flush=True)
"""


class DS41HTTP(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.cfg = dict(arch="deepseek41", engine_profile="ds41-r2", model_name="DeepSeek-V4.1-Flash-1214",
                        exe=str(self.root / "atomic-engine"), cwd=str(self.root), backend="cuda", gpu=0,
                        tokenizer=str(ASSETS), args=["--model", str(self.root / "model.gguf"),
                                                   "--draft", str(self.root / "draft.gguf"), "--mode", "full"])
        self.addCleanup(frontend.use_family, frontend._FAMILY)

    def test_profile_guard(self):
        tok = SimpleNamespace(pre="deepseek41")
        with mock.patch.object(server, "popen") as start, mock.patch.object(ds41_package, "validate",
                                                                            side_effect=ValueError("damaged")) as check:
            for change in ({"exe": str(self.root / "strata-dsv41")}, {"engine_profile": None},
                           {"args": self.cfg["args"] + ["--serve"]}, {"parallel": 2}, {"sampling": {"temperature": 1}}):
                with self.assertRaises(SystemExit):
                    server.start_model({**self.cfg, **change}, tok)
            check.assert_not_called()
            with self.assertRaisesRegex(SystemExit, "damaged"):
                server.start_model(self.cfg, tok)
            check.assert_called_once_with(Path(self.cfg["exe"]))
            start.assert_not_called()
        with self.assertRaises(ValueError):
            runconfig.apply(self.cfg, {"vram_reserve_mib": 1000})
        config = self.root / "ds41.json"
        config.write_text(json.dumps(self.cfg), encoding="utf-8")
        with mock.patch.object(server, "Server") as bind, mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(server._main(["--config", str(config), "--engine", "strata", "--host", "0.0.0.0"]), 2)
            bind.assert_not_called()

    def post(self, svc, *, key="test", **fields):
        handler = object.__new__(server.make_handler(svc))
        handler.headers = {"Authorization": f"Bearer {key}"}
        handler.path = "/v1/chat/completions"
        handler.held = contextlib.ExitStack()
        handler._watch_client = mock.Mock()
        handler._body = lambda: json.dumps({"messages": [{"role": "user", "content": "Пример </think>"}], **fields})
        handler._json = mock.Mock()
        handler._sse = mock.Mock()
        handler.wfile = io.BytesIO()
        handler._post()
        if handler._json.called:
            handler._sse.assert_not_called()
            return handler._json.call_args.args
        handler._sse.assert_called_once()
        data = handler.wfile.getvalue().decode().splitlines()
        self.assertIn("data: [DONE]", data)
        return 200, [json.loads(x[6:])["choices"][0] for x in data if x.startswith("data: {")]

    def test_r2_settings(self):
        cfg = {**self.cfg, "reasoning_effort": 37}
        self.assertEqual(server.model_settings(cfg)["config_effort"], 37)
        settings = self.root / "shared.json"
        settings.write_text('{"reasoning_effort":"max","top_k":8}', encoding="utf-8")
        warnings = []
        self.assertEqual(server.load_shared_settings(settings, warnings.append, ds41_r2=True),
                         {"reasoning_effort": "max"})
        self.assertIn("top_k", warnings[0])
        for field in ({"reasoning_effort": 101}, {"max_context": 16384}, {"window": 2}):
            with self.assertRaises(ValueError):
                server.model_settings({**cfg, **field})
        with self.assertRaisesRegex(ValueError, "logprobs"):
            server.ds41.check_request({"logprobs": 0})

    @unittest.skipUnless((ASSETS / "tokenizer.json").exists(), "optional official 1214 assets")
    def test_automatic_tool_after_thinking(self):
        tok = server.load_tokenizer(ASSETS, self.cfg)
        engine = server.MockEngine(tok, 'мысль</think><｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'
                                        '<｜DSML｜ parameter name="q" string="true">x</｜DSML｜ parameter>\n'
                                        '</｜DSML｜ invoke>\n</｜DSML｜ calls>', max_context=8192)
        svc = server.Service(engine, tok, server.ChatTemplate(ASSETS / "chat_template.jinja"), self.cfg["model_name"])
        svc.set_shared({"reasoning_effort": "max"})
        status, result = self.post(svc, tools=[{"type": "function", "function": {"name": "lookup"}}])
        self.assertEqual(status, 200, result)
        self.assertIn("Reasoning Effort: 100", tok.decode(engine.last_prompt))
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["reasoning_content"], "мысль")
        self.assertIsNone(choice["message"]["content"])
        self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"q": "x"})

    @unittest.skipUnless((ASSETS / "tokenizer.json").exists(), "optional official 1214 assets")
    def test_resident_chat_and_stream(self):
        tok = server.load_tokenizer(ASSETS, self.cfg)
        replies = [tok.encode("Ответ") + [1], tok.encode("цитата </think> ещё") + [128822] + tok.encode("итог") + [1],
                   tok.encode("только мысль") + [1], [128821] + tok.encode("скрыто") + [128822] + tok.encode("ok") + [1]]

        def spawn(name, cmd, **kwargs):
            self.assertEqual(cmd, [self.cfg["exe"], *self.cfg["args"]])
            self.assertEqual(kwargs["cwd"], str(self.root))
            return subprocess.Popen([sys.executable, "-u", "-c", STUB, json.dumps(replies)], **kwargs)

        with mock.patch.object(ds41_package, "validate"), mock.patch.object(server, "popen", spawn):
            engine, _, defaults, _, groups = server.start_model(self.cfg, tok)
        self.addCleanup(engine.close)
        svc = server.Service(engine, tok, server.ChatTemplate(ASSETS / "chat_template.jinja"),
                             self.cfg["model_name"], sampling_defaults=defaults)
        svc.apply_settings(server.model_settings(self.cfg))
        svc.api_key = "test"
        self.assertFalse(groups or engine.batch or svc.supports_constrained_decoding())
        self.assertEqual((svc.family, svc.call_format, svc.stop_ids), ("deepseek41", "dsml", {1}))
        self.assertEqual(self.post(svc, key="bad")[0], 401)
        for field in ({"temperature": 0.7}, {"logprobs": True}, {"logit_bias": {"1": -10}}, {"n": 2},
                      {"response_format": {"type": "json_object"}}, {"top_p": 0.8}, {"strata_pin": "test"}):
            with self.subTest(field=field):
                self.assertEqual(self.post(svc, stream=True, **field)[0], 400)
        self.assertFalse((self.root / "requests").exists())
        status, result = self.post(svc, chat_template_kwargs={"thinking_mode": "chat"})
        self.assertEqual(status, 200, result)
        self.assertEqual(result["choices"][0]["message"], {"role": "assistant", "content": "Ответ"})
        status, chunks = self.post(svc, stream=True, max_tokens=50, reasoning_effort="max")
        self.assertEqual(status, 200, chunks)
        self.assertEqual(chunks[-1]["finish_reason"], "stop")
        self.assertEqual("".join(c["delta"].get("content", "") for c in chunks), "итог")
        self.assertEqual("".join(c["delta"].get("reasoning_content", "") for c in chunks), "цитата </think> ещё")
        _, short = self.post(svc, max_tokens=1)
        self.assertEqual(short["choices"][0]["finish_reason"], "length")
        self.assertEqual(short["choices"][0]["message"]["content"], "")
        _, reopened = self.post(svc, reasoning_effort="none")
        self.assertEqual(reopened["choices"][0]["message"],
                         {"role": "assistant", "content": "ok", "reasoning_content": "скрыто"})
        chat, think, _, _ = map(json.loads, (self.root / "requests").read_text().splitlines())
        self.assertEqual(chat[0] + len(chat[1]) + 8, 8192)
        self.assertEqual(chat[1], [0, 128803, *tok.encode("Пример </think>"), 128804, 128822])
        self.assertEqual(think[0], 50)
        self.assertEqual(think[1][-2:], [128804, 128821])
        self.assertIn("Reasoning Effort: 100", tok.decode(think[1]))


if __name__ == "__main__":
    unittest.main()

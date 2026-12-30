"""Windows R2 setup and HTTP process boundary. No GPU, network or actual EXE required."""
import contextlib
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup
from serve import ds41_tokenizer, server
from strata_control import ds41_fetch as fetch, ds41_package as package, ds41_setup as r2, retired


class WindowsR2(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.exe = root / "local build" / "atomic-engine-r2.exe"
        self.exe.parent.mkdir()
        image = bytearray(512)
        image[:2] = b"MZ"
        struct.pack_into("<I", image, 60, 128)
        struct.pack_into("<4sHH12xHHH", image, 128, b"PE\0\0", 0x8664, 1, 240, 2, 0x20B)
        self.exe.write_bytes(image)
        self.prior = self.exe.with_name("prior-all.bin")
        self.prior.write_bytes(bytes(61440))
        stack.enter_context(mock.patch.dict(package._FILES, {"libexec/prior-all.bin": (61440, hashlib.sha256(bytes(61440)).hexdigest())}))
        stack.enter_context(mock.patch.object(package, "_WINDOWS_RECORD", root / "marks" / "ds41-r2-windows.json"))
        stack.enter_context(mock.patch.object(sys, "platform", "win32"))
        stack.enter_context(mock.patch.object(r2.platform, "machine", return_value="AMD64"))
        stack.enter_context(mock.patch.dict(os.environ, STRATA_OFFLINE="1", STRATA_NO_ACQUIRE="1"))
        self.info = subprocess.CompletedProcess([], 0, "DS41_R2_WINDOWS 1 B40 VERIFY_SWAP\r\n", "")
        self.card = dict(index=0, arch="89", driver="580.1", vram_gb=24)
        self.args = ["--model", str(root / "model.gguf"), "--draft", str(root / "draft.gguf")]

    def test_prepared_offline_install_and_bat(self):
        root = self.root
        self.args[1] = str(root / retired.ds41_shard("IQ2_XXS", 1))
        (root / "requirements-ds41-r2.txt").write_text("tokenizers==0.22.2\n")
        argv = ["setup.py", "--family", "ds41-r2", "--yes", "--no-start", "--models-dir", str(root),
                "--ds41-package", str(self.exe), "--ds41-model", self.args[1], "--ds41-draft", self.args[3],
                "--ds41-tokenizer", str(root)]
        with mock.patch.object(sys, "argv", argv), mock.patch.multiple(
                setup, WIN=True, ROOT=root, CONTROL=False, _CONTROL_HOME=None, _JSON_ONLY=False, _RUN_CONFIGS=[],
                cuda_lib_dirs=lambda _: [str(root)], gpus=lambda: [self.card], download=mock.DEFAULT,
                pip_install=mock.DEFAULT, feed_models_setup=mock.DEFAULT) as calls, \
                mock.patch.object(subprocess, "run", return_value=self.info) as probe, \
                mock.patch.object(package, "install") as linux, \
                mock.patch.multiple(r2, check_model=mock.DEFAULT, check_draft=mock.DEFAULT, check_libraries=mock.DEFAULT) as checks, \
                mock.patch.object(ds41_tokenizer, "validate_assets"), \
                mock.patch("importlib.metadata.version", return_value="0.22.2"), \
                mock.patch("importlib.util.find_spec", return_value=True), \
                mock.patch.dict(sys.modules, tokenizers=SimpleNamespace(Tokenizer=object)), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(setup.main(), 0)
            cfg = json.loads((root / "strata-ds41-r2.json").read_text())
            self.assertEqual(cfg["args"], self.args)
            self.assertEqual(cfg["exe_sha256"], hashlib.sha256(self.exe.read_bytes()).hexdigest())
            self.assertEqual(cfg["prior"], str(self.prior))
            self.assertEqual(cfg["lib_dirs"], [str(root)])
            r2.check_saved(cfg)
            self.prior.write_bytes(b"x" * 61440)
            with self.assertRaisesRegex(ValueError, "prior-all.bin"):
                r2.check_saved(cfg)
            probe.assert_called_once()
            self.assertEqual(probe.call_args.args[0], [str(self.exe), "--ds41-r2-info"])
            for call in (calls["download"], calls["pip_install"], linux, checks["check_libraries"]):
                call.assert_not_called()
        bat = (root / "run-ds41-r2.bat").read_bytes()
        self.assertIn(b'set "STRATA_NO_ACQUIRE=1"\r\n', bat)
        self.assertIn(b'cd /d "%~dp0" || exit /b 1\r\n', bat)
        self.assertIn(b'"serve\\server.py" --engine strata --config "strata-ds41-r2.json"', bat)
        self.assertNotIn(b"--serve", bat)
        self.assertTrue(bat.endswith(b"exit /b %rc%\r\n"))

    def test_windows_fetch_and_gpu(self):
        a = SimpleNamespace(ds41_package=self.exe, ds41_mode=None, ds41_tokenizer=None, ds41_micro=None,
                            ds41_model=None, ds41_draft=None)
        files = fetch.plan(a, self.root, "https://example.invalid", self.root)
        self.assertEqual(sum(f.weight for f in files), 8)
        self.assertEqual({f.path.name for f in files if not f.weight}, {fetch.MICRO, *fetch.TOKENIZER})
        self.assertEqual(a.ds41_package, self.exe)
        with self.assertRaisesRegex(ValueError, "Offline"):
            fetch.preflight(files, self.root, setup._hash_file)
        a.ds41_package = None
        (self.root / "ds41-r2-bundle-v1").touch()
        with self.assertRaisesRegex(ValueError, "ds41-package"):
            fetch.plan(a, self.root, "", self.root)
        self.assertEqual(r2.choose_gpu([dict(self.card, arch="75")], None, 580), 0)
        for card in (dict(self.card, arch="70"), dict(self.card, driver="579.99")):
            with self.assertRaises(ValueError):
                r2.choose_gpu([card], None, 580)
        with mock.patch.object(sys, "platform", "linux"):
            with self.assertRaisesRegex(ValueError, "12.0"):
                r2.choose_gpu([self.card], None, 580)
            self.assertEqual(r2.choose_gpu([dict(self.card, arch="120")], None, 580), 0)

    def test_reject_legacy_or_wrong_binary(self):
        with mock.patch.object(subprocess, "run", return_value=self.info) as run:
            for path in (None, self.root / fetch.PACKAGE, self.root / "strata-dsv41.exe"):
                with self.assertRaisesRegex(ValueError, "ds41-package"):
                    package.probe_windows(path, [])
            image = self.exe.read_bytes()
            self.exe.write_bytes(image[:132] + b"\x4c\x01" + image[134:])
            with self.assertRaisesRegex(ValueError, "x64"):
                package.probe_windows(self.exe, [])
            run.assert_not_called()
            self.exe.write_bytes(image)
            self.info.stdout += "unrelated build\n"
            with self.assertRaisesRegex(ValueError, "VERIFY_SWAP"):
                package.probe_windows(self.exe, [])
        self.assertTrue(retired.config_reason({"exe": str(self.exe), "arch": "qwen"}))

    def test_shared_cuda_worker(self):
        tok = SimpleNamespace(pre="deepseek41")
        self.args[1] = str(self.root / retired.ds41_shard("IQ1_M", 1))
        for system, name in (("win32", "strata-poly.exe"), ("linux", "strata-poly")):
            with self.subTest(system=system), mock.patch.object(sys, "platform", system), \
                    mock.patch.object(retired, "DS41_POLY_EXE", name), \
                    mock.patch.object(package, "_POLY_RECORD", self.root / "shared.json"):
                exe = self.root / name
                exe.write_bytes(b"shared worker")
                info = subprocess.CompletedProcess([], 0, "DS41_POLY 1 B40 VERIFY_SWAP\n", "")
                quants = subprocess.CompletedProcess([], 0, "IQ2_XXS IQ1_M IQ2_XS Q2_K-Fast\r\n", "")
                with mock.patch.object(subprocess, "run", side_effect=[info, quants]) as run:
                    binding = package.probe_poly(exe, [str(self.root)], "IQ1_M")
                first, second = run.call_args_list
                self.assertEqual(second.args[0], [str(exe), "--ds41-r2-quants"])
                self.assertEqual(second.kwargs, first.kwargs)
                self.assertEqual(second.kwargs["cwd"], str(exe.parent))
                key = "PATH" if system == "win32" else "LD_LIBRARY_PATH"
                self.assertEqual(second.kwargs["env"][key].split(os.pathsep)[0], str(self.root))
                cfg = dict(binding, arch=retired.FAMILY, model_name=retired.DS41_MODEL, engine_profile="ds41-r2",
                           tokenizer=str(self.root), backend="cuda", cuda=13, gpu=0, args=self.args.copy())
                self.assertEqual(r2.choose_gpu([self.card], None, 580, shared=True), 0)
                package.remember_poly(cfg)

                def spawn(command, role, **kw):
                    self.assertEqual(command[:7], [str(exe), "--serve", "--auto", *self.args])
                    self.assertEqual(command.count("--serve"), 1)
                    self.assertNotIn("STRATA_POLY_DS41", kw["env"])
                    self.assertEqual(kw["env"]["STRATA_ROUTE_TAIL_SKIP"], "0")
                    if "--max-context" in cfg["args"]:
                        self.assertEqual(command.count("--max-context"), 1)
                        self.assertEqual(command[command.index("--max-context") + 1], "65536")
                        size = 65536
                    else:
                        self.assertNotIn("--max-context", command)
                        size = 32768
                    stub = f"import sys; print('READY {size} stop', flush=True); sys.stdin.read()"
                    return subprocess.Popen([sys.executable, "-u", "-c", stub], **kw)

                with mock.patch.object(server, "end_leftover_engines"), \
                        mock.patch.object(r2, "check_weights") as weights, \
                        mock.patch.object(server.lifeline, "popen", side_effect=spawn) as launched:
                    edited = dict(cfg, ds41_quant="IQ2_XS", args=self.args.copy())
                    edited["args"][1] = str(self.root / retired.ds41_shard("IQ2_XS", 1))
                    with mock.patch.object(subprocess, "run") as probe, self.assertRaisesRegex(SystemExit, "Run setup again"):
                        server.start_model(edited, tok, lazy=True)
                    probe.assert_not_called()
                    launched.assert_not_called()
                    engine = server.start_model(cfg, tok, lazy=True)[0]
                    try:
                        self.assertEqual(engine.max_context, 0)
                        engine.restart(tries=1)
                        self.assertEqual(engine.max_context, 32768)
                    finally:
                        engine.close()
                    cfg["args"].extend(["--max-context", "65536"])
                    engine = server.start_model(cfg, tok, lazy=True)[0]
                    try:
                        self.assertEqual(engine.max_context, 65536)
                        engine.restart(tries=1)
                        self.assertEqual(engine.max_context, 65536)
                        exe.write_bytes(b"changed")
                        with self.assertRaisesRegex(ValueError, "changed"):
                            engine.restart(tries=1)
                    finally:
                        engine.close()
                    self.assertEqual(launched.call_count, 2)
                    weights.assert_called_with(Path(self.args[1]), Path(self.args[3]), None)

    def test_http_lazy_restart_and_tamper(self):
        for path in self.args[1::2]:
            Path(path).touch()
        head = self.root / "micro.bin"
        head.write_bytes(b"DS41MH01" + bytes(r2.MICRO_SIZE - 8))
        self.args.extend(["--micro", str(head)])
        with mock.patch.object(subprocess, "run", return_value=self.info):
            binding = package.probe_windows(self.exe, [])
        cfg = dict(binding, arch=retired.FAMILY, model_name=retired.DS41_MODEL, engine_profile="ds41-r2",
                   tokenizer=str(self.root), backend="cuda", cuda=13, gpu=0, args=self.args.copy())
        tok = SimpleNamespace(pre="deepseek41")
        with self.assertRaisesRegex(SystemExit, "not approved"):
            server.start_model(cfg, tok, lazy=True)
        package.remember_windows(cfg)
        self.assertFalse(retired.is_ds41_r2(dict(cfg, args=[*cfg["args"], "--max-context", "32768"])))
        children = []

        def spawn(command, role, **kw):
            self.assertEqual(role, "engine")
            self.assertEqual(command[:4], [str(self.exe), *self.args[:2], "--serve"])
            self.assertEqual(command.count("--serve"), 1)
            self.assertNotIn("--micro", command)
            env = kw["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            for k, v in dict(MICRO_HEAD=str(head), MICRO_CAP="40", MICRO_PHASE="both",
                             PRELOAD_PROFILE=str(self.prior), DSPARK=self.args[3], VERIFY_SWAP="1",
                             VERIFY_SWAP_EVERY="32", VERIFY_SWAP_MAX="16", VERIFY_SWAP_TOTAL="256").items():
                self.assertEqual(env["STRATA_POLY_DS41_" + k], v)
            stub = "import sys; print('READY 8192 stop', flush=True); sys.exit(sys.stdin.read().splitlines() != ['STOP','QUIT'])"
            children.append(subprocess.Popen([sys.executable, "-u", "-c", stub], **kw))
            return children[-1]

        with mock.patch.object(r2, "MICRO_SHA", hashlib.sha256(head.read_bytes()).hexdigest()), \
                mock.patch.object(server, "end_leftover_engines") as cleanup, mock.patch.object(server.lifeline, "popen", side_effect=spawn):
            engine = server.start_model(cfg, tok, lazy=True)[0]
            self.assertFalse(children)
            try:
                engine.restart(tries=1)
                engine.restart(tries=1)
            finally:
                engine.close()
            self.assertEqual([p.returncode for p in children], [0, 0])
            cleanup.side_effect = lambda _: self.exe.write_bytes(self.exe.read_bytes()[:-1] + b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                engine.restart(tries=1)
            cfg["exe_sha256"] = hashlib.sha256(self.exe.read_bytes()).hexdigest()
            with self.assertRaisesRegex(SystemExit, "not approved"):
                server.start_model(cfg, tok)
            self.assertEqual(len(children), 2)


if __name__ == "__main__":
    unittest.main()

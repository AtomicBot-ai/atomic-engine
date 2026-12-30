"""Only the explicit DS41 R2 setup and saved-start path. No GPU, pip or network."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup
from serve import ds41_tokenizer
from strata_control import ds41_fetch as fetch, ds41_package, ds41_setup as r2, retired


def gguf(index=0, expert=16):
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    if index:
        name = "per_layer_token_embd.weight" if index == 2 else f"blk.{index}.ffn_exps.weight"
        data = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
                + string(name) + struct.pack("<IQIQ", 1, 256, 20 if index == 2 else expert, 0))
        return data + bytes(-len(data) % 32 + 144)
    data = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 3)
            + string("general.architecture") + struct.pack("<I", 8) + string("dflash")
            + string("dflash.block_size") + struct.pack("<II", 4, 5)
            + string("dflash.target_layers") + struct.pack("<IIQIII", 9, 4, 3, 37, 38, 39)
            + string("ffn_exps.weight") + struct.pack("<IQIQ", 1, 32, 39, 0))
    return data + bytes(-len(data) % 32 + 17)


class DS41Pins(unittest.TestCase):
    def test_download_plans_match_published_pins(self):
        manifest = json.loads((ROOT.parent / "docs/ds41-r2-weights.json").read_text())
        self.assertEqual(manifest["repo"], fetch.REPO)
        self.assertEqual(set(retired.DS41_QUANTS), {"IQ2_XXS", *manifest["variants"]})
        for quant in retired.DS41_QUANTS:
            with self.subTest(quant=quant):
                pack = manifest if quant == "IQ2_XXS" else manifest["variants"][quant]
                a = SimpleNamespace(ds41_quant=quant, ds41_model=None, ds41_draft=None, ds41_tokenizer=None,
                                    ds41_package=None, ds41_micro=None, ds41_mode="b40")
                files = fetch.plan(a, ROOT, "https://example.invalid", ROOT, shared=True)
                shards = [f for f in files if f.path.parent == ROOT / quant]
                self.assertEqual(len(shards), 7)
                self.assertEqual(a.ds41_model, shards[0].path)
                self.assertEqual(r2.select_quant(None, a.ds41_model, shared=True), quant)
                self.assertEqual([[f.path.relative_to(ROOT).as_posix(), f.size, f.sha] for f in shards], pack["base"])
                prefix = f'https://example.invalid/{fetch.REPO}/resolve/{pack["revision"]}/'
                self.assertEqual([f.url for f in shards], [prefix + row[0] for row in pack["base"]])


class DS41Setup(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.model = root / retired.ds41_shard("IQ2_XXS", 1)
        self.draft = root / "DSpark.gguf"
        for i in range(1, 8):
            (root / retired.ds41_shard("IQ2_XXS", i)).write_bytes(gguf(i))
        self.draft.write_bytes(gguf())
        packs = {}
        for quant, code, kind in (("IQ2_XXS", 16, "IQ2_XXS"), ("Q2_K-Fast", 10, "Q2_K")):
            shards = [gguf(i, code) for i in range(1, 8)]
            types = {f"blk.{i}.ffn_exps.weight": kind for i in range(1, 8) if i != 2}
            types["per_layer_token_embd.weight"] = "IQ4_NL"
            packs[quant] = r2.ModelPack(r2.PACKS[quant].revision, r2.types_sha256(types),
                                       tuple((len(b), hashlib.sha256(b).hexdigest()) for b in shards))
        stack.enter_context(mock.patch.multiple(r2, PACKS={**r2.PACKS, **packs}, DRAFT_SIZE=len(gguf())))

    def test_download_and_cached_install(self):
        root = self.root
        models = root / "weights"
        target = models / "ds41-r2"
        card = dict(index=0, arch="120", driver="580.1", vram_gb=32)
        argv = ["setup.py", "--family", "ds41-r2", "--yes", "--no-start", "--models-dir", str(models),
                "--data-dir", str(root / "other")]
        data = {retired.ds41_shard("IQ2_XXS", i): gguf(i) for i in range(1, 8)}
        data.update({fetch.DRAFT: gguf(), fetch.MICRO: b"micro",
                     "tokenizer.json": b"tokens", "chat_template.jinja": b"template"})

        def sha(name):
            return hashlib.sha256(data[name]).hexdigest()

        def download(url, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data[path.name])

        eng = root / "terminal" / setup.ENGINE_POLY_DIR
        eng.mkdir(parents=True)
        (eng / setup.POLY_EXE).write_bytes(b"worker")
        probe = subprocess.CompletedProcess([], 0, "DS41_POLY 1 B40 VERIFY_SWAP\n", "")
        quants = subprocess.CompletedProcess([], 0, "IQ2_XXS IQ1_M IQ2_XS Q2_K-Fast\n", "")
        with mock.patch.object(sys, "argv", argv), mock.patch.object(r2, "check_platform"), \
                mock.patch.multiple(setup, ROOT=root / "terminal", _JSON_ONLY=False, _RUN_CONFIGS=[], CONTROL=False,
                                    home=lambda: root, gpus=lambda: [card], cuda_lib_dirs=lambda _: [],
                                    ds41_dependencies=mock.DEFAULT, feed_models_setup=mock.DEFAULT), \
                mock.patch.object(setup, "download", side_effect=download) as dl, \
                mock.patch.object(ds41_package, "_POLY_RECORD", root / "marks" / "poly.json"), \
                mock.patch.object(subprocess, "run", side_effect=[probe, probe, probe, quants]) as run, \
                mock.patch.object(setup, "get_poly_prebuilt"), mock.patch.object(setup, "get_llama_cpp"), \
                mock.patch.object(setup, "build_engine_poly", return_value=eng), \
                mock.patch.object(ds41_tokenizer, "_PINS", {k: sha(k) for k in fetch.TOKENIZER}), \
                mock.patch.multiple(fetch, TOKENIZER={k: len(data[k]) for k in fetch.TOKENIZER},
                                    DRAFT_SHA=sha(fetch.DRAFT)), \
                mock.patch.multiple(r2, MICRO_SIZE=5, MICRO_SHA=sha(fetch.MICRO), check_libraries=mock.DEFAULT), \
                mock.patch.object(fetch, "offline", side_effect=[False, False, True, False, False]), \
                mock.patch.dict(setup.os.environ, STRATA_ALLOW_UNPINNED="0"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(setup.main(), 0)
            cfg = json.loads((root / "strata-ds41-r2.json").read_text())
            self.assertEqual(cfg["args"], ["--model", str(target / "IQ2_XXS" / self.model.name),
                                           "--draft", str(target / fetch.DRAFT), "--micro", str(target / fetch.MICRO)])
            self.assertEqual(dl.call_count, 11)
            self.assertEqual(cfg["exe"], str(eng / setup.POLY_EXE))
            self.assertEqual(cfg["engine_platform"], retired.DS41_POLY)
            self.assertIsNone(setup.choices_from_config(root / "strata-ds41-r2.json")["context"])
            r2.check_saved(cfg)
            self.assertEqual([c.args[0] for c in dl.call_args_list if c.args[1].name == fetch.MICRO],
                             [f"{setup.hf_endpoint()}/{fetch.REPO}/resolve/{fetch.MICRO_REVISION}/MICRO/{fetch.MICRO}"])
            self.assertEqual(set(data), {c.args[1].name for c in dl.call_args_list})
            dl.reset_mock()
            argv.extend(["--max-context", "65536"])
            self.assertEqual(setup.main(), 0)
            saved = root / "strata-ds41-r2.json"
            manual = json.loads(saved.read_text())
            self.assertEqual(manual["args"], [*cfg["args"], "--max-context", "65536"])
            self.assertEqual(setup.choices_from_config(saved)["context"], 65536)
            r2.check_saved(manual)
            dl.assert_not_called()
            self.assertNotIn("ds41_quant", manual)
            self.assertEqual([c.args[0][-1] for c in run.call_args_list], ["--ds41-r2-info"] * 2)
            self.assertNotIn("ds41_quant", json.loads(ds41_package._POLY_RECORD.read_text()))
            quant = "Q2_K-Fast"
            edited = dict(manual, ds41_quant=quant, args=manual["args"].copy())
            edited["args"][1] = str(target / quant / retired.ds41_shard(quant, 1))
            with self.assertRaisesRegex(ValueError, "Run setup again"):
                r2.check_saved(edited)
            argv.extend(["--ds41-quant", quant])
            data.update({retired.ds41_shard(quant, i): gguf(i, 10) for i in range(1, 8)})
            self.assertEqual(setup.main(), 0)
            updated = json.loads(saved.read_text())
            self.assertEqual(updated["ds41_quant"], quant)
            self.assertEqual(setup.choices_from_config(saved)["ds41_quant"], quant)
            self.assertEqual(updated["args"][1], str(target / quant / retired.ds41_shard(quant, 1)))
            self.assertEqual(updated["args"][2:], manual["args"][2:])
            self.assertEqual(dl.call_count, 7)
            self.assertTrue(Path(manual["args"][1]).is_file())
            r2.check_saved(updated)
            self.assertFalse(retired.is_ds41_r2(dict(updated, ds41_quant="IQ1_M")))
            setup.get_poly_prebuilt.assert_called_once_with(card)
            self.assertEqual(setup.build_engine_poly.call_args_list, [
                mock.call(card, True, setup.get_llama_cpp.return_value, toolkit=13),
                mock.call(card, True, setup.get_llama_cpp.return_value, toolkit=13, force_build=True)])
            self.assertEqual([c.args[0][-1] for c in run.call_args_list[2:]], ["--ds41-r2-info", "--ds41-r2-quants"])
            setup.feed_models_setup.assert_not_called()

    def test_explicit_old_worker_rejected_before_fetch(self):
        exe = self.root / setup.POLY_EXE
        exe.write_bytes(b"old worker")
        argv = ["setup.py", "--family", "ds41-r2", "--yes", "--no-start", "--models-dir", str(self.root),
                "--ds41-package", str(exe), "--ds41-quant", "IQ2_XS"]
        card = dict(index=0, arch="89", driver="580.1", vram_gb=24)
        info = subprocess.CompletedProcess([], 0, "DS41_POLY 1 B40 VERIFY_SWAP\n", "")
        old = subprocess.CompletedProcess([], 1, "", "unknown option")
        with mock.patch.object(sys, "argv", argv), mock.patch.object(r2, "check_platform"), \
                mock.patch.multiple(setup, home=lambda: self.root, CONTROL=False, _JSON_ONLY=False,
                                    gpus=lambda: [card], cuda_lib_dirs=lambda _: [], download=mock.DEFAULT,
                                    get_poly_prebuilt=mock.DEFAULT, build_engine_poly=mock.DEFAULT,
                                    get_llama_cpp=mock.DEFAULT) as calls, \
                mock.patch.object(fetch, "preflight", side_effect=lambda files, *_: files), \
                mock.patch.object(setup, "fail", side_effect=ValueError) as fail, \
                mock.patch.object(subprocess, "run", side_effect=[info, old]) as run, \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            setup.main()
        self.assertRegex(fail.call_args.args[0], "IQ2_XS.*Rebuild")
        self.assertEqual(run.call_args.args[0], [str(exe), "--ds41-r2-quants"])
        for call in calls.values():
            call.assert_not_called()
        self.assertFalse((self.root / "strata-ds41-r2.json").exists())

    def test_offline_worker_requires_explicit_quant_support(self):
        eng = self.root / setup.ENGINE_POLY_DIR
        eng.mkdir()
        exe = eng / setup.POLY_EXE
        exe.write_bytes(b"worker")
        a = SimpleNamespace(ds41_package=None, ds41_quant="IQ2_XS", yes=True)
        info = subprocess.CompletedProcess([], 0, "DS41_POLY 1 B40 VERIFY_SWAP\n", "")
        with mock.patch.object(fetch, "offline", return_value=True), \
                mock.patch.multiple(setup, ROOT=self.root, cuda_lib_dirs=lambda _: [], get_llama_cpp=mock.DEFAULT,
                                    get_poly_prebuilt=mock.DEFAULT, build_engine_poly=mock.DEFAULT) as calls:
            for output in ("IQ2_XXS IQ1_M", "IQ2_XS\nwarning", "unsupported IQ2_XS", ""):
                reply = subprocess.CompletedProcess([], 0, output, "")
                with self.subTest(output=output), mock.patch.object(subprocess, "run", side_effect=[info, reply]), \
                        self.assertRaisesRegex(ValueError, "IQ2_XS.*Rebuild"):
                    setup.ds41_shared_worker(a, {})
            reply = subprocess.CompletedProcess([], 0, "IQ2_XXS IQ1_M IQ2_XS Q2_K-Fast\n", "")
            with mock.patch.object(subprocess, "run", side_effect=[info, reply]):
                binding = setup.ds41_shared_worker(a, {})
            self.assertEqual(binding["exe"], str(exe))
            self.assertEqual(binding["ds41_quant"], "IQ2_XS")
            for call in calls.values():
                call.assert_not_called()

    def test_select_local_quant_and_reject_mixed_shards(self):
        quant = "Q2_K-Fast"
        for i in range(1, 8):
            (self.root / retired.ds41_shard(quant, i)).write_bytes(gguf(i, 10))
        model = self.root / retired.ds41_shard(quant, 1)
        a = SimpleNamespace(ds41_model=model, ds41_draft=self.draft, ds41_mode="auto", ds41_package=None,
                            ds41_tokenizer=self.root, ds41_micro=None, ds41_quant=None)
        self.assertEqual(fetch.plan(a, self.root, "", self.root, shared=True), [])
        self.assertEqual(a.ds41_quant, quant)
        a.ds41_quant = "IQ1_M"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            fetch.plan(a, self.root, "", self.root, shared=True)
        with self.assertRaisesRegex(ValueError, "Standalone"):
            r2.select_quant(None, model, shared=False)
        with self.assertRaisesRegex(ValueError, "first"):
            r2.select_quant(None, self.root / retired.ds41_shard(quant, 2), shared=True)
        (self.root / retired.ds41_shard(quant, 7)).write_bytes(gguf(7))
        with self.assertRaisesRegex(ValueError, "tensor layout"):
            r2.check_model(model)

    def test_context_rejected_before_download(self):
        for package, size, error in ((setup.POLY_EXE, "15", "16..1048576"),
                                     (setup.POLY_EXE, "1048577", "16..1048576"),
                                     (fetch.PACKAGE, "32768", "8192"),
                                     ("atomic-engine-r2.exe", "32768", "8192")):
            argv = ["setup.py", "--family", "ds41-r2", "--ds41-package", package, "--context", size]
            with self.subTest(package=package, size=size), mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(setup, "CONTROL", False), mock.patch.object(r2, "check_platform") as check, \
                    mock.patch.object(setup, "fail", side_effect=ValueError) as fail, self.assertRaises(ValueError):
                setup.main()
            self.assertIn(error, fail.call_args.args[0])
            check.assert_not_called()

    def test_context_command_contract(self):
        args = ["--model", str(self.model), "--draft", str(self.draft), "--micro", str(self.root / "head"),
                "--mode", "b40", "--no-dynamic-cache", "--expert-threads", "64"]
        for size in ("16", "1048576"):
            command = [*args, "--max-context", size]
            self.assertIsNone(retired.ds41_options(command))
            self.assertEqual(retired.ds41_context(command, shared=True), int(size))
        for suffix in (["--max-context"], ["--max-context", "16", "--max-context", "16"], ["--auto"],
                       ["--max-context=16"], ["--serve"], ["--mode", "b35"], ["--expert-threads", "65"],
                       *(["--max-context", s] for s in ("0", "15", "1048577", "0016", "+16", "16x", "16 ", "1_6", "１６", 16))):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                r2.poly_args(args[:4] + suffix, {})

    def test_local_bundle_and_partial_paths(self):
        root = self.root
        local = dict(ds41_model=self.model, ds41_draft=self.draft, ds41_tokenizer=root, ds41_package=root / "local.tar")

        def plan(**options):
            a = SimpleNamespace(**{"ds41_micro": None, "ds41_mode": None, **local, **options})
            items = fetch.plan(a, root / "downloads", "https://huggingface.co", root)
            return a, [i.path.name for i in items]

        a, files = plan()
        self.assertEqual(files, [])
        self.assertIsNone(a.ds41_micro)
        for mode in ("b35", "b40"):
            self.assertEqual(plan(ds41_mode=mode)[1], [fetch.MICRO])
        self.assertEqual(plan(ds41_draft=None, ds41_mode="full")[1], [fetch.DRAFT])
        self.assertEqual(plan(ds41_model=None)[1], [fetch.MICRO, *(retired.ds41_shard("IQ2_XXS", i) for i in range(1, 8))])
        (root / "ds41-r2-bundle-v1").touch()
        (root / fetch.MICRO).write_bytes(b"micro")
        with mock.patch.multiple(r2, MICRO_SIZE=5, MICRO_SHA=hashlib.sha256(b"micro").hexdigest()):
            a, files = plan(ds41_package=None, ds41_tokenizer=None)
            self.assertEqual(files, [])
            self.assertEqual((a.ds41_package, a.ds41_tokenizer, a.ds41_micro),
                             (root / fetch.PACKAGE, root / "tokenizer", root / fetch.MICRO))
            self.assertIsNone(plan()[0].ds41_micro)

    def test_download_guards(self):
        item = fetch.File("https://example.invalid/shard", self.root / "x.gguf", 3, hashlib.sha256(b"abc").hexdigest())
        with mock.patch.dict(setup.os.environ, STRATA_OFFLINE="1"):
            with self.assertRaisesRegex(ValueError, "Offline"):
                fetch.preflight([item], self.root, setup._hash_file)
        with mock.patch.object(fetch, "offline", return_value=False), \
                mock.patch.dict(setup.os.environ, STRATA_ALLOW_UNPINNED="0"), \
                mock.patch.object(fetch.shutil, "disk_usage", return_value=SimpleNamespace(free=2)):
            with self.assertRaisesRegex(ValueError, "disk space"):
                fetch.preflight([item], self.root, setup._hash_file)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fetch.fetch([item], lambda url, dest: dest.write_bytes(b"bad"), setup._hash_file)
        (self.root / "x.gguf.done").write_text("sha256 " + item.sha)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fetch.preflight([item], self.root, setup._hash_file)
        self.assertEqual(item.path.read_bytes(), b"bad")

    def test_noninteractive_requires_consent_before_transfer(self):
        argv = ["setup.py", "--family", "ds41-r2", "--data-dir", str(self.root)]
        card = dict(index=0, arch="120", driver="580.1", vram_gb=32)
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "stdin", io.StringIO()), \
                mock.patch.multiple(setup, ROOT=self.root / "terminal", CONTROL=False, gpus=lambda: [card],
                                    _JSON_ONLY=False, download=mock.DEFAULT) as mocks, mock.patch.object(r2, "check_platform"), \
                mock.patch.object(fetch, "offline", return_value=False), \
                mock.patch.dict(setup.os.environ, STRATA_ALLOW_UNPINNED="0"), \
                mock.patch.object(fetch.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)), \
                contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            setup.main()
        mocks["download"].assert_not_called()
        self.assertIn("--yes", out.getvalue())
        self.assertIn(str(self.root / "models/ds41-r2"), out.getvalue())

    def test_install_discover_and_start(self):
        root = self.root
        exe = root / "engine-ds41-r2/atomic-engine"
        config = root / "strata-ds41-r2.json"
        argv = ["setup.py", "--family", "ds41-r2", "--yes", "--no-start", "--json",
                "--ds41-package", str(root / "r2.tar.gz"), "--ds41-model", str(self.model),
                "--ds41-draft", str(self.draft), "--ds41-tokenizer", str(root),
                "--ds41-mode", "auto", "--ds41-no-dynamic-cache"]
        card = dict(index=1, arch="120", driver="580.1", vram_gb=32)
        stream = io.StringIO()
        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(sys, "argv", argv), \
                mock.patch.multiple(setup, _JSONL=[stream], _JSON_ONLY=False, _RUN_CONFIGS=[], CONTROL=False,
                                    home=lambda: root, gpus=lambda: [card], cuda_lib_dirs=lambda _: [],
                                    move_over_old_layout=lambda: None, data_folder_in_place=lambda: (root, []),
                                    engine_update_note=lambda: None, ds41_dependencies=mock.DEFAULT,
                                    feed_models_setup=mock.DEFAULT, pip_install=mock.DEFAULT), \
                mock.patch.object(ds41_package, "install", return_value=exe) as install, \
                mock.patch.object(ds41_package, "validate") as validate, \
                mock.patch.object(ds41_tokenizer, "validate_assets") as assets, \
                mock.patch.object(r2, "check_platform"), mock.patch.object(r2, "check_libraries"), \
                mock.patch.object(setup.subprocess, "call", return_value=0) as launch, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(setup.main(), 0)
            setup.event("done", exit_code=0, run_config=str(setup._RUN_CONFIGS[-1]))
            self.assertEqual(json.loads(stream.getvalue())["run_config"], str(config))
            launch.assert_not_called()
            install.assert_called_once_with(root / "r2.tar.gz", exe.parent)
            assets.assert_called_once_with(root)
            cfg = json.loads(config.read_text())
            self.assertTrue(retired.is_ds41_r2(cfg))
            self.assertEqual(cfg["args"], ["--model", str(self.model), "--draft", str(self.draft),
                                           "--mode", "auto", "--no-dynamic-cache"])
            self.assertEqual(setup.choices_from_config(config)["family"], "ds41-r2")
            self.assertEqual(setup.choices_from_config(config)["context"], 8192)
            self.assertFalse(retired.is_ds41_r2(dict(cfg, args=[*cfg["args"], "--max-context", "8192"])))
            legacy = root / "strata-old.json"
            legacy.write_text(json.dumps(dict(cfg, exe=str(root / "strata-dsv41"))))
            self.assertEqual(setup.installed_configs(), [config])
            self.assertEqual(setup.retired_configs(), [legacy])
            self.assertFalse(setup.calibration_targets([config], None, None))
            sys.argv = ["setup.py", "--yes", "--port", "8888"]
            self.assertEqual(setup.main(), 0)
            validate.assert_called_once_with(exe)
            self.assertEqual(launch.call_args.args[0][-4:], ["--config", str(config), "--port", "8888"])
            self.assertEqual(launch.call_args.kwargs["env"][setup.acquisition.ENV], "1")
            setup.pip_install.assert_not_called()
            setup.feed_models_setup.assert_not_called()

    def test_wrong_shard_draft_and_micro(self):
        shard = self.root / retired.ds41_shard("IQ2_XXS", 6)
        shard.unlink()
        with self.assertRaisesRegex(ValueError, "6/7"):
            r2.check_weights(self.model, self.draft, None)
        shard.write_bytes(gguf(6))
        self.draft.write_bytes(gguf().replace(b"dflash", b"xxxxxx"))
        with self.assertRaisesRegex(ValueError, "DSpark"):
            r2.check_weights(self.model, self.draft, None)
        self.draft.write_bytes(gguf())
        micro = self.root / "micro.bin"
        micro.write_bytes(bytes(583356))
        with self.assertRaisesRegex(ValueError, "B40"):
            r2.check_weights(self.model, self.draft, micro)

    def test_only_install_acquires_missing_tokenizers(self):
        with mock.patch("importlib.metadata.version", side_effect=["0.21.0", "0.22.2", "0.22.2"]), \
                mock.patch("importlib.util.find_spec", return_value=True), \
                mock.patch.dict(sys.modules, tokenizers=mock.Mock()), \
                mock.patch.object(setup.acquisition, "is_forbidden", return_value=False), \
                mock.patch.dict(setup.os.environ, STRATA_OFFLINE="0"), mock.patch.object(setup, "pip_install") as pip:
            setup.ds41_dependencies(install=True)
            self.assertEqual(pip.call_args.args[0], setup.runtime_packages() + ["tokenizers==0.22.2"])
            setup.ds41_dependencies(install=False)
            pip.assert_called_once()

    def test_profile_marker_alone_never_revives_retired_configs(self):
        cfg = dict(arch="deepseek41", engine_profile="ds41-r2", exe=str(self.root / "atomic-engine"),
                   cwd=str(self.root), tokenizer=str(self.root), model_name="DeepSeek-V4.1-Flash-1214",
                   args=["--model", str(self.model), "--draft", str(self.draft)])
        for change in (dict(engine_profile=None), dict(arch="other"), dict(model_name="DeepSeek"),
                       dict(exe=str(self.root / "strata-poly")), dict(args=cfg["args"] + ["--serve"]),
                       dict(args=cfg["args"] + ["--mode", "b40"]), dict(tokenizer="relative")):
            self.assertFalse(retired.is_ds41_r2({**cfg, **change}))
            self.assertIsNotNone(retired.config_reason({**cfg, **change}))


if __name__ == "__main__":
    unittest.main()

"""Qwen4 Poly uses the same pinned weights and a separate runtime configuration."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup


class Qwen4Poly(unittest.TestCase):
    def test_saved_configs_keep_their_family_and_canonical_size(self):
        with TemporaryDirectory() as tmp:
            for family in ("qwen4", "qwen4-poly", *setup.QWEN4_FAMILIES):
                catalog = setup.FAMILIES.get(family) or setup.QWEN4_FAMILIES[family]
                for model in setup.family_models(family):
                    with self.subTest(family=family, model=model):
                        path = Path(tmp) / f"strata-{catalog['tag']}{model.lower()}.json"
                        path.write_text('{"args": []}', encoding="utf-8")
                        saved = setup.choices_from_config(path)
                        self.assertEqual((saved["family"], saved["model"]), (family, model))

    def test_catalog(self):
        original = setup.FAMILIES["qwen4"]
        poly = setup.FAMILIES["qwen4-poly"]
        self.assertEqual(poly["engine"], "poly")
        self.assertNotEqual(original.get("engine"), "poly")
        self.assertNotEqual(original["tag"], poly["tag"])
        self.assertEqual(poly["hf"], original["hf"])
        self.assertEqual(set(poly["models"]), set(setup.family_models("qwen4")))
        files = []
        for name in poly["models"]:
            for i in range(1, setup.model_shards(poly, name) + 1):
                file = setup.model_file(poly, name, i)
                self.assertEqual(file, setup.model_file(original, name, i))
                files.append(file)
        self.assertCountEqual(files, setup.QWEN4_FILES)

    def test_auto_leaves_draft_selection_to_worker(self):
        choice = setup.qwen4_poly_draft(True, None, cuda=True)
        self.assertIsNone(choice)
        args = setup.qwen4_poly_args(choice, "auto")
        self.assertEqual(args, ["--kv", "fp16", "--lookup", "0", "--ple-io", "auto"])

    def test_cuda_leaves_archive_choice_to_worker(self):
        for mtp in (None, True, False):
            args = setup.qwen4_poly_args(mtp, "auto", cuda=True)
            self.assertNotIn("--kv", args)
            self.assertEqual("--qwen4-mtp" in args, mtp is True)
            self.assertNotIn("--lookup", args)
            self.assertNotIn("--draft-vocab", args)
            if mtp is False:
                self.assertEqual(args[args.index("--window") + 1], "1")
            else:
                self.assertNotIn("--window", args)

    def test_manual_and_saved_choices(self):
        self.assertIs(setup.qwen4_poly_draft(False, None, cuda=True), False)
        self.assertIs(setup.qwen4_poly_draft(False, "off", cuda=True), False)
        self.assertIs(setup.qwen4_poly_draft(True, "on", cuda=True), True)
        self.assertIs(setup.qwen4_poly_draft(True, None, cuda=False), False)

    def test_nvfp4_config(self):
        self.assertEqual(setup.POLY_KV["nvfp4"], ("qwen4-poly",))
        with TemporaryDirectory() as tmp:
            for tag in ("qwen4-poly", "qwen4"):
                path = Path(tmp) / f"strata-{tag}-ad-iq2_xs.json"
                for name in ("fp4", "nvfp4"):
                    path.write_text(json.dumps({"args": ["--kv", name]}), encoding="utf-8")
                    choices = setup.choices_from_config(path)
                    self.assertEqual(choices["family"], tag)
                    self.assertEqual(choices["kv"], "nvfp4" if tag == "qwen4-poly" else None)
                    if tag == "qwen4-poly":
                        self.assertEqual(choices["model"], "AD-IQ2_XS")
                        self.assertEqual(setup.poly_saved_kv([path]), "nvfp4")

    def test_nvfp4_worker(self):
        with patch.object(setup, "warn") as warn:
            for arch, cuda, draft in [("75", True, None), ("120", False, False),
                                      ("gfx1201", False, None), ("89", True, True), (None, True, None)]:
                self.assertEqual(setup.qwen4_poly_cache("nvfp4", draft, {"arch": arch}, cuda), (None, draft))
            self.assertEqual(warn.call_count, 5)
            self.assertFalse(setup.poly_kv_card("nvfp4", {"arch": "89"}, True))
            for arch in ("80", "120"):
                kv, draft = setup.qwen4_poly_cache("nvfp4", None, {"arch": arch}, True)
                self.assertEqual((kv, draft), ("nvfp4", False))
                args = setup.qwen4_poly_args(draft, "mmap", cuda=True, kv=kv)
                self.assertIn("--no-basinkv", args)
                self.assertEqual(setup.flag_value(args, "--window"), "1")
                self.assertNotIn("--qwen4-mtp", args)
            self.assertEqual(setup.qwen4_poly_cache(None, None, {}, True), (None, None))

    def test_fast_setup(self):
        for backend in ("cuda", "metal"):
            for mtp in (None, "off"):
                a = Namespace(family=None, backend=None, model="AD-IQ3_S", context=12345,
                              host=None, mtp=mtp, **{f"qwen4_{backend}_fast": True})
                setup.qwen4_fast_setup(ArgumentParser(), a, backend)
                self.assertEqual((a.family, a.mtp, a.host), ("qwen4-poly", mtp or "on", "127.0.0.1"))
                self.assertEqual((a.model, a.context), ("AD-IQ3_S", 12345))
                self.assertEqual(a.backend, "cuda" if backend == "cuda" else None)

    def test_fast_setup_is_opt_in(self):
        a = Namespace(family="qwen4", mtp=None)
        setup.qwen4_fast_setup(ArgumentParser(), a, "cuda")
        self.assertEqual(vars(a), {"family": "qwen4", "mtp": None})

    def test_embedded_only(self):
        for mode in ("auto", "mmap", "ram"):
            for mtp in (False, True):
                args = setup.qwen4_poly_args(mtp, mode)
                self.assertEqual("--qwen4-mtp" in args, mtp)
                self.assertNotIn("--draft-model", args)
                self.assertEqual(args[args.index("--window")+1], "2" if mtp else "1")
                self.assertEqual(args[args.index("--lookup")+1], "0")
                self.assertEqual(args[args.index("--ple-io")+1], mode)


if __name__ == "__main__":
    unittest.main()

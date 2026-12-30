"""Contract checks without a toolkit, GPU, release credentials or model."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import atomic_release as release


# Representative nvcc registration names. The compiler hash varies by build.
CUDA_ENTRIES = (
    b"_ZN6strata4poly43_GLOBAL__N__d13b15d1_10_kernels_cu_34a0089e17attn_score_kernelILb0E",
    b"_ZN6strata4poly50_GLOBAL__N__aac2ce76_17_qwen4_gr_fused_cu_9246ef9f23q4_gr_fused_down_kernelILi14E",
    b"_ZN6strata4poly48_GLOBAL__N__5a8c4884_15_qwen4_qsa_tc_cu_9b37efd920attn_chunk_v2_kernelILi0E",
    b"_ZN45_GLOBAL__N__c32a7c05_12_nemochonk_cu_7919520b10index_normILi128E",
    b"_ZN45_GLOBAL__N__c32a7c05_12_nemochonk_cu_7919520b10nano_mx_tcILi4096E",
    b"DS41_POLY 1 B40 VERIFY_SWAP",
    b"_ZN6strata4poly12_GLOBAL__N_114r2_swiglu_rows",
)


class AtomicReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "dist"
        self.src = self.root / "component"
        self.src.mkdir()
        self.revision = "a" * 40
        self.version = release.project_version(release.engine.REPO / "engine")

    def component(self, target, entries=CUDA_ENTRIES):
        platform, variant = target.rsplit("-", 1)
        files = []
        for name in release.programs(target):
            path = self.src / name
            if platform.startswith("windows"):
                header = bytearray(80)
                header[:2] = b"MZ"
                header[60] = 64
                header[64:70] = bytes.fromhex("504500006486")
            else:
                header = bytearray(64)
                header[:6] = b"\x7fELF\x02\x01"
                header[18] = 62
            if name.startswith("strata-poly") and variant == "cuda13":
                header.extend(b"\0".join(entries) + b"\0")
            path.write_bytes(header)
            path.chmod(0o755)
            files.append(
                {
                    "path": name,
                    "bytes": len(header),
                    "sha256": release.engine.sha256(path),
                }
            )
        profile = self.src / "data" / "expert-profile-ds4.bin"
        profile.parent.mkdir()
        profile.write_bytes(bytes(40 * 384 * 4))
        files.append({"path": "data/" + profile.name, "bytes": profile.stat().st_size,
                      "sha256": release.engine.sha256(profile)})
        release.write_json(
            self.src / "engine-component.json",
            {
                "schema_version": 2,
                "id": "strata-engine",
                "name": "strata-engine",
                "version": self.version,
                "platform": platform,
                "backend": "cuda",
                "variant": variant,
                "archs": ["sm_86"],
                "min_driver": {},
                "build_id": self.revision,
                "entrypoint": files[0]["path"],
                "files": files,
                "signature": None,
            },
        )

    def test_roundtrip_rehash_and_detect_tampering(self):
        target = ("windows" if os.name == "nt" else "linux") + "-x86_64-cuda13"
        self.component(target)
        path = self.src / release.programs(target)[-1]
        with path.open("ab") as stream:
            stream.write(b"fixture signature")
        with self.assertRaises(release.engine.ec.IntegrityProblem):
            release.verify(self.src, target)
        release.refresh(self.src)
        release.pack(self.src, target, self.out, self.revision)
        row = json.loads(next(self.out.glob("*.json")).read_text())
        archive = self.out / row["filename"]
        suffix = ".zip" if target.startswith("windows") else ".tar.gz"
        self.assertEqual(archive.name, f"atomic-engine-{self.version}-{target}{suffix}")
        self.assertEqual(row["sha256"], release.engine.sha256(archive))
        self.assertEqual(row["executable_paths"], release.programs(target))
        shutil.unpack_archive(archive, self.root / "moved")
        self.assertEqual(
            (self.root / "moved" / path.name).read_bytes(), path.read_bytes()
        )

    def test_cuda13_requires_maya_profile_in_archive(self):
        for platform in ("windows", "linux"):
            with self.subTest(platform=platform):
                self.src = self.root / platform
                self.src.mkdir()
                target = platform + "-x86_64-cuda13"
                self.component(target)
                manifest = self.src / "engine-component.json"
                data = json.loads(manifest.read_text())
                profile = data["files"].pop()
                (self.src / profile["path"]).unlink()
                release.write_json(manifest, data)
                with self.assertRaisesRegex(ValueError, "expert profile"):
                    release.verify(self.src, target)

    def test_refuse_wrong_matrix_and_extra_files(self):
        self.component("linux-x86_64-cuda13")
        with self.assertRaises(ValueError):
            release.verify(self.src, "linux-x86_64-cuda12")
        (self.src / "extra").touch()
        with self.assertRaisesRegex(ValueError, "component files"):
            release.verify(self.src, "linux-x86_64-cuda13")

    def test_atomic_catalog_and_legacy_executable(self):
        self.assertEqual(release.TARGETS, {"macos-arm64-metal", "linux-x86_64-cuda13", "windows-x86_64-cuda13"})
        target = "windows-x86_64-cuda13"
        self.assertEqual(release.programs(target), ["strata-poly.exe", "maya-ds4.exe"])
        self.component(target)
        manifest = self.src / "engine-component.json"
        data = json.loads(manifest.read_text())
        extra = self.src / "strata-vision.exe"
        extra.write_bytes(b"legacy")
        data["files"].append({"path": extra.name, "bytes": 6, "sha256": release.engine.sha256(extra)})
        release.write_json(manifest, data)
        with self.assertRaisesRegex(ValueError, "legacy executable"):
            release.verify(self.src, target)

    def test_cuda13_rejects_missing_specializations_on_both_platforms(self):
        for platform in ("windows", "linux"):
            for i, label in enumerate(("general attention", "Qwen4 fused mixer", "Qwen4 sparse attention")):
                with self.subTest(platform=platform, missing=label):
                    folder = self.root / f"{platform}-{i}"
                    folder.mkdir()
                    self.src = folder
                    target = platform + "-x86_64-cuda13"
                    self.component(target, CUDA_ENTRIES[:i] + CUDA_ENTRIES[i + 1:])
                    with self.assertRaisesRegex(ValueError, label):
                        release.pack(folder, target, self.out, self.revision)

    def test_nano_cuda_entries(self):
        for suffix in ("", ".exe"):
            binary = self.src / ("strata-poly" + suffix)
            binary.write_bytes(b"\0".join(CUDA_ENTRIES))
            release.check_poly_cuda_kernels(binary)
            for i, label in enumerate(("Nano sparse indexer", "Nano MXFP4"), start=3):
                with self.subTest(suffix=suffix, missing=label):
                    binary.write_bytes(b"\0".join(CUDA_ENTRIES[:i] + CUDA_ENTRIES[i+1:]))
                    with self.assertRaisesRegex(ValueError, label):
                        release.check_poly_cuda_kernels(binary)

    def test_ds41_unified_worker(self):
        for suffix in ("", ".exe"):
            binary = self.src / ("strata-poly" + suffix)
            for i in (-1, -2):
                binary.write_bytes(b"\0".join(e for e in CUDA_ENTRIES if e != CUDA_ENTRIES[i]))
                with self.assertRaisesRegex(ValueError, "DeepSeek 1214"):
                    release.check_poly_cuda_kernels(binary)

    def test_release_channel_matches_engine_version(self):
        prefix = f"atomic-v{self.version}-"
        self.assertEqual(release.release_channel(prefix + "r1", self.version), "stable")
        self.assertEqual(release.release_channel(prefix + "pre.23", self.version), "prerelease")
        for tag in (prefix + "pre.0", prefix + "pre.", prefix + "r1-pre.1", "atomic-v0.0.0-pre.1"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                release.release_channel(tag, self.version)

    def test_refuse_incomplete_matrix(self):
        with self.assertRaises(FileNotFoundError):
            release.index(self.root, f"atomic-v{self.version}-r1", self.revision)


if __name__ == "__main__":
    unittest.main()

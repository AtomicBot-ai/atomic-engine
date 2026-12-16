"""Contract checks without a toolkit, GPU, release credentials or model."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import atomic_licenses
import atomic_release as release


# Representative nvcc registration names. The compiler hash varies by build.
CUDA_ENTRIES = (
    b"_ZN6strata7kernels51_GLOBAL__N__abc17attn_chunk_kernelILi0E",
    b"_ZN6strata7kernels5qwen450_GLOBAL__N__def17gr_down_v3_kernelILi1E",
    b"_ZN6strata7kernels5qwen457_GLOBAL__N__ghi17attn_chunk_kernelILi0E",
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
            elif variant == "metal":
                header = bytearray(64)
                header[:8] = bytes.fromhex("cffaedfe0c000001")
            else:
                header = bytearray(64)
                header[:6] = b"\x7fELF\x02\x01"
                header[18] = 62
            if name.startswith("strata-poly") and variant == "cuda13":
                header.extend(b"\0".join(entries) + b"\0")
            path.write_bytes(header)
            path.chmod(0o755)
        metal = variant == "metal"
        atomic_licenses.stage(self.src, "metal" if metal else "cuda")
        if metal:
            resources = release.engine.REPO / "engine/metal"
            for source, dest in [("kernels", "metal/kernels"), ("src/engine/msl", "metal/engine-msl"),
                                 ("src/poly", "metal")]:
                (self.src / dest).mkdir(parents=True, exist_ok=True)
                for path in (resources / source).glob("*.metal"):
                    shutil.copyfile(path, self.src / dest / path.name)
            (self.src / "metal/strata-quant-common.h").touch()
        else:
            profile = self.src / "data" / "expert-profile-ds4.bin"
            profile.parent.mkdir()
            profile.write_bytes(bytes(40 * 384 * 4))
            # Reproduce the pinned Maya notices without fetching or compiling the worker.
            licenses = self.src / "licenses"
            third_party = release.engine.REPO / "engine/third_party"
            shutil.copyfile(third_party / "strata-ggml/LICENSE", licenses / "maya-ggml-LICENSE")
            shutil.copyfile(third_party / "stb/LICENSE", licenses / "maya-stb-LICENSE")
            mit = (third_party / "ggml/LICENSE").read_text(encoding="utf-8")
            for name, owner in [
                ("maya-LICENSE", "2026 Peasant Smith and the Project Maya contributors\n"
                                 "Copyright (c) 2026 Niko1221 and the Strata contributors"),
                ("maya-LICENSE.deepseek-v41", "2023 DeepSeek"),
            ]:
                (licenses / name).write_text(mit.replace("2023-2026 The ggml authors", owner), encoding="utf-8")
        entry = release.programs(target)[0]
        for rel in release.engine.select(self.src, entry, tree=metal,
                                         include=["licenses/*", "maya-ds4*", "data/*"]):
            path = self.src / rel
            files.append({"path": rel, "bytes": path.stat().st_size, "sha256": release.engine.sha256(path)})
        release.write_json(
            self.src / "engine-component.json",
            {
                "schema_version": 2,
                "id": "strata-engine",
                "name": "strata-engine",
                "version": self.version,
                "platform": platform,
                "backend": "metal" if metal else "cuda",
                "variant": variant,
                "archs": ["apple-gpu" if metal else "sm_86"],
                "min_driver": {},
                "build_id": self.revision,
                "entrypoint": files[0]["path"],
                "files": files,
                "signature": None,
            },
        )

    @unittest.skipIf(os.name == "nt", "The release index runs on Linux and checks POSIX modes")
    def test_release_licenses_for_all_archives(self):
        for target in sorted(release.TARGETS):
            with self.subTest(target=target):
                self.src = self.root / target
                self.src.mkdir()
                self.component(target)
                release.pack(self.src, target, self.out, self.revision)
                component = release.engine.ec.read_manifest(self.src)
                names = {path for path, _, _ in component.files}
                expected = {"LICENSE", "licenses/THIRD_PARTY_NOTICES.txt",
                            "licenses/ggml-LICENSE", "licenses/Apache-2.0.txt"}
                if target.endswith("cuda13"):
                    expected.update({"licenses/CUDA-13.0.2-LICENSE.txt", "licenses/Basalt-LICENSE",
                                     "licenses/maya-LICENSE", "licenses/maya-LICENSE.deepseek-v41",
                                     "licenses/maya-ggml-LICENSE", "licenses/maya-stb-LICENSE"})
                self.assertEqual({n for n in names if n == "LICENSE" or n.startswith("licenses/")}, expected)
        release.index(self.out, f"atomic-v{self.version}-r1", self.revision)

    def test_index_rejects_archive_missing_license_even_with_matching_hashes(self):
        target = "linux-x86_64-cuda13"  # first target checked by index
        self.component(target)
        release.pack(self.src, target, self.out, self.revision)
        manifest = self.src / release.engine.ec.MANIFEST
        data = json.loads(manifest.read_text())
        name = "licenses/Apache-2.0.txt"
        (self.src / name).unlink()
        data["files"] = [row for row in data["files"] if row["path"] != name]
        release.write_json(manifest, data)
        stem = release.archive_stem(self.version, target)
        archive = Path(shutil.make_archive(str(self.out / stem), "gztar", root_dir=self.src))
        metadata = self.out / (stem + ".json")
        row = json.loads(metadata.read_text())
        row.update(sha256=release.engine.sha256(archive), size=archive.stat().st_size)
        release.write_json(metadata, row)
        with self.assertRaisesRegex(ValueError, "Missing license file: licenses/Apache"):
            release.index(self.out, f"atomic-v{self.version}-r1", self.revision)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_reject_rehashed_license_substitution(self):
        target = "windows-x86_64-cuda13"
        self.component(target)
        manifest = self.src / release.engine.ec.MANIFEST
        data = json.loads(manifest.read_text())
        name = "licenses/maya-LICENSE"
        path = self.src / name
        path.write_text("MIT", encoding="utf-8")
        row = next(item for item in data["files"] if item["path"] == name)
        row.update(sha256=release.engine.sha256(path), bytes=path.stat().st_size)
        release.write_json(manifest, data)
        with self.assertRaisesRegex(ValueError, "Incorrect license file: licenses/maya-LICENSE"):
            release.verify(self.src, target)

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
                profile = next(row for row in data["files"] if row["path"] == "data/expert-profile-ds4.bin")
                data["files"].remove(profile)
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

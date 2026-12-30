"""Pinned inputs for the optional CUDA DeepSeek V4.1 Flash 1214 R2 profile."""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from . import acquisition, ds41_package, ds41_setup as r2


RELEASE = "https://github.com/AtomicBot-ai/atomic-engine/releases/download/ds41-r2-v1/"
PACKAGE = "atomic-engine-r2-auto-linux-sm120.tar.gz"
MICRO = "micro1214-59d18299467d.bin"
MICRO_REVISION = "931c0558b3d0e441276e4f3b8ae09a1ed9370cf8"
TOKENIZER = {"tokenizer.json": 6367257, "chat_template.jinja": 17077}

# Model, draft and release MICRO use independent immutable revisions.
REPO = "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
REVISION = "b2a70d8f89091a067b597504f0c937904c83813a"
SHARD_SHA = (
    r2.FIRST_SHA,
    "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84",
    "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93",
    "fe767d9528510fe33c1b41b0580cfbb66cfdbb8c1cae5c203542ca7bcc02fc09",
    "fedaafc99b59a9366ea97a25bc9bc00e5c8e117fa1f6ce939f4921e0781f9417",
    "94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3",
    "5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e",
)
DRAFT = "DeepSeek-V4.1-Flash-1214-DSpark.gguf"
DRAFT_REVISION = "9186e7a54f02a25b8853b21ce8af438806eaf36f"
DRAFT_SHA = "d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c"


@dataclass(frozen=True)
class File:
    url: str
    path: Path
    size: int
    sha: str

    @property
    def weight(self) -> bool:
        return self.path.suffix == ".gguf"

    def verify(self, hash_file) -> None:
        # download() may trust a stale .done mark. Always read the actual bytes here.
        if (self.path.is_symlink() or not self.path.is_file() or self.path.stat().st_size != self.size
                or hash_file(self.path, self.size) != self.sha):
            raise ValueError(f"Wrong size or SHA-256 for {self.path} (expected {self.size} bytes, {self.sha}). "
                             "File left in place. Move it aside or replace it before retrying.")


def plan(a, root: Path, endpoint: str, bundle: Path, *, shared=False) -> list[File]:
    """Fill only missing CLI paths. A wholly local Auto installation keeps the original full default."""
    from serve import ds41_tokenizer

    files = []
    if not shared and sys.platform == "win32" and not a.ds41_package:
        raise ValueError("Windows requires --ds41-package PATH to a trusted local atomic-engine-r2.exe")
    local = all((shared or a.ds41_package, a.ds41_model, a.ds41_draft, a.ds41_tokenizer))
    want_micro = a.ds41_mode in ("b35", "b40") or (not local and a.ds41_mode != "full")
    if not shared and (bundle / "ds41-r2-bundle-v1").is_file():
        a.ds41_package = a.ds41_package or bundle / PACKAGE
        a.ds41_tokenizer = a.ds41_tokenizer or bundle / "tokenizer"
        if want_micro and not a.ds41_micro:
            a.ds41_micro = bundle / MICRO
    if not shared and not a.ds41_package:
        a.ds41_package = root / PACKAGE
        files.append(File(RELEASE + PACKAGE, a.ds41_package, *ds41_package._ARCHIVE))
    if not a.ds41_tokenizer:
        a.ds41_tokenizer = root / "tokenizer"
        for name, size in TOKENIZER.items():
            files.append(File(RELEASE + name, a.ds41_tokenizer / name, size, ds41_tokenizer._PINS[name]))
    hf = f"{endpoint}/{REPO}/resolve/"
    if a.ds41_micro:
        r2.check_micro(a.ds41_micro.expanduser().resolve())
    elif want_micro:
        a.ds41_micro = root / MICRO
        files.append(File(hf + MICRO_REVISION + "/MICRO/" + MICRO, a.ds41_micro, r2.MICRO_SIZE, r2.MICRO_SHA))
    if a.ds41_model:
        r2.check_model(a.ds41_model.expanduser().resolve())
    else:
        a.ds41_model = root / "IQ2_XXS" / r2.SHARD.format(1)
        for i, (size, sha) in enumerate(zip(r2.SIZES, SHARD_SHA, strict=True), 1):
            name = "IQ2_XXS/" + r2.SHARD.format(i)
            files.append(File(hf + REVISION + "/" + name, root / name, size, sha))
    if a.ds41_draft:
        r2.check_draft(a.ds41_draft.expanduser().resolve())
    else:
        a.ds41_draft = root / DRAFT
        files.append(File(hf + DRAFT_REVISION + "/" + DRAFT, a.ds41_draft, r2.DRAFT_SIZE, DRAFT_SHA))
    return files


def offline() -> bool:
    return acquisition.is_forbidden() or any(
        os.environ.get(key, "").strip().lower() in ("1", "true", "yes", "on")
        for key in ("STRATA_OFFLINE", "HF_HUB_OFFLINE"))


def preflight(files: list[File], destination: Path, hash_file) -> list[File]:
    """Check all cached files before downloading anything, even on a repeat offline install."""
    missing = []
    for item in files:
        if item.path.exists() or item.path.is_symlink():
            item.verify(hash_file)
        else:
            missing.append(item)
    if not missing:
        return []
    if offline():
        raise ValueError(f"Offline and missing {missing[0].path}. Supply local --ds41-* paths or install online.")
    if any(f.weight for f in missing) and os.environ.get("STRATA_ALLOW_UNPINNED", "").strip() == "1":
        raise ValueError("Unset STRATA_ALLOW_UNPINNED to download the pinned 1214 weights")

    # An interrupted parallel download can have large holes. Only allocated blocks count.
    volumes = {}

    def reserve(path, size):
        folder = path.parent
        while not folder.exists():
            if folder == folder.parent:
                raise ValueError(f"Drive not available for {path}")
            folder = folder.parent
        if not folder.is_dir():
            raise ValueError(f"Expected a directory for {path}: {folder}")
        dev = folder.stat().st_dev
        volumes[dev] = (folder, volumes.get(dev, (None, 0))[1] + size)

    for item in missing:
        for suffix in (".part", ".part.src", ".part.chunks", ".done", ".bad"):
            side = item.path.with_name(item.path.name + suffix)
            if side.is_symlink() or (side.exists() and (not side.is_file() or side.stat().st_nlink != 1)):
                raise ValueError(f"Unsafe download side file: {side}")
        part = item.path.with_name(item.path.name + ".part")
        used = 0
        if part.is_file():
            st = part.stat()
            # Windows has no st_blocks. Do not count unallocated holes of sparse files.
            if hasattr(st, "st_blocks"):
                used = st.st_blocks * 512
            elif not getattr(st, "st_file_attributes", 0) & 0x200:  # FILE_ATTRIBUTE_SPARSE_FILE
                used = st.st_size
        reserve(item.path, max(0, item.size - used))
    if sys.platform != "win32" and not destination.exists():
        reserve(destination, sum(size for size, _ in ds41_package._FILES.values()))
    for folder, needed in volumes.values():
        free = shutil.disk_usage(folder).free
        if free < needed:
            raise ValueError(f"Not enough free disk space at {folder}: need {needed:,} bytes, {free:,} free. "
                             "Choose --models-dir on a larger drive or free space.")
    return missing


def fetch(files: list[File], download, hash_file) -> None:
    for item in files:
        if not item.path.exists() and not item.path.is_symlink():
            download(item.url, item.path)
        item.verify(hash_file)

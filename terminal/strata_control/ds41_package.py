"""Install and recheck the DS41 R2 Linux package or an explicitly trusted Windows build."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import BinaryIO

from . import atomic, retired
from .childenv import quiet_crash_env


_WINDOWS_RECORD = Path(__file__).resolve().parents[1] / "marks" / "ds41-r2-windows.json"
_WINDOWS_INFO = "DS41_R2_WINDOWS 1 B40 VERIFY_SWAP"

# atomic-engine-r2-auto-linux-sm120.tar.gz and its verified, unpacked contents.
# SHA256SUMS travels with the package and cannot authenticate it.
_ARCHIVE = (32109805, "10f2bd4f9c327070be6bee7bd55aa294dae4fc8569e710ad3018d081cd571d98")
# The earlier local kit contains the same eleven files in a different tar envelope.
_LOCAL_ARCHIVE = (32110952, "3cb85c5ce364584f5a6d45894fa1391e268e5f7be9980b6e296a7f8be8112e09")
_FILES = {
    "atomic-engine": (4814, "fc3e9dcaecbdb7c10a6a1d2ad9061558ca4b2b3237b417a00e7a91824ca16bf3"),
    "libexec/strata-poly": (91380992, "9251f682d54815f30c99ac856b2d5ead5a933d5e618dcab42e26af1de20ecb85"),
    "libexec/r2_profile.py": (15336, "e7e802e747e193cce8d2958cbd7ae04e88cd5dffaa974bf2db1aa91634a0f55b"),
    "libexec/prior-all.bin": (61440, "9206421685d20b53e39ec57721ceb581370a9f6119f9dd1e504efbea1542d48c"),
    "SHA256SUMS": (342, "f9c191ccf38c4cef4554dfb81969ac157bdb4e98987f9d75a7cf29e26112df00"),
    "README.md": (4604, "3408f1ffa9b5fa99a8c4974d23c2baae7d3ab372dfe4b1eab03014ded6ca6e80"),
    "LICENSE": (1151, "f93600213c509b193a55ee9afb34b63582828911c289f907863e0d3acc8be0d3"),
    "licenses/LICENSE": (11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
    "licenses/LICENSE.arm": (1242, "5a274a91be1c7d79a9503317a6c8cf837c1a8a23c95110a8130218549908f5a2"),
    "licenses/LICENSE.dlpack": (11345, "3e8f6bc39276a586d60c8c5aaece2ff989262181cf2b3d2a128db58f97a9300c"),
    "licenses/NOTICE": (54, "769c6907073c65801bfcfe3ce1c0e80bf0ae4e124e2769d4f026c038ad583c0f"),
}
_DIRS = ("libexec", "licenses")
_EXECUTABLES = ("atomic-engine", "libexec/strata-poly")


def _windows_digest(exe: Path) -> str:
    """Read the actual PE and adjacent preload map before trusting or restarting a build."""
    if (sys.platform != "win32" or not exe.is_absolute() or exe.drive.startswith("\\\\")
            or exe.name.lower() != retired.DS41_WINDOWS_EXE or exe.is_symlink() or not exe.is_file()
            or exe.resolve(strict=True) != exe):
        raise ValueError(f"Expected a local Windows x64 {retired.DS41_WINDOWS_EXE}: {exe}")
    prior = exe.with_name("prior-all.bin")
    size, expected = _FILES["libexec/prior-all.bin"]
    if (prior.is_symlink() or not prior.is_file() or prior.stat().st_size != size
            or hashlib.sha256(prior.read_bytes()).hexdigest() != expected):
        raise ValueError(f"Expected the DS41 R2 prior-all.bin beside the EXE: {prior}")
    with exe.open("rb") as src:
        dos = src.read(64)
        if len(dos) != 64 or dos[:2] != b"MZ":
            raise ValueError(f"Expected a Windows PE executable: {exe}")
        offset = int.from_bytes(dos[60:64], "little")
        src.seek(offset)
        header = src.read(26)
        if len(header) != 26 or header[:4] != b"PE\0\0":
            raise ValueError(f"Invalid PE header: {exe}")
        machine, sections, optional, flags, magic = struct.unpack_from("<HH12xHHH", header, 4)
        if (machine != 0x8664 or not sections or magic != 0x20B or optional < 112
                or not flags & 2 or flags & 0x2000 or offset + 24 + optional + sections * 40 > os.fstat(src.fileno()).st_size):
            raise ValueError(f"Expected a Windows x64 PE32+ executable: {exe}")
        src.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_windows(package: Path | None, lib_dirs: list[str]) -> dict:
    """Only explicit setup may probe a user-selected binary. A saved config never authorizes a probe."""
    if package:
        package = package.expanduser()
    if (not package or package.name.lower() != retired.DS41_WINDOWS_EXE
            or package.drive.startswith("\\\\") or package.is_symlink()):
        raise ValueError(f"Windows requires --ds41-package PATH to a trusted local {retired.DS41_WINDOWS_EXE}")
    exe = package.resolve(strict=True)
    digest = _windows_digest(exe)
    # The toolkit can be installed without NVIDIA's Python wheels.
    lib_dirs = list(lib_dirs)
    for key in ("CUDA_PATH", *sorted(k for k in os.environ if k.startswith("CUDA_PATH_V13_"))):
        root = os.environ.get(key)
        if root and Path(root).is_absolute():
            for subdir in ("bin/x64", "bin"):
                folder = Path(root) / subdir
                if (folder / "cublas64_13.dll").is_file() and str(folder) not in lib_dirs:
                    lib_dirs.append(str(folder))
    env = quiet_crash_env(dict(os.environ))
    if lib_dirs:
        env["PATH"] = os.pathsep.join([*lib_dirs, env.get("PATH", "")])
    try:
        info = subprocess.run([str(exe), "--ds41-r2-info"], cwd=str(exe.parent), env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise ValueError(f"{exe} did not answer --ds41-r2-info within 15 seconds") from None
    if info.returncode or info.stdout.splitlines() != [_WINDOWS_INFO]:
        raise ValueError(f"Expected '{_WINDOWS_INFO}' from {exe} --ds41-r2-info (exit {info.returncode}). "
                         "Check the R2 build and CUDA 13 runtime libraries.")
    return {"exe": str(exe), "cwd": str(exe.parent), "engine_platform": retired.DS41_WINDOWS,
            "exe_sha256": digest, "prior": str(exe.with_name("prior-all.bin")), "lib_dirs": lib_dirs}


def windows_binding(cfg: dict) -> dict:
    return {k: cfg[k] for k in ("exe", "cwd", "engine_platform", "exe_sha256", "prior", "lib_dirs")}


def remember_windows(cfg: dict) -> None:
    """Pin the approved build separately so an imported run config cannot select another EXE or DLL path."""
    if not retired.is_ds41_r2(cfg) or _windows_digest(Path(cfg["exe"])) != cfg["exe_sha256"]:
        raise ValueError("The DS41 R2 Windows build changed during setup")
    _WINDOWS_RECORD.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_text(_WINDOWS_RECORD, json.dumps(windows_binding(cfg)))


def check_windows_approval(exe: Path, binding: dict | None) -> None:
    if (not binding or binding.get("exe") != str(exe)
            or retired.read_config(_WINDOWS_RECORD) != binding):
        raise ValueError("Windows build was not approved here. Run setup with --ds41-package and the trusted local EXE.")


def validate_windows(exe: Path, binding: dict) -> None:
    check_windows_approval(exe, binding)
    if _windows_digest(exe) != binding["exe_sha256"]:
        raise ValueError(f"DS41 R2 Windows EXE SHA-256 mismatch: {exe}")


def _mode(name: str) -> int:
    return 0o700 if name in _EXECUTABLES or name in _DIRS else 0o600


def _open_file(path: Path, size: int, mode: int | None = None) -> BinaryIO:
    # Reject FIFOs before opening. Recheck the opened descriptor as well.
    if os.name != "posix" or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected a regular POSIX file for DS41 R2: {path}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            raise ValueError(f"Invalid DS41 R2 file type, link count or size: {path}")
        if mode is not None and (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != mode):
            raise ValueError(f"Unsafe DS41 R2 file owner or permissions: {path}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def validate(exe: Path) -> None:
    """Check the installed launcher, its Python import paths and the native payload."""
    if os.name != "posix" or not exe.is_absolute() or exe.name != "atomic-engine":
        raise ValueError(f"Expected an absolute DS41 R2 atomic-engine path: {exe}")
    root = exe.parent
    if Path(os.path.realpath(root)) != root:
        raise ValueError(f"Expected the canonical DS41 R2 installation directory: {root}")
    # Extra modules, shared libraries or cached bytecode could shadow the pinned code.
    for folder in (root, *(root / name for name in _DIRS)):
        info = folder.lstat()
        if info.st_mode != (stat.S_IFDIR | 0o700) or info.st_uid != os.geteuid():
            raise ValueError(f"Unsafe DS41 R2 directory: {folder}")
        for child in folder.iterdir():
            name = child.relative_to(root).as_posix()
            if name not in _FILES and name not in _DIRS:
                raise ValueError(f"Unexpected DS41 R2 path: {child}")
    for name, (size, expected) in _FILES.items():
        digest = hashlib.sha256()
        with _open_file(root / name, size, _mode(name)) as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"DS41 R2 SHA-256 mismatch: {name}")


def _unpack(data: bytes, root: Path) -> None:
    remaining = set(_FILES).union(_DIRS)
    for name in _DIRS:
        (root / name).mkdir(mode=0o700)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            name = member.name
            if name not in remaining:
                raise ValueError(f"Unexpected or duplicate DS41 R2 member: {name!r}")
            remaining.remove(name)
            directory = name in _DIRS
            if (member.type != (tarfile.DIRTYPE if directory else tarfile.REGTYPE)
                    or member.size != (0 if directory else _FILES[name][0])
                    or member.mode != _mode(name) or member.linkname or member.issparse()):
                raise ValueError(f"Invalid DS41 R2 member: {name}")
            if not directory:
                target = root / name
                with archive.extractfile(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                target.chmod(_mode(name))
    if remaining:
        raise ValueError(f"Incomplete DS41 R2 archive, missing {sorted(remaining)}")


def install(package: Path, destination: Path) -> Path:
    """Install into a dedicated directory or reuse a verified copy without rewriting it."""
    size, expected = _LOCAL_ARCHIVE if package.lstat().st_size == _LOCAL_ARCHIVE[0] else _ARCHIVE
    with _open_file(package, size) as src:
        data = src.read(size + 1)
    # Parse only the exact bytes authenticated here, even if the source path changes.
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Expected the verified DS41 R2 atomic-engine-r2-auto-linux-sm120.tar.gz")

    if not destination.name or ".." in destination.parts:
        raise ValueError(f"Expected a dedicated DS41 R2 destination: {destination}")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = destination.parent.resolve(strict=True) / destination.name
    exe = root / "atomic-engine"
    if root.is_symlink() or root.exists():
        validate(exe)
        return exe

    # Stage beside the destination. POSIX rename cannot replace a non-empty directory.
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".ds41-r2-") as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir(mode=0o700)
        try:
            _unpack(data, stage)
        except (tarfile.TarError, EOFError) as exc:
            raise ValueError("Unreadable DS41 R2 archive") from exc
        validate(stage / "atomic-engine")
        stage.rename(root)
    return exe


# Keep approval separate from the editable run config, just like the legacy
# Windows kit. A model switch or a lazy reload may never approve an executable.
_POLY_RECORD = _WINDOWS_RECORD.with_name("ds41-poly.json")


def poly_binding(cfg: dict) -> dict:
    binding = {k: cfg[k] for k in ("exe", "cwd", "engine_platform", "exe_sha256", "lib_dirs")}
    # An old IQ2_XXS approval is not proof that this worker supports another
    # pack. Keep old records valid without running probes from a saved config.
    quant = cfg.get("ds41_quant", retired.DS41_DEFAULT_QUANT)
    if quant != retired.DS41_DEFAULT_QUANT:
        binding["ds41_quant"] = quant
    return binding


def _poly_digest(exe: Path) -> str:
    if (not exe.is_absolute() or exe.name != retired.DS41_POLY_EXE or exe.is_symlink()
            or not exe.is_file() or exe.resolve() != exe or exe.drive.startswith("\\\\")):
        raise ValueError(f"Expected a local {retired.DS41_POLY_EXE} for DeepSeek 1214")
    digest = hashlib.sha256()
    with exe.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_poly(exe: Path, lib_dirs: list[str], quant: str = retired.DS41_DEFAULT_QUANT) -> dict:
    """Only setup probes the shared worker. The profile table is linked into it."""
    exe = exe.expanduser().absolute()
    digest = _poly_digest(exe)
    env = quiet_crash_env(os.environ.copy())
    key = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
    dirs = list(dict.fromkeys(str(Path(d).resolve()) for d in lib_dirs))
    env[key] = os.pathsep.join(dirs + ([env[key]] if env.get(key) else []))

    def probe(flag: str):
        return subprocess.run([str(exe), flag], cwd=str(exe.parent), env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    try:
        info = probe("--ds41-r2-info")
    except subprocess.TimeoutExpired as e:
        raise ValueError("DeepSeek 1214 worker probe timed out") from e
    if info.returncode or info.stdout.splitlines() != ["DS41_POLY 1 B40 VERIFY_SWAP"]:
        raise ValueError(f"{exe} needs a CUDA build with DeepSeek 1214 support and its CUDA libraries")
    binding = dict(exe=str(exe), cwd=str(exe.parent), engine_platform=retired.DS41_POLY,
                   exe_sha256=digest, lib_dirs=dirs)
    if quant != retired.DS41_DEFAULT_QUANT:
        error = (f"{exe} did not confirm support for {quant} via --ds41-r2-quants. "
                 "Rebuild strata-poly from the current CUDA sources or supply an updated --ds41-package PATH.")
        try:
            result = probe("--ds41-r2-quants")
        except (OSError, UnicodeError, subprocess.TimeoutExpired) as e:
            raise ValueError(f"{error} ({e})") from e
        lines = result.stdout.splitlines()
        supported = lines[0].split() if len(lines) == 1 else []
        if result.returncode or quant not in supported or not set(supported).issubset(retired.DS41_QUANTS):
            raise ValueError(error)
        binding["ds41_quant"] = quant
    return binding


def remember_poly(cfg: dict) -> None:
    if (not retired.is_ds41_r2(cfg) or cfg.get("engine_platform") != retired.DS41_POLY
            or _poly_digest(Path(cfg["exe"])) != cfg["exe_sha256"]):
        raise ValueError("The DeepSeek 1214 worker changed during setup")
    _POLY_RECORD.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_text(_POLY_RECORD, json.dumps(poly_binding(cfg)))


def validate_poly(exe: Path, binding: dict) -> None:
    if (not binding or binding.get("exe") != str(exe) or binding.get("engine_platform") != retired.DS41_POLY
            or retired.read_config(_POLY_RECORD) != binding or _poly_digest(exe) != binding["exe_sha256"]):
        raise ValueError("DeepSeek 1214 worker, libraries or quantization changed. Run setup again to approve this build.")

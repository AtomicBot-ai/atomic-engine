"""Local DS41 R2 package checks. No launcher, GPU or downloads."""

import hashlib
import io
import os
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from strata_control import ds41_package as r2  # noqa: E402

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Linux package needs POSIX file modes")
REAL = ROOT.parent / "build/ds41-r2/atomic-engine-r2-auto-linux-sm120.tar.gz"


@pytest.mark.skipif(not REAL.is_file(), reason="local R2 archive unavailable")
def test_verified_release_installs_once(tmp_path):
    root = tmp_path / "engines" / "ds41-r2"
    exe = r2.install(REAL, root)
    assert exe == root.resolve() / "atomic-engine"
    assert exe.read_bytes() == (ROOT.parent / "tools/research/ds41-r2/auto/launch.py").read_bytes()
    native = root / "libexec/strata-poly"
    assert native.stat().st_size == 91380992
    assert (root / "licenses/NOTICE").is_file()
    before = (exe.stat().st_ino, native.stat().st_ino)
    assert r2.install(REAL, root) == exe
    assert (exe.stat().st_ino, native.stat().st_ino) == before


def _pin(data):
    return len(data), hashlib.sha256(data).hexdigest()


@pytest.fixture
def package(tmp_path, monkeypatch):
    # Small substitute for the private release so the negative cases also run in CI.
    contents = {name: name.encode() for name in r2._FILES}
    monkeypatch.setattr(r2, "_FILES", {name: _pin(data) for name, data in contents.items()})
    path = tmp_path / "fixture.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name in r2._DIRS:
            member = tarfile.TarInfo(name)
            member.type, member.mode = tarfile.DIRTYPE, 0o700
            archive.addfile(member)
        for name, data in contents.items():
            member = tarfile.TarInfo(name)
            member.mode = 0o700 if name in ("atomic-engine", "libexec/strata-poly") else 0o600
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    monkeypatch.setattr(r2, "_ARCHIVE", _pin(path.read_bytes()))
    return path


def test_rejects_changed_archive_even_on_repeat(package, tmp_path):
    root = tmp_path / "r2"
    exe = r2.install(package, root)
    data = package.read_bytes()
    package.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="verified"):
        r2.install(package, root)
    assert exe.read_bytes() == b"atomic-engine"


@pytest.mark.parametrize("attack", ["../escape", "/absolute", "duplicate", "symlink", "hardlink",
                                    "fifo", "size", "setuid", "missing"])
def test_unpack_rejects_unsafe_members(package, tmp_path, monkeypatch, attack):
    with tarfile.open(package, "w:gz") as archive:
        item = tarfile.TarInfo("atomic-engine")
        item.mode, item.size = 0o700, len(b"atomic-engine")
        if attack.startswith((".", "/")):
            item.name = str(tmp_path / "absolute") if attack == "/absolute" else attack
        elif attack == "duplicate":
            archive.addfile(item, io.BytesIO(b"atomic-engine"))
        elif attack in ("symlink", "hardlink", "fifo"):
            item.type = {"symlink": tarfile.SYMTYPE, "hardlink": tarfile.LNKTYPE, "fifo": tarfile.FIFOTYPE}[attack]
            item.size = 0
            if attack != "fifo":
                item.linkname = "../escape"
        elif attack == "size":
            item.size -= 1
        elif attack == "setuid":
            item.mode |= 0o4000
        archive.addfile(item, io.BytesIO(b"atomic-engine"))
    # Exercise the inner checks independently of the outer archive digest.
    monkeypatch.setattr(r2, "_ARCHIVE", _pin(package.read_bytes()))
    with pytest.raises(ValueError, match="missing" if attack == "missing" else "member"):
        r2.install(package, tmp_path / "r2")
    assert list(tmp_path.iterdir()) == [package]


@pytest.mark.parametrize("name", ["atomic-engine", "libexec/strata-poly", "libexec/r2_profile.py", "libexec/prior-all.bin"])
def test_changed_payload_with_rewritten_manifest_is_refused(package, tmp_path, name):
    root = tmp_path / "r2"
    exe = r2.install(package, root)
    changed = b"x" * (root / name).stat().st_size
    (root / name).write_bytes(changed)
    (root / "SHA256SUMS").write_text(f"{_pin(changed)[1]}  {name}\n")
    with pytest.raises(ValueError, match=f"SHA-256 mismatch: {name}"):
        r2.validate(exe)
    with pytest.raises(ValueError):
        r2.install(package, root)
    assert (root / name).read_bytes() == changed


@pytest.mark.parametrize("attack", ["link", "hardlink", "directory_link", "writable", "no_exec",
                                    "shadow_module", "bytecode", "root_link"])
def test_rejects_unsafe_installation(package, tmp_path, attack):
    root = tmp_path / "r2"
    exe = r2.install(package, root)
    lib = root / "libexec"
    if attack in ("link", "directory_link", "root_link"):
        target = {"link": exe, "directory_link": lib, "root_link": root}[attack]
        target.symlink_to(target.rename(tmp_path / "outside"))
    elif attack == "hardlink":
        os.link(exe, tmp_path / "outside")
    elif attack == "writable":
        lib.chmod(0o777)
    elif attack == "no_exec":
        (lib / "strata-poly").chmod(0o600)
    elif attack == "shadow_module":
        (root / "hashlib.py").touch()
    elif attack == "bytecode":
        (lib / "__pycache__").mkdir()
    with pytest.raises(ValueError):
        r2.validate(exe)


def test_does_not_replace_other_data_or_follow_destination_link(package, tmp_path):
    root = tmp_path / "existing"
    root.mkdir(mode=0o700)
    (root / "mine").write_bytes(b"untouched")
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    for target in (root, alias):
        with pytest.raises(ValueError):
            r2.install(package, target)
    assert (root / "mine").read_bytes() == b"untouched"
    assert alias.is_symlink()

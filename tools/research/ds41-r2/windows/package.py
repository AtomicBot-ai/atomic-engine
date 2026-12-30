"""Assemble a private Windows kit from the pinned Linux HTTP kit and a local build."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import tarfile
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = "83fa80a1d9bd228abe841feb064fd964b3df69dc33f94e0de9be40f8ebf48a93"
PRIOR = "9206421685d20b53e39ec57721ceb581370a9f6119f9dd1e504efbea1542d48c"
EXE = "atomic-engine-r2.exe"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("http_kit", type=Path)
    parser.add_argument("build", type=Path, help="build.cmd output containing the EXE and prior")
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    if sha256(a.http_kit.read_bytes()).hexdigest() != BASE:
        parser.error("Unexpected HTTP kit")
    if sha256((a.build / "prior-all.bin").read_bytes()).hexdigest() != PRIOR:
        parser.error("Incorrect prior-all.bin")
    files = {}
    with tarfile.open(a.http_kit) as src:
        for item in src:
            if not item.isfile():
                continue
            name = item.name.removeprefix("atomic-engine-ds41-r2/")
            if name in {"SHA256SUMS", "setup.sh", "README.md"} or name.endswith(".tar.gz"):
                continue
            files[name] = src.extractfile(item).read()
    for name in ("START-HERE.bat", "terminal/setup.py", "terminal/serve/server.py",
                 "docs/models/ds41-r2.md", "terminal/strata_control/retired.py",
                 "terminal/strata_control/ds41_package.py", "terminal/strata_control/ds41_setup.py",
                 "terminal/strata_control/ds41_fetch.py", "terminal/strata_control/ds41_windows.py"):
        files[name] = (ROOT / name).read_bytes()
    for name in (EXE, "prior-all.bin"):
        files["runtime/" + name] = (a.build / name).read_bytes()
    if not files["runtime/" + EXE].startswith(b"MZ"):
        parser.error("Expected a Windows executable")
    files["launch_probe.py"] = (HERE / "launch_probe.py").read_bytes()
    files["README.md"] = (HERE / "README.md").read_bytes()
    files["tools/research/ds41-r2/windows/README.md"] = files["README.md"]
    with tarfile.open(a.http_kit) as src:
        nested = src.extractfile("atomic-engine-ds41-r2/atomic-engine-r2-auto-linux-sm120.tar.gz")
        with tarfile.open(fileobj=nested, mode="r|gz") as runtime:
            for item in runtime:
                name = item.name.removeprefix("./")
                if item.isfile() and name.startswith("licenses/"):
                    files["runtime/" + name] = runtime.extractfile(item).read()
    if "runtime/licenses/NOTICE" not in files:
        parser.error("Missing runtime credits")
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {key}\n" for key, data in sorted(files.items())).encode()
    with ZipFile(a.output, "x", compression=ZIP_DEFLATED) as dest:
        for name, data in sorted(files.items()):
            dest.writestr("atomic-engine-ds41-r2/" + name, data)
    digest = sha256(a.output.read_bytes()).hexdigest()
    a.output.with_suffix(".zip.sha256").write_text(f"{digest}  {a.output.name}\n", encoding="ascii")
    print(len(files), a.output, digest)


if __name__ == "__main__":
    main()

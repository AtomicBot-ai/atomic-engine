"""Pack, verify and index the three native engine archives used by Atomic."""

import argparse
import json
import mmap
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path

import atomic_licenses
import binary_deps
import package_engine as engine
from build_cuda_windows import project_version

TARGETS = {
    "macos-arm64-metal",
    "windows-x86_64-cuda13",
    "linux-x86_64-cuda13",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def programs(target):
    require(target in TARGETS, f"Unsupported Atomic target: {target}")
    if target.startswith("macos"):
        return ["strata-poly"]
    suffix = ".exe" if target.startswith("windows") else ""
    return [name + suffix for name in ("strata-poly", "maya-ds4")]


def check_arch(path, platform):
    with path.open("rb") as stream:
        header = stream.read(64)
        if platform == "windows-x86_64" and header.startswith(b"MZ"):
            stream.seek(struct.unpack_from("<I", header, 60)[0])
            ok = stream.read(6) == b"PE\0\0\x64\x86"
        elif platform == "macos-arm64":
            ok = header[:8] == bytes.fromhex("cffaedfe0c000001")
        else:
            ok = (
                platform == "linux-x86_64"
                and header[:6] == b"\x7fELF\x02\x01"
                and header[18:20] == b"\x3e\x00"
            )
    require(ok, f"Wrong executable architecture: {path}")


def check_poly_cuda_kernels(path):
    """Check nvcc device entry names retained for CUDA registration in PE and ELF.

    The anonymous namespace contains a compiler-generated hash. Match the
    enclosing namespace and kernel name on the same symbol, ignoring that hash.
    A plain q4_lite build lacks the separate Qwen4 namespace. Older general
    builds have only the original attention implementation.
    """
    prefix = rb"_ZN6strata7kernels"
    qwen = prefix + rb"5qwen4"
    entries = (
        ("general attention", prefix + rb"(?!5qwen4)", rb"17attn_chunk_kernel"),
        ("Qwen4 fused mixer", qwen, rb"17gr_down_v3_kernel"),
        ("Qwen4 sparse attention", qwen, rb"17attn_chunk_kernel"),
    )
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as image:
        missing = [
            label for label, namespace, kernel in entries
            if not re.search(namespace + rb"[a-zA-Z0-9_]*" + kernel + rb"I", image)
        ]
    require(not missing, f"{path.name} lacks CUDA kernels: {', '.join(missing)}")
    print(f"{path.name} contains general attention and both Qwen4 CUDA specializations")


def verify(folder, target):
    component = engine.ec.read_manifest(folder)
    engine.ec.verify(component, full=True)
    require(
        f"{component.platform}-{component.variant or component.backend}" == target,
        "Wrong component target",
    )
    raw = json.loads((folder / engine.ec.MANIFEST).read_text(encoding="utf-8"))
    listed = {row["path"] for row in raw["files"]}
    actual = {
        p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
    }
    require(
        actual == listed | {engine.ec.MANIFEST}, "Unexpected or missing component files"
    )
    require(component.entrypoint == programs(target)[0], "Expected strata-poly entrypoint")
    require(not any(Path(f).name.lower() in {"strata", "strata.exe", "strata-vision", "strata-vision.exe"}
                    for f in listed), "Unexpected legacy executable")
    for name in programs(target):
        check_arch(folder / name, component.platform)
        if component.platform != "windows-x86_64":
            require(
                (folder / name).stat().st_mode & 0o111,
                f"Missing executable mode: {name}",
            )
    if target in ("windows-x86_64-cuda13", "linux-x86_64-cuda13"):
        check_poly_cuda_kernels(component.exe)
        profile = "data/expert-profile-ds4.bin"
        require(profile in listed and (folder / profile).stat().st_size == 40 * 384 * 4,
                "Missing or malformed Maya expert profile")
    # A missing notice can also be absent from an otherwise valid manifest.
    atomic_licenses.verify(folder, "cuda" if target.endswith("-cuda13") else "metal")
    missing = binary_deps.uncovered(folder)
    require(not missing, f"Unbundled runtime libraries: {missing}")
    if component.backend == "metal":
        require(not binary_deps.too_new_for_mac(folder), "Unsupported minimum macOS")
        resources = engine.REPO / "engine/metal"
        for source, dest in [
            ("kernels", "metal/kernels"),
            ("src/engine/msl", "metal/engine-msl"),
            ("src/poly", "metal"),
        ]:
            for path in (resources / source).glob("*.metal"):
                require(
                    (folder / dest / path.name).read_bytes() == path.read_bytes(),
                    f"Missing or stale {path.name}",
                )
        require(
            "metal/strata-quant-common.h" in listed, "Missing Metal quantization header"
        )
    return component


def verify_archive(archive, target):
    with tempfile.TemporaryDirectory() as temp:
        shutil.unpack_archive(archive, temp)
        folder = Path(temp)
        # ZIP has no POSIX execute bit. The component reader on the Linux
        # indexing runner expects one even for the Windows entrypoint.
        if os.name != "nt" and target.startswith("windows-"):
            (folder / programs(target)[0]).chmod(0o700)
        verify(folder, target)


def archive_stem(version, target):
    return f"atomic-engine-{version}-{target}"


def pack(folder, target, out, revision):
    component = verify(folder, target)
    require(re.fullmatch(r"[a-f0-9]{40}", revision), "Expected full commit SHA")
    out.mkdir(parents=True, exist_ok=True)
    name = archive_stem(component.version, target)
    fmt = "zip" if target.startswith("windows") else "gztar"
    archive = Path(shutil.make_archive(str(out / name), fmt, root_dir=folder))
    verify_archive(archive, target)
    write_json(
        out / (name + ".json"),
        {
            "target": target,
            "platform": component.platform,
            "backend": component.backend,
            "variant": component.variant,
            "engine_version": component.version,
            "source_revision": revision,
            "filename": archive.name,
            "size": archive.stat().st_size,
            "sha256": engine.sha256(archive),
            "executable_paths": programs(target),
        },
    )


def refresh(folder):
    # Signing changes only executable bytes. Rehash precisely those manifest entries.
    manifest = folder / engine.ec.MANIFEST
    data = json.loads(manifest.read_text(encoding="utf-8"))
    target = data["platform"] + "-" + (data.get("variant") or data["backend"])
    for row in data["files"]:
        if row["path"] in programs(target):
            path = folder / row["path"]
            row.update(sha256=engine.sha256(path), bytes=path.stat().st_size)
    write_json(manifest, data)


def release_channel(tag, version):
    prefix = rf"atomic-v{re.escape(version)}-"
    if re.fullmatch(prefix + r"r[1-9][0-9]*", tag):
        return "stable"
    if re.fullmatch(prefix + r"pre\.[1-9][0-9]*", tag):
        return "prerelease"
    raise ValueError(f"Expected a stable or prerelease tag for engine {version}")


def index(folder, tag, revision):
    version = project_version(engine.REPO / "engine")
    release_channel(tag, version)
    records = []
    for target in sorted(TARGETS):
        stem = archive_stem(version, target)
        row = json.loads((folder / (stem + ".json")).read_text(encoding="utf-8"))
        filename = stem + (".zip" if target.startswith("windows") else ".tar.gz")
        asset = folder / filename
        require(
            (
                row["target"],
                row["filename"],
                row["source_revision"],
                row["engine_version"],
            )
            == (target, filename, revision, version),
            f"Invalid metadata for {target}",
        )
        require(
            row["size"] == asset.stat().st_size
            and row["sha256"] == engine.sha256(asset),
            f"Invalid asset: {filename}",
        )
        require(row["executable_paths"] == programs(target), f"Wrong executables for {target}")
        # Recheck the actual downloaded artifacts before the draft upload.
        verify_archive(asset, target)
        records.append(row)
    archives = {p.name for pattern in ("*.zip", "*.tar.gz") for p in folder.glob(pattern)}
    require(archives == {r["filename"] for r in records}, "Unexpected release archives")
    write_json(
        folder / "manifest.json",
        {"schema_version": 1, "tag": tag, "artifacts": records},
    )
    (folder / "SHA256SUMS").write_text(
        "".join(f"{r['sha256']}  {r['filename']}\n" for r in records), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("version")
    commands.add_parser("channel").add_argument("tag")
    for name in ("pack", "verify", "refresh", "index"):
        sub = commands.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name in ("pack", "verify"):
            sub.add_argument("target", choices=sorted(TARGETS))
        if name == "pack":
            sub.add_argument("out", type=Path)
        if name == "index":
            sub.add_argument("tag")
        if name in ("pack", "index"):
            sub.add_argument("revision")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "version":
        print(project_version(engine.REPO / "engine"))
    elif command == "channel":
        print(release_channel(args["tag"], project_version(engine.REPO / "engine")))
    else:
        {"pack": pack, "verify": verify, "refresh": refresh, "index": index}[command](
            **args
        )


if __name__ == "__main__":
    main()

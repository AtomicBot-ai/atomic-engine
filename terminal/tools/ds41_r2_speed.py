"""Install and verify the small R2 assets. Model weights stay with the caller."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

MODEL_NAME = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf"
REPO = "AtomicChat/DeepSeek-V4.1-Flash-1214-R2-Auto"
REVISION = "d9c4f5b92ca56a5482b1d102db7244510a5286f9"
DEFAULT_DIR = Path(__file__).resolve().parents[2] / ".local" / "ds1214" / "weights"
MICRO = "micro1214-59d18299467d.bin"
PROFILE = "expert-profile-ds4.bin"
FILES = {
    MICRO: (583356, "59d18299467d1a79f02b4c857a66101bbc2be816a7cee8ab4191d318d0196934"),
    PROFILE: (61440, "44fb8ea94ba449b1eb2218e867453ff432613ac7fa285ba7087bd683296c97e2"),
    "turnnet.bin": (123588, "d89379e854f4bea2820d60803880d696baebc1c786420afdf1cfe55b1d280ebc"),
    "EXPERT-PROFILE-NOTICE.md": (3334, "1364f5a263684cfec292363abd03ada8dfcb9a04b065d58c1e5a91a4b4d5215c"),
}


def validate(directory):
    """Check the three runtime files and the upstream profile notice locally."""
    for name, (size, digest) in FILES.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing file or wrong size for {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong SHA-256 for {name}")


def install(directory):
    """Use the authenticated HF client and verify the entire set before publishing any file."""
    try:
        validate(directory)
        return
    except ValueError:
        pass
    client = shutil.which("hf")
    if not client:
        raise RuntimeError("Install huggingface_hub and sign in with hf auth login")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        subprocess.run(
            [client, "download", REPO, *FILES, "--revision", REVISION, "--local-dir", str(stage)],
            check=True,
        )
        validate(stage)
        for name in FILES:
            (stage / name).replace(directory / name)


def auto_args(model, draft, micro=None, frequency=None):
    """Build absolute arguments for a worker running in a separate session directory."""
    if micro is None:
        micro = DEFAULT_DIR / MICRO
        if frequency is None:
            frequency = DEFAULT_DIR / PROFILE
    assets = [model, draft, micro]
    if frequency is not None:
        assets.append(frequency)
    return ["--ds1214-auto", *(str(Path(p).resolve(strict=True)) for p in assets)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="directory for the runtime files and notice")
    parser.add_argument("--fetch", action="store_true", help="download missing or invalid assets using hf")
    args = parser.parse_args()
    try:
        if args.fetch:
            install(args.dir)
        validate(args.dir)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\nCheck repository access and run with --fetch to install the pinned files.\n")
    print(f"Verified the three R2 files and profile notice in {args.dir}")


if __name__ == "__main__":
    main()

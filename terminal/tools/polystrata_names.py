#!/usr/bin/env python3
"""Refresh the display name after an upstream merge.

Run python terminal/tools/polystrata_names.py --check to preview affected lines.
Limit automatic edits to installer messages and the web interface. Documentation,
benchmarks, upstream credits and protocol identifiers require human review.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SURFACES = (
    "setup.sh", "START-HERE.bat", "terminal/setup.py", "engine/metal/setup_mac.py", "engine/sycl/setup_intel.py",
    "terminal/polystrata.py", "terminal/serve/web/index.html", "terminal/serve/web/monitor.html",
    "terminal/serve/web/app.js", "terminal/serve/web/locales/*.json",
)
KEEP = "|".join((
    r"(?m:^[ \t]*#[^\n]*)",     # upstream and migration history in comments
    r"\[(?:Poly)?Strata\]\(https://github\.com/",
    r"[Tt]he\s+(?:Poly)?Strata project|Strata maintainers",
    r"\b(?:Poly)?Strata (?:contributors|releases|settings folder)",
    r"""[\x22'](?:Poly)?Strata[\x22']""",  # literal folder or app identifier
))
WORD = re.compile(rf"{KEEP}|(?<![A-Za-z0-9_./\\-])((?:Poly)?Strata)(?![A-Za-z0-9_/\\*-]|\.[A-Za-z])")


def rename(text: str) -> str:
    return WORD.sub(lambda m: "atomic-engine" if m.group(1) else m.group(0), text)


def files() -> list:
    return sorted(path.relative_to(ROOT).as_posix() for pattern in SURFACES for path in ROOT.glob(pattern))


def main() -> int:
    check = "--check" in sys.argv[1:]
    changed = 0
    for f in files():
        path = ROOT / f
        try:
            with open(path, encoding="utf-8", newline="") as fh:
                old = fh.read()
        except (OSError, UnicodeDecodeError) as e:
            print(f"skipped {f}: {e}", file=sys.stderr)
            continue
        new = rename(old)
        if new == old:
            continue
        changed += 1
        print(f)
        if check:
            for n, (a, b) in enumerate(zip(old.splitlines(), new.splitlines()), 1):
                if a != b:
                    print(f"  {n}: {a.strip()[:160]}")
        if not check:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(new)
    print(f"{changed} files " + ("would change" if check else "changed"), file=sys.stderr)
    if check and changed:
        print("Review the lines above before running python terminal/tools/polystrata_names.py.")
    return 1 if check and changed else 0


if __name__ == "__main__":
    sys.exit(main())

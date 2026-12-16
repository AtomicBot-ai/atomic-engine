"""Check the PolyStrata #651 CLI and environment without loading a model."""
import os
import subprocess
import sys


def main(exe, cap_only=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_BATCH_MTP", "STRATA_POLY_BATCH_MTP_CAP"))}

    def run(*args, **settings):
        return subprocess.run([exe, *args, "--help"], env={**env, **settings}, timeout=15,
                              capture_output=True, text=True)

    for value in ("0", "16", "-1", "17", "1x", "99999999999999999999"):
        for proc in (run("--batch-mtp-cap", value), run(STRATA_POLY_BATCH_MTP_CAP=value)):
            assert proc.returncode == 2, proc.stderr
            if value in ("0", "16"):
                assert "usage: strata-poly" in proc.stderr, proc.stderr
            else:
                assert "--batch-mtp-cap expects" in proc.stderr and "usage:" not in proc.stderr, proc.stderr
    if cap_only:
        print("batch MTP cap CLI and environment bounds passed")
        return

    for mode in ("on", "off", "auto"):
        for args in (["--batch-mtp", mode], ["--batch-mtp=" + mode]):
            proc = run(*args, "--batch-mtp-max-seqs", "16", "--batch-mtp-min-hit", "0")
            assert proc.returncode == 2 and "usage: strata-poly" in proc.stderr, proc.stderr[:300]
    proc = run("--batch-mtp", STRATA_BATCH_MTP="auto", STRATA_BATCH_MTP_MAX_SEQS="1",
               STRATA_BATCH_MTP_MIN_HIT="1")
    assert proc.returncode == 2 and "usage: strata-poly" in proc.stderr, proc.stderr[:300]

    for flag, values in (("--batch-mtp", ["bad"]), ("--batch-mtp-max-seqs", ["0", "17", "2x"]),
                         ("--batch-mtp-min-hit", ["-1", "nan", "inf", "1.1", "0.5x"])):
        key = "STRATA_" + flag[2:].upper().replace("-", "_")
        for value in values:
            for proc in (run(flag, value), run(**{key: value})):
                assert proc.returncode == 2 and flag in proc.stderr and "usage:" not in proc.stderr, (flag, value)
    print("batch MTP CLI and environment bounds passed")


if __name__ == "__main__":
    main(sys.argv[1], cap_only=sys.argv[2:] == ["--cap"])

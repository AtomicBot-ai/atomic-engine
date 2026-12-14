"""Check #651 placement and input validation with poly_tiny_model_fixture qwen35moe."""
import os
import re
import subprocess
import sys


def main(exe, model):
    flag = "STRATA_DRAFT_CACHE_BOOST"
    env = dict(os.environ, STRATA_GPU_EXPERTS="3", STRATA_FREEZE_EXPERTS="1")
    env.pop(flag, None)

    def invoke(args, override=None):
        return subprocess.run([exe, *args], env=env if override is None else {**env, flag: override},
                              capture_output=True, text=True, timeout=60)

    for value in ("0.5", "20", "nan", "2x"):
        result = invoke(["--draft-cache-boost", value])
        assert result.returncode == 2 and "expected finite float in [1, 16]" in result.stderr, result.stderr
    result = invoke([], "0.5")
    assert result.returncode == 2 and flag + "=0.5" in result.stderr, result.stderr

    def placement(*args, override=None):
        result = invoke(["--model", model, "--tokens", "1,2,3,4,5", "--max-new", "4", "--max-context", "128",
                         "--prompt-batch", "32", "--threads", "2", "--window", "2", "--lookup", "0",
                         "--expert-swaps", "0", *args], override)
        assert result.returncode == 0, result.stderr
        h = re.search(r"cache set 3 experts fnv ([0-9a-f]+)", result.stderr)
        assert h, result.stderr
        return h[1], result.stdout, result.stderr

    default = placement()
    disabled = placement("--draft-cache-boost", "1", override="16")
    assert default[:2] == disabled[:2] and "draft cache boost=" not in disabled[2], disabled[2]
    boosted = placement(override="2")
    assert "draft cache boost=2 resident=3/" in boosted[2], boosted[2]
    assert default[0] != boosted[0], boosted[2]
    print("MTP placement", default[0], "->", boosted[0], "CLI overrides environment")


if __name__ == "__main__":
    main(*sys.argv[1:])

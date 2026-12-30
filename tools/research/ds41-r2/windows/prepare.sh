#!/usr/bin/env bash
# Export only the inputs of the isolated R2 build, without changing the checkout.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash prepare.sh prior-all.bin NEW_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=f264bca2db8f8815c7d4b79930e26cc713561256
if ! git -C "$repo" cat-file -e "$base^{commit}" 2>/dev/null; then
    echo "Fetch the pinned base first with git fetch origin $base" >&2
    exit 2
fi
prior=$1
out=$2
python3 -c "import hashlib,sys
if hashlib.sha256(open(sys.argv[1],\"rb\").read()).hexdigest()!=\"9206421685d20b53e39ec57721ceb581370a9f6119f9dd1e504efbea1542d48c\":
    sys.exit(\"Unexpected R2 prior-all.bin\")" "$prior"
sources=()
while IFS= read -r path; do sources+=("$path"); done < "$here/sources.txt"
mkdir "$out"
git -C "$repo" archive "$base" -- LICENSE "${sources[@]}" | tar -xf - -C "$out"
(cd "$out" && patch --batch -s -F0 -p1 < "$here/windows.patch")
mkdir "$out/licenses"
xgrammar=$out/engine/third_party/xgrammar
cp "$xgrammar/LICENSE" "$xgrammar/NOTICE" "$here/LICENSE.arm" "$out/licenses/"
cp "$xgrammar/3rdparty/dlpack/LICENSE" "$out/licenses/LICENSE.dlpack"
cp "$prior" "$out/prior-all.bin"
cp "$here/build.cmd" "$here/cache_probe.cpp" "$here/micro_probe.cpp" "$out/"

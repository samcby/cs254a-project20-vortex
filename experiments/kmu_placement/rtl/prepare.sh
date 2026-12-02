#!/usr/bin/env bash
# Prepare a local checkout with the existing v3 SimX ABI and matching RTL.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${PROJECT20_WORK_ROOT:-$HOME/cs254a/project20}
base="$work/kmu-placement-v3/vortex"
if [[ ! -d "$base" ]]; then base="$work/vortex"; fi
src="$work/kmu-placement-rtl/vortex"
pin=7fe19369587c087f902c3e2bc2add612aa910a95
test "$(git -C "$base" rev-parse HEAD)" = "$pin"
if [[ ! -d "$src" ]]; then
    mkdir -p "$(dirname "$src")"
    git clone --quiet --local --no-checkout "$base" "$src"
    git -C "$src" checkout --quiet --detach "$pin"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
if [[ ! -e "$src/.project20-rtl-deps" ]]; then
    # The fixed v3 project already built these local third-party dependencies.
    cp -a "$base/third_party/." "$src/third_party/"
    touch "$src/.project20-rtl-deps"
fi
patches=("$here/../kmu.patch")
case ${1:-} in
    --source-only) ;;
    '') patches+=("$here/kmu_rtl.patch") ;;
    *) echo "Usage: bash prepare.sh [--source-only]" >&2; exit 2 ;;
esac
for patch in "${patches[@]}"; do
    if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$src" apply --check "$patch"
        git -C "$src" apply "$patch"
    fi
done
echo "$src"

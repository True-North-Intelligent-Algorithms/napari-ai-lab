#!/bin/bash
# Tag, build and upload a release to PyPI.
#
#   scripts/release.sh            # next alpha: v0.1.0a5 -> v0.1.0a6
#   scripts/release.sh v0.1.0     # or name the version
#
# Uploads from here with uv: CI's publish step waits on tests that fail.
# A commit that already has a release tag is not released again.
set -euo pipefail
cd "$(dirname "$0")/.."

version=""
for arg in "$@"; do
    case $arg in
        --upload) ;;  # the default now; accepted so old habits still work
        *) version=$arg ;;
    esac
done

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "Uncommitted changes. Commit first." >&2
    exit 1
fi

released=$(git tag --points-at HEAD --list 'v*' | head -1)
if [ -n "$released" ]; then
    echo "Already released as $released, nothing to do."
    exit 0
fi

if [ -z "$version" ]; then
    last=$(git tag --list 'v*' --sort=-v:refname | head -1)
    if [[ ! $last =~ ^(.*a)([0-9]+)$ ]]; then
        echo "Can't bump $last. Pass the version." >&2
        exit 1
    fi
    version="${BASH_REMATCH[1]}$((BASH_REMATCH[2] + 1))"
fi

echo "Release $version from $(git log --oneline -1)"
read -rp "Push main, tag and upload? [y/N] " ok
[ "$ok" = y ] || exit 1

git push origin main
git tag "$version"
git push origin "$version"

rm -rf dist
uv build --out-dir dist
uv publish --check-url https://pypi.org/simple/ dist/*

echo "Done. $version is on PyPI."

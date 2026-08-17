#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

expected_branch="main"
current_branch="$(git branch --show-current)"
if [[ "$current_branch" != "$expected_branch" ]]; then
    echo "Expected branch $expected_branch, found ${current_branch:-detached HEAD}." >&2
    exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
    echo "Commit or stash local changes before preparing an upstream sync." >&2
    exit 1
fi

git fetch origin main
git fetch upstream main

sync_branch="sync/upstream-$(date -u +%F)"
git switch -c "$sync_branch" origin/main
git merge --no-commit --no-ff upstream/main

scripts/install_latest_stable.sh --refresh

echo "Upstream changes are prepared on $sync_branch. Review, test, and commit them through a pull request."

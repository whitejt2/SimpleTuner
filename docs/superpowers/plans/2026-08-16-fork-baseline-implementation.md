# Fork Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `whitejt2/SimpleTuner` the writable origin, archive its old history, and establish a tested upstream-derived `main` without losing the current dependency, launcher, SDNQ, workspace, or design work.

**Architecture:** Preserve every source separately before integration: an annotated remote archive tag/branch for the old fork, a local preservation branch for the dirty live tree, and a clean worktree based on the fetched upstream commit. Port only reviewed changes into the clean branch. Future upstream movement arrives through explicit sync PRs.

**Tech Stack:** Git, GitHub CLI or GitHub web UI, Bash/PowerShell launchers, Python 3.13, `unittest`.

---

### Task 1: Capture immutable state and prove no data will be discarded

**Files:**
- Create: `docs/maintenance/fork-baseline-2026-08-16.md`
- Verify: `.gitignore`
- Verify: all files reported by `git status --short`

- [ ] Record `git status --short`, `git diff --stat`, `git diff --name-status`, `git branch -vv`, `git remote -v`, `git rev-parse HEAD`, and `git fsck --no-reflogs --unreachable` in a private operator log, not in the repository.
- [ ] Verify the bundle with `git bundle verify <bundle-path>` and record its refs in the private operator log; substitute the local path only at execution time.
- [ ] Create a preservation branch at current `HEAD`; then make one explicit WIP preservation commit only after user approval so untracked and modified files are recoverable.
- [ ] Write `docs/maintenance/fork-baseline-2026-08-16.md` with public-safe remote roles, archive naming, upstream sync policy, and rollback instructions. Do not include local paths.

Expected preservation commands (do not run without approval):

```bash
git switch -c archive/local-latest-stable-deps-2026-08-16
git add --all
git diff --cached --check
git commit -m "chore: preserve pre-baseline local work"
```

### Task 2: Test the repository safeguards before changing remotes

**Files:**
- Create: `tests/test_repository_safeguards.py`
- Create: `scripts/check_public_tree.sh`
- Modify: `.gitignore`

- [ ] Add failing `unittest` cases that execute `scripts/check_public_tree.sh` against fixtures containing a fake token, a generic Unix user-home path, a generic Windows absolute-drive path, and a safe public document. Expect unsafe fixtures to fail and the safe fixture to pass.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_repository_safeguards`; expect failures because the scanner does not exist.
- [ ] Implement a tracked-file/staged-diff scanner with configurable false-positive allowlist and no printing of secret values.
- [ ] Ignore only generated caches, logs, model weights, local launcher state, `.simpletuner` private config, and local workspace files; do not broadly ignore config formats.
- [ ] Rerun the focused test and `bash scripts/check_public_tree.sh --staged`; expect success.

Proposed commit: `test: add public-tree and repository safeguards`

### Task 3: Archive the remote fork and correct remote ownership

**Files:**
- Modify: Git metadata only
- Update: `docs/maintenance/fork-baseline-2026-08-16.md`

- [ ] Fetch both repositories by explicit URL and verify object IDs before renaming remotes.
- [ ] Create `archive/pre-upstream-rebuild-2026-08-16` and annotated tag `archive-pre-upstream-rebuild-2026-08-16` at the old `whitejt2/main` commit. Push these only after the user approves the exact SHA and names.
- [ ] Set `origin` fetch/push to `https://github.com/whitejt2/SimpleTuner.git`; add `upstream` as `https://github.com/bghira/SimpleTuner.git`; disable pushes to upstream with an invalid push URL.
- [ ] Verify `git remote -v`, `git remote get-url --push upstream`, and `git ls-remote` output.

Expected remote shape:

```text
origin   https://github.com/whitejt2/SimpleTuner.git (fetch/push)
upstream https://github.com/bghira/SimpleTuner.git (fetch)
upstream DISABLED (push)
```

### Task 4: Build the clean baseline and port only current operational work

**Files:**
- Modify: `pyproject.toml`
- Modify: `setup.py`
- Modify: `requirements/**`
- Modify: `scripts/install_latest_stable.sh`
- Modify: `scripts/update_latest_stable.sh`
- Modify: `simpletuner/helpers/training/sdnq_workarounds.py`
- Modify: `.gitignore`
- Test: `tests/test_latest_stable_install_scripts.py`
- Test: `tests/test_setup_platform_dependencies.py`
- Test: `tests/test_sdnq_integration.py`

- [ ] Create a separate clean worktree from the pinned `upstream/main` SHA and a branch `fork/baseline-2026-08-16`.
- [ ] Reapply each live diff by topic, reviewing it against current upstream instead of cherry-picking a mixed WIP commit.
- [ ] Run each focused test before its corresponding implementation; preserve TDD history in the proposed commits.
- [ ] Exclude obsolete historical Krea, PixelDiT, Flux 2 Klein, trainer-anchor, and UI code.
- [ ] Run:

```bash
.venv/bin/python -m unittest -v \
  tests.test_latest_stable_install_scripts \
  tests.test_setup_platform_dependencies \
  tests.test_sdnq_integration
```

Expected: all tests pass and the installer resolves the deliberately current stable/experimental dependency policy documented in the existing dependency design.

Proposed commits:

```text
build: preserve current dependency installation policy
fix: retain SDNQ compatibility workaround on upstream baseline
docs: document fork ownership and upstream sync workflow
```

### Task 5: Validate, review, and replace fork main through GitHub

**Files:**
- Verify: entire repository

- [ ] Run `.venv/bin/python -m unittest -v -f`.
- [ ] Run `git diff --check`, the public-tree scanner, and a fresh-clone install smoke test.
- [ ] Compare the baseline branch to `upstream/main`; every difference must map to a documented operational requirement.
- [ ] Open a PR into the existing fork main for visibility, then replace/protect `main` only after the archive refs and PR diff are verified and the user explicitly approves the push.
- [ ] Configure future upstream updates as `sync/upstream-YYYY-MM-DD` branches merged by tested PR, never by rebasing published custom history.

Final acceptance: a fresh clone from `whitejt2/SimpleTuner` has `origin` pointing to the fork, passes the focused suite, and can fetch upstream without being able to push there.

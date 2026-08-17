# Fork Baseline and Upstream Sync Policy

This fork keeps its custom training features reviewable while continuing to receive tested upstream updates.

## Remote roles

- `origin` is the writable `whitejt2/SimpleTuner` fork.
- `upstream` is the read-only `bghira/SimpleTuner` source.
- `upstream` must have a disabled push URL so an ordinary push cannot publish there.

Verify the configuration before publishing:

```bash
git remote -v
git remote get-url --push upstream
```

## Archived pre-rebuild history

The fork state that predates this baseline is retained under both names:

- Branch: `archive/pre-upstream-rebuild-2026-08-16`
- Annotated tag: `archive-pre-upstream-rebuild-2026-08-16`

Do not delete either reference until the rebuilt `main` and all required historical changes have been verified from a fresh clone.

## Upstream updates

Bring upstream changes into a dated branch and merge them through a tested pull request:

```bash
git fetch upstream
git switch -c sync/upstream-YYYY-MM-DD origin/main
git merge --no-commit upstream/main
.venv/bin/python -m unittest -v -f
```

Resolve and test conflicts on the sync branch. Do not rebase published custom history onto upstream, and do not push directly to upstream.

## Rollback

Before replacing `main`, verify the archive branch and tag resolve to the recorded pre-rebuild commit. If the rebuilt branch is incorrect, restore a new recovery branch from the archive instead of deleting or rewriting the archive:

```bash
git switch -c recovery/pre-upstream-rebuild archive/pre-upstream-rebuild-2026-08-16
```

Any update to the protected `main` branch remains a separate, explicitly approved publishing action.

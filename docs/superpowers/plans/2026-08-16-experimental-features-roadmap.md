# SimpleTuner Experimental Features Roadmap

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the current `whitejt2/SimpleTuner` fork with a clean, upstream-derived main branch and deliver the approved experimental Krea 2 training features as reviewable vertical PRs.

**Architecture:** Upstream remains a read-only source of tested sync PRs. The fork owns a small experimental registry, generic training primitives, and versioned presets. Every feature is disabled by default globally, while the maintained Krea preset explicitly enables the approved stack. No historical bundle tree is merged wholesale.

**Tech Stack:** Python 3.13, PyTorch nightly/CUDA 12.8 environment already installed, SimpleTuner SDK/HTMX/Alpine, Hugging Face Datasets/Transformers, Accelerate, Weights & Biases, `unittest`, Jest, Selenium.

---

## Non-negotiable safeguards

- Keep the current dirty worktree intact until it has been inventoried and preserved on an explicit branch.
- Never commit credentials, local absolute paths, Hugging Face tokens, dataset paths, output paths, or machine identity.
- Never apply the historical bundle branch or stash directly to `main`; use it only as a reference for small, reviewed ports.
- Never commit or push without explicit user approval. Commit commands in the child plans are proposed boundaries only.
- Keep PixelDiT, Flux 2 Klein, and metric-triggered checkpointing out of scope.
- Keep experimental features off by default. The versioned Krea preset is the only place that enables the approved experimental stack.
- Use `.venv/bin/python -m unittest -v -f`, not pytest.
- Any new dataloader field must update Dataset WebUI templates. Any reactive UI behavior must have Selenium coverage. User-facing OPTIONS/DATALOADER/experimental docs must update English, Chinese, Japanese, Portuguese-Brazil, Spanish, and Hindi variants.

## Branch and PR graph

| Order | Proposed branch | PR outcome | Depends on |
|---:|---|---|---|
| 1 | `fork/baseline-2026-08-16` | Archive the old fork, reset fork `main` to tested upstream, preserve dependency/runtime work | none |
| 2 | `feature/experimental-projects` | Experimental-only Projects catalog and registry | 1 |
| 3 | `feature/krea-cradio-repa` | Shared vision provider, C-RADIOv4-H REPA, versioned Krea preset | 2 |
| 4 | `feature/sapiens2-identity` | Sapiens2 1B asset management and identity anchor | 3 |
| 5 | `feature/sapiens2-dense-anchors` | Five rotating dense anchors and deterministic auxiliary queue | 4 |
| 6 | `feature/hf-streaming-manifest` | Bounded deterministic Hugging Face streaming | 2 |
| 7 | `feature/wandb-diagnostics` | Rich W&B metrics/media and safe optional artifacts | 2 |
| 8 | `feature/sfad` | Deterministic semantic-frequency-aware caption dropout | 3 |
| 9 | `feature/lora-weight-noise` | Deterministic post-step LoRA weight noise | 2 |

PRs 6–9 may be developed after PR 2 independently, but merge them serially and rerun the full suite after each merge. PRs 3–5 are strictly sequential.

## Plan index

1. [Fork baseline](2026-08-16-fork-baseline-implementation.md)
2. [Experimental Projects catalog](2026-08-16-experimental-projects-implementation.md)
3. [C-RADIO Krea REPA](2026-08-16-cradio-krea-repa-implementation.md)
4. [Sapiens2 identity anchor](2026-08-16-sapiens2-identity-implementation.md)
5. [Sapiens2 dense anchors](2026-08-16-sapiens2-dense-anchors-implementation.md)
6. [Hugging Face streaming manifest](2026-08-16-hf-streaming-manifest-implementation.md)
7. [W&B diagnostics and artifacts](2026-08-16-wandb-diagnostics-artifacts-implementation.md)
8. [sFAD caption dropout](2026-08-16-sfad-caption-dropout-implementation.md)
9. [LoRA weight noise](2026-08-16-lora-weight-noise-implementation.md)

## Cross-PR acceptance gate

- [ ] Run focused unit tests in each child plan.
- [ ] Run `.venv/bin/python -m unittest -v -f` and record the result.
- [ ] Run applicable Jest and Selenium suites for UI changes.
- [ ] Confirm disabled experimental features remain within 5% of baseline throughput.
- [ ] Run the maintained Krea/NF4 preset for at least 50 optimizer steps on the RTX 5080 16 GB system.
- [ ] Confirm identity and all five dense tasks execute, with no OOM, nonfinite loss, missing gradients, silent fallback, or WSL crash.
- [ ] Confirm long preprocessing phases emit a heartbeat at least every 30 seconds.
- [ ] Back up and merge the active Krea config without changing private paths, credentials, quantization, optimizer, or unrelated validation settings.
- [ ] Verify from a fresh clone of the fork after the final PR.
- [ ] Scan staged public text for Windows absolute-drive paths, Unix home paths, tokens, usernames, and private dataset/output locations before every proposed commit.

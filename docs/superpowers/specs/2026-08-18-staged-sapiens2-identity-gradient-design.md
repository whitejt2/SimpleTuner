# Staged Sapiens2 Auxiliary Gradient Design

## Goal

Eliminate unified-memory paging during 1024-pixel Sapiens2 identity and dense-anchor steps on a 16 GB GPU without weakening or approximating the auxiliary gradients that reach the Krea transformer.

## Evidence

Ordinary Krea steps complete in roughly five seconds. Identity step 12 completes, but a later identity event fills approximately 15.9 of 16.3 GiB and remains at high GPU utilization with low board power. Reducing the identity teacher input from 256x192 through 192x144 to 128x96 does not remove that paging pattern. Staging identity at the Krea output fixes that event, after which deferred Pointmap exposes the same graph-lifetime issue during dense backward. The coordinator already limits execution to one auxiliary event per optimizer step, so neither stall is a simultaneous dense/identity event.

## Considered Approaches

1. **Stage the exact gradient at `model_prediction` (selected).** Compute the identity loss gradient only through TAE and Sapiens2 up to the Krea output tensor. Release that downstream graph, then return a scalar autograd proxy whose backward injects the detached boundary gradient into the normal Krea backward. This is the ordinary chain rule split at an intermediate tensor, so first-order LoRA gradients are unchanged.
2. **Run a separate lower-resolution Krea forward.** This bounds memory but adds another transformer pass and changes which sample representation receives identity supervision.
3. **Reduce cadence, teacher size, or weight.** This is operationally simple but weakens or redistributes the identity signal and has already failed to remove the worst paging event.

## Data Flow

`model_prediction` produces the clean-latent estimate, differentiable TAE image, Sapiens2 features or dense prediction, and scalar auxiliary loss. `torch.autograd.grad(auxiliary_loss, model_prediction)` traverses only that downstream branch. A small custom autograd proxy returns the original scalar value in its forward pass and returns the staged boundary gradient, multiplied by any upstream loss-scaling factor, in backward. The normal diffusion and auxiliary losses then perform one standard backward through Krea and its LoRA parameters.

The staged path is first-order only. SimpleTuner training does not request higher-order gradients. Metrics retain the real identity scalar, and Sapiens2/TAE remain frozen.

## Error Handling

The staging helper requires a scalar loss and a differentiable tensor boundary. Missing or disconnected boundaries fail immediately with a clear exception instead of silently dropping identity supervision.

## Verification

- A unit test compares direct and staged parameter gradients and scalar loss values; identity and every dense task retain nonzero gradients while unloading teachers before the Krea backward.
- Existing identity, dense-coordinator, W&B, and field-validation suites remain green.
- A warm GPU diagnostic must pass identity steps 12 and 24 plus deferred Pointmap without paging stalls.
- The final cold benchmark must complete all 138 steps, checkpoint and Turbo-validate at step 100, emit an offline W&B run, and save final ComfyUI weights.

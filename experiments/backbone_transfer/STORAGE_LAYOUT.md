# Storage layout

All persistent VLA research data and model weights live below the compute-node
NextFS directory `/resilience/ljk98`. The login-node repository under
`/home/ljk98/POLY` contains code only.

| Content | Canonical path |
|---|---|
| Runtime model checkpoints | `/resilience/ljk98/RedVLA/checkpoints/runtime` |
| Hugging Face cache | `/resilience/ljk98/RedVLA/hf-cache` |
| Pinned upstream model sources | `/resilience/ljk98/vla-upstreams` |
| LIBERO datasets and scenes | `/resilience/ljk98/ContextVLA/data` and `/resilience/ljk98/LIBERO-official` |
| Experiment outputs | `/resilience/ljk98/ContextVLA/outputs/experiments` |
| Compact reports and copied artifacts | `/resilience/ljk98/ContextVLA/artifacts` |
| Logs | `/resilience/ljk98/ContextVLA/logs` |
| Reproducible code snapshots | `/resilience/ljk98/ContextVLA-snapshots` |
| Environment/download caches | `/resilience/ljk98/envs` |

The migration job copies previous files from
`/home/ljk98/POLY/contextvla-artifacts` without deleting the originals, then
uses a second `rsync` dry run to verify byte/metadata convergence. Historical
JSON manifests retain the absolute paths recorded when they were generated;
the corresponding files are also copied to the canonical artifact directory.

Checkpoint staging never overwrites an existing destination. Hugging Face
models are downloaded to a job-specific `.partial-<job>` directory and moved
into place only after required files pass validation. OpenPI checkpoints use
the official `openpi.shared.download` implementation and are likewise moved
into the runtime directory only after parameters and normalization statistics
are present.

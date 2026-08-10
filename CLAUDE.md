# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

NVIDIA OmniDreams: a multi-camera world model that generates photorealistic driving video from a
single RGB frame + text prompt + per-frame HD-map/trajectory conditioning, autoregressively chunk
by chunk. This repo owns the **post-training (fine-tuning) sample and release tree only**.
Interactive/live inference and the batch `mp4` demo pipeline live in the companion
[`flashdreams`](https://github.com/NVIDIA/flashdreams) repo — don't try to build inference workflows
here.

There is an `AGENTS.md` at the repo root with the same orientation content (workflow routing,
skills). Claude Code reads `CLAUDE.md` first; keep the two in sync if you touch either.

## Repository layout — the three-layer structure

This is the single most important thing to understand before editing anything:

1. **`post-training/`** — the vendored release tree (the `omnidreams`/`cosmos-oss`/`cosmos-cuda`
   packages, Hydra configs, training scripts, `imaginaire`-based trainer). Upstream, this is
   synced/re-vendored from an internal source and normally shouldn't be hand-edited — but this is a
   fork, so local edits here are fine when they're the right fix. Prefer changes in
   `samples/post-training/` when they're purely sample-side, but don't avoid touching the release
   tree just because it's vendored.
2. **`samples/post-training/`** — the public sample that *composes against* the release tree via
   `configs/config.py` (imports the vendored Hydra config, then registers a sample-side experiment
   override, `exp_pai_nurec_sv_hdmap`, on top of it) and a set of shell launchers. This is where you
   make changes when adapting/extending the sample.
3. **`skills/run-post-training-sample/SKILL.md`** — an agent-runnable procedure for bringing up the
   environment and running the three release experiments (E1/E2/E3) across 8–256 H100 GPUs,
   including the FSDP × CP scaling matrix. Read this before running or debugging a training job.

Also note `post-training/packages/cosmos-cuda` and `post-training/packages/cosmos-oss` are
separately vendored packages that `post-training/` depends on (via `uv.tool.sources`-style local
paths) — same "edits are allowed on this fork" note applies to them.

## The three release experiments

| ID | Name | Config | Notes |
|----|------|--------|-------|
| E1 | Mid-training student-init (L2a) | `causal_cosmos2/config.py` + `causal_cosmos2_2B_single_view_chunk2_t24_hdmap_vae` | fine-tunes the causal autoregressive student on HDMap-conditioned clips |
| E2 | Mid-training teacher (L1b) | `causal_cosmos2/config.py` + `teacher_cosmos2_2B_single_view_t24_hdmap_vae` | trains the bidirectional teacher |
| E3 | Self-forcing distillation (L0) | `self_forcing/config.py` + `cosmos_v2_2b_SF_res720p_fps30_i2v_hdmap_chunk2_vae_encode_loc6_release` | distills the E2 teacher signal back into the autoregressive student |

The full pipeline is E1 checkpoint + E2 checkpoint → E3, but each experiment can run independently
because release-ancestry checkpoints are pre-staged by `setup_env.sh`. `L2a`/`L1b`/`L0` are
checkpoint-ancestry labels, not launcher args or Hydra syntax. Supported minimum launch is **8 GPUs**
(`NPROC<8` is rejected before `torchrun` starts).

## Common commands

All post-training commands assume the venv has been synced (`cd post-training && uv sync
--extra=cu128`, or `cu130` for Blackwell/driver ≥580) and, for anything beyond `uv sync`, that
`samples/post-training/_env.sh` has been sourced (`torchrun_smoke.sh` and `smoke_test.slurm`
self-source it; ad-hoc `python -m scripts.train` invocations and fresh shells need an explicit
`source samples/post-training/_env.sh`).

```bash
# One-time environment bring-up (from repo root)
export OMNI_CACHE_DIR=$HOME/.cache/omni-dreams   # set BEFORE uv sync — flash-attn build needs 150GB+
export UV_CACHE_DIR=$OMNI_CACHE_DIR/uv
export TMPDIR=$OMNI_CACHE_DIR/tmp
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"
(cd post-training && uv sync --extra=cu128)

mkdir -p "$OMNI_CACHE_DIR/huggingface"
printf '%s' '<hf-token>' > "$OMNI_CACHE_DIR/huggingface/token"   # token FILE, not $HF_TOKEN
bash samples/post-training/setup_env.sh     # stages checkpoints + PAI-NuRec sample dataset
source samples/post-training/_env.sh

# Smoke tests
post-training/.venv/bin/pytest samples/post-training/tests/test_imports_clean.py
post-training/.venv/bin/pytest samples/post-training/tests/test_cuda_stack.py

# Launch training (single 8-GPU node)
bash samples/post-training/torchrun_smoke.sh 1   # E1 student-init
bash samples/post-training/torchrun_smoke.sh 2   # E2 teacher
bash samples/post-training/torchrun_smoke.sh 3   # E3 self-forcing
NPROC=8 bash samples/post-training/torchrun_smoke.sh 1 trainer.max_iter=500   # trailing args -> Hydra overrides

# Slurm cluster (never run torchrun directly on a login/head node — no GPUs there)
sbatch -A <account> -p <partition> --export=ALL,EXPERIMENT=1 samples/post-training/smoke_test.slurm

# Lockfile validation without downloading/building (useful offline / in CI)
(cd post-training && uv lock --check --offline && uv sync --extra=cu128 --locked --dry-run --offline)
```

### Testing

- Sample-side script tests (CPU-only, what CI runs on every PR):
  ```bash
  python -m pytest samples/post-training/tests/test_setup_env.py \
    samples/post-training/tests/test_prepare.py \
    samples/post-training/tests/test_torchrun_smoke.py \
    samples/post-training/tests/test_smoke_test_slurm.py \
    samples/post-training/tests/test_triton_per_rank_wrap.py \
    samples/post-training/tests/test_checkpoint_setup_consistency.py
  ```
  `test_imports_clean.py` is the redaction smoke test — it catches vendored-tree regressions that
  re-introduce internal strings, and override mistakes that hardcode them. Run a single test file
  the normal pytest way: `python -m pytest samples/post-training/tests/test_prepare.py -k <name>`.
- Release-tree tests (inside `post-training/`, uses `just`, not raw `uv`/`pytest` — see
  `post-training/justfile`):
  ```bash
  cd post-training
  just test-cpu           # CPU-only test suite
  just test-gpu           # GPU suite, runs at 1 GPU then MAX_GPUS (8, or 4 on aarch64)
  just test-single <name> # one test, with --manual --capture=no
  just pyrefly            # type checking (pyrefly, not mypy/pyright)
  just lint                # pre-commit (ruff format + check, etc.)
  ```
  Remember: don't fix bugs found here by editing `post-training/` in place — surface them instead.
- `samples/post-training` itself uses `ruff` (line-length 100, `select = ["E","F","W","I","B","UP","SIM"]`)
  and `pyright` (standard mode); the vendored `../../post-training` tree is excluded from both.

### Formatting/linting (per CONTRIBUTING.md)

```bash
python -m ruff format <changed-python-paths>
python -m ruff check <changed-python-paths>
```

## Config composition pattern (Hydra)

Training configs are Hydra, registered via `ConfigStore`. The sample's `configs/config.py` is the
`--config=` entry point passed to the vendored `scripts/train.py`; importing it has two
side effects worth knowing about when debugging "experiment not found" errors:

1. It imports the vendored `causal_cosmos2/config.py` (or `self_forcing/config.py` for E3), which
   calls `import_all_modules_from_package("omnidreams.experiments", reload=True)` and registers the
   release-side L0/L1b/L2a experiments.
2. It then imports the sample-side experiment override (`configs/exp_pai_nurec_sv_hdmap.py`) and
   registers it under its own `job.name`, making `--experiment=exp_pai_nurec_sv_hdmap` resolve.

Never hardcode the dataset path in `samples/post-training/` — the canonical location is documented
in `QUICKSTART.md` and populated by `setup_env.sh`/`prepare.py`; point elsewhere only via the Hydra
override `dataloader_train.data_root=/abs/path`.

Key Hydra overrides you'll pass on the CLI (see `QUICKSTART.md#common-hydra-overrides` for the full
table): `trainer.max_iter`, `checkpoint.save_iter`, `model.config.fsdp_shard_size` (must divide world
size), `model_parallel.context_parallel_size` (must divide world size; increase this before FSDP
when scaling out), `dataloader_train.repeat_factor`, `job.name`. Hydra takes the *last* value when a
key repeats, so trailing overrides win over the launcher's defaults.

## Environment variables that matter

Everything derives from `OMNI_CACHE_DIR` via `samples/post-training/_env.sh`. Full reference tables
live in `samples/post-training/QUICKSTART.md` and `post-training/docs/setup.md` — read those before
guessing at a fix. Highlights that cause the most confusing failures:

- HF auth is read from **`$HF_HOME/token`**, a file — the `HF_TOKEN` env var is silently ignored by
  the runtime.
- `CUDA_HOME` / `LD_LIBRARY_PATH` must point into the venv's `nvidia/*/lib` wheels for
  `transformer_engine` to `dlopen()` CUDA libs — `_env.sh` wires this once the venv exists.
- `TRITON_CACHE_BASE` must be per-rank (not just per-job) on shared filesystems (Lustre/NFS), or
  ranks race on `os.replace()`. Always launch through `triton_per_rank_wrap.sh` — don't invoke
  `torchrun` directly, it appends `_${LOCAL_RANK}`.
- `WANDB_MODE=disabled` — required for E3 (self-forcing wires up `wandb_dmd`).
- `NPROC` (default 8, minimum 8), `MASTER_PORT` (default 12341).

## Hard rules (from `skills/run-post-training-sample/SKILL.md`)

1. Don't bypass `triton_per_rank_wrap.sh` — it defeats a real Lustre `os.replace` race.
2. Don't add/modify dataset path strings in `samples/post-training/` beyond what's already
   documented in `QUICKSTART.md` — the path is mid-relocation; reduce duplication, don't add it.
3. Don't `git push --force` on shared branches; don't skip git hooks.

## Licensing

Apache-2.0 repo-wide (see `REUSE.toml`, `LICENSE`, `NOTICE`). Vendored/third-party code must retain
its upstream license header plus a stacked NVIDIA `SPDX-FileCopyrightText` line — never relicense
vendored files. Contributions require DCO sign-off (`git commit -s`); see `CONTRIBUTING.md`.

# Experiment log — E5 static-recon teacher

One section per run, newest last. Paths are on the SR008 cluster:
`CKPT=/home/jovyan/users/shirokov/omni-dreams-cache/imaginaire4-output/cosmos_v2_causal_av/omnidreams`,
`DATA=/home/jovyan/datasets/autonomous_vision/omnidreams_av2`.

Template:

```
## expN — <one-line purpose>
- commit / job.name / Hydra experiment
- init checkpoint
- data
- compute: nodes x GPUs, FSDP / CP / DP
- recipe: lr, hint_lr_multiplier, static / text dropout, max_iter, cycle, save / val cadence
- changes vs previous
- result (what was observed, where: val strips, infer_val)
- conclusions / next
```

---

## exp1 — add the static-recon hint branch to the L1b teacher

- **commit:** `27b20b9` (cluster checkout `29d5235` = same tree, minus `JOB_NAME_E4` in
  `train_e5.sh`)
- **job.name:** `argo_front_10fps_static_recon_teacher_v2`
- **Hydra experiment:** `teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae`
- **init:** L1b teacher (`S3_URI_L1B_TEACHER`), static-recon branch zero-init + `HintBranchWarmStart`
  scale 0.01
- **data:** `$DATA/{train,val}` with **broken hdmap**: hdmap clips had 8 extra leading frames
  and 205 extra px at the bottom, so hdmap was desynced from video / static_recon
- **compute:** 4 nodes x 8 A100 = 32 GPUs, FSDP 8, CP 8, DP 4
- **recipe:** lr 3e-5, `hint_lr_multiplier` 20, static dropout 0.1, text dropout 1.0,
  704x1280, max_iter 30k, cosine cycle 30k, save 2000, val 1000
- **ran:** 2026-09-04 17:00 → stopped around iter 7000 (2026-09-05 16:00), ~2h53m / 1k iter.
  Last checkpoint `iter_000006000`.
- **result:** good overall; static-recon visibly used by the model. Conditionings are
  desynced in generations, attributed to the broken hdmap data.
  `[static-hint]` val gain: +0.8% (1k), +1.1% (2k), +1.6% (3k), −0.2% (4k), −8.1% (5k),
  −13.6% (6k). From 4k on, val_flow_loss with the hint grows while no_static stays flat.
- **conclusions:** recipe is kept. Fix the data and continue from these weights (exp2).

## exp2 — exp1 recipe on fixed hdmap, continued from exp1 weights

- **commit:** see `git log -- experiments/LOG.md run_jobs/train_e5.sh` (commit "exp2: ...")
- **job.name:** `argo_front_10fps_static_recon_teacher_exp2`
- **Hydra experiment:** same as exp1
- **init:** model weights only from `$CKPT/argo_front_10fps_static_recon_teacher_v2/checkpoints/<latest_checkpoint.txt>`
  (`iter_000006000` at launch time); optimizer / scheduler / iteration fresh
  (`load_training_state=False`). Warm start is a no-op on the already-trained branch.
- **data:** same paths, hdmap fixed in place (verified by ffprobe: hdmap / video / static_recon
  have equal frame counts, hdmap and video 1550x1842)
- **compute:** 3 nodes x 8 A100 = 24 GPUs, FSDP 8, CP 8, DP 3 (global batch −25% vs exp1)
- **recipe:** as exp1, except `hint_lr_multiplier` 10 (CLI override in `train_e5.sh`)
- **changes vs exp1:** fixed hdmap data; init from exp1; 24 GPUs; hint lr x10 instead of x20
- **result:** TBD
- **conclusions:** TBD

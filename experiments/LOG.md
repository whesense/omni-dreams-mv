# Experiment log — E5 static-recon teacher

## exp1 — static-recon hint branch on the L1b teacher

- commit `27b20b9`, job `argo_front_10fps_static_recon_teacher_v2`
- experiment `teacher_cosmos2_2B_single_view_t24_hdmap_static_recon_vae`
- init: L1b teacher; static-recon branch zero-init + warm start (scale 0.01)
- data: `omnidreams_av2/{train,val}`, hdmap broken (+8 leading frames, +205 px at the bottom)
- compute: 32 GPUs (4x8), FSDP 8, CP 8, DP 4
- recipe: lr 3e-5, hint_lr_multiplier 20, static dropout 0.1, text dropout 1.0, 704x1280,
  max_iter 30k, cycle 30k
- ran to ~7k iter, last checkpoint 6k
- result: static-recon is used by the model; conditionings desynced because of the hdmap data

## exp2 — exp1 recipe on fixed hdmap, init from exp1

- commit `a2f77f2`, job `argo_front_10fps_static_recon_teacher_exp2`
- experiment: same as exp1
- init: exp1 weights from its latest checkpoint (`iter_000006000`); optimizer, scheduler and
  iteration start from zero
- data: same paths, hdmap fixed (frame count and resolution match video)
- compute: 24 GPUs (3x8), FSDP 8, CP 8, DP 3
- recipe: as exp1, hint_lr_multiplier 10
- result: —

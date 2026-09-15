import client_lib

REGION = "SR008"
INSTANCE_TYPE = "a100plus.1gpu.80vG.12C.244G"
# infer_e5_scale.sh inherits infer_e5.sh's single-node, CP=1 launch (TORCHRUN_NPROC=1):
# one full-block T=24 generation fits on a single GPU, and the sweep is serial over
# scales. One worker; more would just re-render the same clips.
N_WORKERS = 1
BASE_IMAGE = "cr.ai.cloud.ru/5abd3ca5-ad02-487c-8516-197be6c1b5ac/omnidreams:v2"

# With/without static-hint compare for E5: same clip twice (scale 0 and 1), identical
# seed / guidance / steps. Output strip per scene:
#   GT | HD-map | static-recon | without static hint | with static hint
# written to <job_dir>/infer_scale_sweep/scalesweep_*.mp4.
#
# Inference-only (hint_scales is a plain float on the net) — safe against a checkpoint
# of a training job still in flight. Defaults to the newest checkpoint.
#
# Knobs (STATIC_SCALES, SAMPLE_INDICES, GUIDANCE, CKPT_ITER, ...) are defaulted inside
# infer_e5_scale.sh — edit them there, not here. mpirun does NOT run `script` through a
# shell: a `VAR=value bash ...` prefix fails with "unable to find the specified
# executable file". Keep `script=` a single clean command.
job = client_lib.Job(
  base_image=BASE_IMAGE,
  script="bash /home/jovyan/users/shirokov/omni-dreams-mv/run_jobs/infer_e5_scale.sh",
  region=REGION,
  instance_type=INSTANCE_TYPE,
  n_workers=N_WORKERS,
  type="binary",
  processes_per_worker=1,
  job_desc="AV: omni-drive E5 static-hint with/without compare",
)

print(job.submit())

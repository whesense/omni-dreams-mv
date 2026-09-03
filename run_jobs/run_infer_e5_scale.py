import client_lib

REGION = "SR008"
INSTANCE_TYPE = "a100plus.8gpu.80vG.96C.1456G"
# infer_e5_scale.sh inherits infer_e5.sh's single-node, CP=1 launch (TORCHRUN_NPROC=1):
# one full-block T=24 generation fits on a single GPU, and the sweep is serial over
# scales. One worker; more would just re-render the same clips.
N_WORKERS = 1
BASE_IMAGE = "cr.ai.cloud.ru/5abd3ca5-ad02-487c-8516-197be6c1b5ac/omnidreams:v2"

# Static-recon strength sweep: the same clip rendered once per value of the
# static-recon branch's conditioning scale (identical seed / guidance / steps), so
# "the background barely comes from static" can be attributed to either a quiet
# branch or a weak one — without retraining anything. Output is one labelled strip
# per scene: GT | HD-map | static-recon | generated x0 | x1 | x2 | x3, written to
# <job_dir>/infer_scale_sweep/scalesweep_*.mp4.
#
# The scale is inference-only (a plain float attribute on the net, not a parameter),
# so this is safe to run against a checkpoint of a training job still in flight.
# By default it renders the *newest* checkpoint, not infer_e5.sh's iter_10000 pin.
#
# Knobs (STATIC_SCALES, SAMPLE_INDICES, GUIDANCE, CKPT_ITER, ...) are defaulted inside
# infer_e5_scale.sh — edit them there, not here. Same reason as run_infer_e5.py: mpirun's
# job launcher does NOT run `script` through a shell, it tokenizes the string and execs
# the first token, so a `VAR=value bash ...` prefix fails with "mpirun was unable to find
# the specified executable file". Keep `script=` a single clean command.
#
# Note the render reads the NFS checkout, not the baked image copy: infer_e5.sh puts
# ${OMNI_ROOT}/post-training on PYTHONPATH, so the hint-scale support in
# MinimalV1LVGDiTHdmapConcat is picked up from this tree. If it ever isn't, the run
# fails loudly ("net has no `hint_scales`") rather than silently rendering identical panels.
job = client_lib.Job(
  base_image=BASE_IMAGE,
  script="bash /home/jovyan/users/shirokov/omni-dreams-mv/run_jobs/infer_e5_scale.sh",
  region=REGION,
  instance_type=INSTANCE_TYPE,
  n_workers=N_WORKERS,
  type="binary",
  processes_per_worker=1,
  job_desc="AV: omni-drive E5 static-recon conditioning-scale sweep",
)

print(job.submit())

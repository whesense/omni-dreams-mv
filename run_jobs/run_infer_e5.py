import client_lib

REGION = "SR008"
INSTANCE_TYPE = "a100plus.8gpu.80vG.96C.1456G"
# infer_e5.sh is single-node torchrun (no MPI multi-node barrier like
# train_e5.sh) — one worker is enough; more would just render the same
# samples redundantly.
N_WORKERS = 1
BASE_IMAGE = "cr.ai.cloud.ru/5abd3ca5-ad02-487c-8516-197be6c1b5ac/omnidreams:v2"

# Leave both empty to let infer_e5.sh auto-pick the latest checkpoint under
# its own default JOB_DIR/checkpoints (which already matches the E5 training
# path on this cluster:
# .../omni-dreams-cache/imaginaire4-output/cosmos_v2_causal_av/omnidreams/argo_front_10fps_static_recon_teacher/checkpoints/).
# Set CKPT_ITER to pin a specific iteration (e.g. 10000 -> iter_000010000,
# 9-digit padding per predict2/checkpointer/dcp.py's f"iter_{iteration:09}"),
# or CKPT_PATH for a fully custom checkpoint location — CKPT_PATH wins if
# both are set.
CKPT_ITER = ""
CKPT_PATH = ""

# infer_e5.sh itself now defaults to this scan mode (COMPARE_STATIC_RECON=1 there too), so
# these three only need editing if you want a different range or want to go back to the
# plain single-sample render (COMPARE_STATIC_RECON = False below). For each sample in
# [SAMPLE_INDEX, SAMPLE_INDEX+NUM_COMPARE_SAMPLES), generates it twice (with/without
# control_input_static_recon, same seed) and saves one gt+with+without stacked video per
# sample instead of the normal infer_sample_* output.
COMPARE_STATIC_RECON = True
SAMPLE_INDEX = 0
NUM_COMPARE_SAMPLES = 20

env_vars = {}
if CKPT_PATH:
    env_vars["CKPT_PATH"] = CKPT_PATH
elif CKPT_ITER:
    env_vars["CKPT_ITER"] = CKPT_ITER
env_vars["COMPARE_STATIC_RECON"] = "1" if COMPARE_STATIC_RECON else "0"
env_vars["SAMPLE_INDEX"] = str(SAMPLE_INDEX)
env_vars["NUM_COMPARE_SAMPLES"] = str(NUM_COMPARE_SAMPLES)

env_prefix = "".join(f"{k}={v} " for k, v in env_vars.items())

job = client_lib.Job(
  base_image=BASE_IMAGE,
  script=f"{env_prefix}bash /home/jovyan/users/shirokov/omni-dreams-mv/run_jobs/infer_e5.sh",
  region=REGION,
  instance_type=INSTANCE_TYPE,
  n_workers=N_WORKERS,
  type="binary",
  processes_per_worker=1,
  job_desc="AV: omni-drive E5 bidirectional teacher static-recon render (hdmap)",
)

print(job.submit())

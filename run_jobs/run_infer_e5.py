import client_lib

REGION = "SR008"
INSTANCE_TYPE = "a100plus.8gpu.80vG.96C.1456G"
# infer_e5.sh is single-node torchrun (no MPI multi-node barrier like
# train_e5.sh) — one worker is enough; more would just render the same
# samples redundantly.
N_WORKERS = 1
BASE_IMAGE = "cr.ai.cloud.ru/5abd3ca5-ad02-487c-8516-197be6c1b5ac/omnidreams:v2"

# All run knobs (CKPT_ITER, COMPARE_STATIC_RECON, SAMPLE_INDEX, NUM_COMPARE_SAMPLES, ...)
# are defaulted directly inside infer_e5.sh now, not passed from here. mpirun's job
# launcher does NOT run `script` through a shell — it tokenizes the string and execs the
# first token directly — so a `VAR=value bash ...` shell-style env-var prefix from Python
# breaks with "mpirun was unable to find the specified executable file" (it tries to exec
# "VAR=value" as the binary). Edit the defaults in infer_e5.sh itself to change behavior;
# keep this script's `script=` a single clean command.
job = client_lib.Job(
  base_image=BASE_IMAGE,
  script="bash /home/jovyan/users/shirokov/omni-dreams-mv/run_jobs/infer_e5.sh",
  region=REGION,
  instance_type=INSTANCE_TYPE,
  n_workers=N_WORKERS,
  type="binary",
  processes_per_worker=1,
  job_desc="AV: omni-drive E5 bidirectional teacher static-recon render (hdmap)",
)

print(job.submit())

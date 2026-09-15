import client_lib
import sys

REGION = "SR008"
INSTANCE_TYPE = "a100plus.8gpu.80vG.96C.1456G"
# exp2: 3 nodes x 8 = 24 GPUs (exp1 ran on 4). FSDP=8 and CP=8 both divide 24; DP drops 4 -> 3.
N_WORKERS = 3
BASE_IMAGE = "cr.ai.cloud.ru/5abd3ca5-ad02-487c-8516-197be6c1b5ac/omnidreams:v2"

job = client_lib.Job(
  base_image=BASE_IMAGE,
  script="bash /home/jovyan/users/shirokov/omni-dreams-mv/run_jobs/train_e5.sh",
  region=REGION,
  instance_type=INSTANCE_TYPE,
  n_workers=N_WORKERS,
  type="binary",
  processes_per_worker=1,
  job_desc="AV: omni-drive E5 bidirectional teacher static-recon mid-train (hdmap) exp2",
)

print(job.submit())

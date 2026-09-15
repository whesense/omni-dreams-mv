# HD-Map Conditioning in OmniDreams — Technical Notes

## Summary

HD-map conditioning is a per-camera, RGB-space raster **video** (bbox/lane/scenario overlay
rendered from the NuRec simulation), temporally and spatially aligned frame-for-frame with the
driving RGB video — not a vector/polyline/BEV tensor. It is encoded through the **same** video VAE
tokenizer used for the RGB frames (no bespoke map encoder), then fused into the DiT via a **second,
independently-initialized `PatchEmbed`** whose output is **added elementwise** to the main video
token embedding before the transformer blocks — a ControlNet-lite additive adapter, not
cross-attention and not channel-concatenation. This is shared identically across the causal student
(E1), bidirectional teacher (E2), and self-forcing distillation (E3) release experiments.

## Key moments (file:line reference index)

| # | What | Where |
|---|------|-------|
| 1 | HD-map is a **rendered RGB raster video** per camera, not vectors/BEV tensors | `post-training/omnidreams/_src/omnidreams/datasets/local_multiview.py:11-16` |
| 2 | Dataset packs it as `sample["control_input_hdmap_bbox"]`, shape `[C,T,H,W]` uint8 | `local_multiview.py:270`, `post-training/omnidreams/_src/predict2_multiview/datasets/multiview.py:316` |
| 3 | Control key naming convention `world_scenario_<camera>` (webdataset shards) | `post-training/omnidreams/_src/omnidreams/configs/causal_cosmos2/defaults/dataloader.py:33-35` |
| 4 | No dedicated "HD-map VAE" — reuses the **same** video tokenizer as RGB | `post-training/omnidreams/_src/omnidreams/models/joint_causal_cosmos_model_hdmap.py:57-66`, base `encode()` at `post-training/omnidreams/_src/predict2/models/text2world_model.py:971-973` |
| 5 | `hdmap_process_method` config: `"vae_encoding"` (release default) vs `"pixel_shuffle"` (space-to-depth, no VAE) | `joint_causal_cosmos_model_hdmap.py:37-91` |
| 6 | Fusion into DiT = **second `PatchEmbed` branch, summed elementwise** into the video token embedding (ControlNet-lite additive adapter, not concat/cross-attn) | `post-training/omnidreams/_src/omnidreams/networks/causal_cosmos_hdmap.py:44-60,204-212,378-386`; teacher net `minimal_v1_lvg_dit_hdmap.py:38-51,103-108` |
| 7 | `additional_concat_ch=16` = channel width of the extra patch-embed input (matches VAE latent channels) | `post-training/omnidreams/experiments/causal/release.py:92,206`; `self_forcing/release.py:93,102,110` |
| 8 | Optional zero-init (`additional_init_method="zero_init"`) makes the hdmap branch a no-op at training start, classic ControlNet trick | `causal_cosmos_hdmap.py:57-60,70-76` |
| 9 | MV/crossview variant adds an optional learnable **zero-initialized scalar gate** (`use_control_gate`) on the additive term — not used by E1/E2/E3 | `post-training/omnidreams/_src/omnidreams/networks/causal_crossview_hdmap_cosmos.py:34,49-60` |
| 10 | `"loc6"` in experiment names = `local_attn_size=6` (causal local-attention/KV-cache window), **not** camera count or pose dims | `post-training/omnidreams/experiments/self_forcing/release.py:77-94`; consumers at `causal_cosmos.py:78,92,113,279,329-330` and `joint_causal_cosmos_model.py:539-549` |
| 11 | `"vae_encode"` in experiment names = `hdmap_process_method="vae_encoding"` | same release.py files |
| 12 | Sample-layer wiring: `exp_pai_nurec_sv_hdmap` clones E1's config (`COSMOS2_2B_DF_HDMAP_VAE_CHUNK2`) under a new job name | `samples/post-training/configs/exp_pai_nurec_sv_hdmap.py:28-46` |
| 13 | Data-root layout expected on disk | `samples/post-training/README.md:178-207`, `samples/post-training/prepare.py:33-38` |

## 1. Data representation

HD-map ("hdmap") is a **pre-rendered RGB video** (bbox/lane/scenario overlay), temporally aligned
with the RGB camera video, same H×W, same frame count, stored per-camera as a second `.mp4` next
to the RGB clip.

**On disk (sample layer):**
- `post-training/data/{video,hdmap,caption}/<camera_key>/<scene-uuid>.mp4|.txt` — see
  `samples/post-training/README.md:189-207` and docstring in
  `post-training/omnidreams/_src/omnidreams/datasets/local_multiview.py:11-16`.
- Source (HuggingFace PAI-NuRec) layout is `<uuid>/<camera_key>_rgb.mp4`,
  `<camera_key>_hdmap.mp4`, `<camera_key>_prompt.txt` — `samples/post-training/prepare.py:33-38`.
  `prepare.py` (invoked by `setup_env.sh`) symlinks these into the per-camera tree above.

**Dataset classes:**
- `LocalMultiviewVideoDataset` (`post-training/omnidreams/_src/omnidreams/datasets/local_multiview.py:48`)
  — map-style `Dataset` used by the sample; decodes the RGB window via `extract_frames`, and if
  `camera_control_key_mapping` is set, decodes the matching hdmap window
  (`local_multiview.py:226-229`) and packs it as `sample["control_input_hdmap_bbox"]` shaped
  `c t h w` via `rearrange(..., "t c h w -> c t h w")` (`local_multiview.py:270`).
- Webdataset variant: `ExtractFramesAndCaptions`/multiview.py analog at
  `post-training/omnidreams/_src/predict2_multiview/datasets/multiview.py:265-316` (same logic,
  tar-shard `.mp4` bytes instead of local files) and
  `post-training/omnidreams/_src/omnidreams/datasets/multiview.py:527-580` (release variant with
  rejection sampling). Both produce the identical `control_input_hdmap_bbox` key with shape
  `[C=3, T, H, W]`, uint8, alongside `video`, `ai_caption`, `view_indices`, `fps`, `chunk_index`,
  `frame_indices`, `padding_mask`, etc.
- Control-key naming: `DEFAULT_CONTROL_KEY_MAPPING` in
  `post-training/omnidreams/_src/omnidreams/configs/causal_cosmos2/defaults/dataloader.py:33-35`
  maps each camera to a webdataset key `world_scenario_<camera_name>` — i.e. the hdmap video is
  rendered from the "world scenario" (simulated NuRec reconstruction), not a real HD-map polyline.
- `AddControlInputHdmapBbox` augmentor
  (`post-training/omnidreams/_src/transfer2/datasets/augmentors/control_input.py:497-522`) is a
  passthrough that just renames the decoded control tensor into `control_input_hdmap_bbox`.
- `AugmentationConfig.camera_control_key_mapping`
  (`post-training/omnidreams/_src/predict2_multiview/datasets/multiview.py:439`) is the toggle:
  `None` ⇒ no hdmap loaded; a dict ⇒ hdmap required and validated frame-count/fps-consistent with
  RGB (`local_multiview.py:537-540`).

So at the dataloader boundary, HD-map conditioning is a **raw RGB-space raster video**, uint8 in
`[0,255]`, one per camera, temporally/spatially aligned 1:1 with the driving RGB video.

## 2. Model conditioning mechanism

There is **no separate "HD-map VAE"** — the same Wan2.1 video tokenizer that encodes the RGB
frames (`wan2pt1_tokenizer_hf`) is reused to encode the hdmap raster into the same 16-channel
latent space, then that latent is fused into the DiT via a **second patch-embedding branch that's
added (not concatenated) into the token stream** — effectively a lightweight ControlNet-style
additive adapter, not cross-attention.

Pipeline, concretely:

1. **VAE-encode the hint** — `CausalJointCosmosModelHdmap.get_data_and_condition`
   (`post-training/omnidreams/_src/omnidreams/models/joint_causal_cosmos_model_hdmap.py:37-91`,
   config class `CausalJointCosmosModelHdmapConfig:22-27`):
   - `hdmap_process_method="vae_encoding"` (the release default): normalizes hdmap to `[-1,1]`
     (`process_hint_value`, line 37-48) then calls `self.encode(control_input)` — i.e.
     `self.tokenizer.encode(state) * self.sigma_data` (inherited `encode()` in
     `post-training/omnidreams/_src/predict2/models/text2world_model.py:971-973`) — the **same
     tokenizer instance used for RGB**. Result overwrites
     `data_batch["control_input_hdmap_bbox"]` in-place with a 16-channel latent tensor
     `[B,16,T,H,W]`.
   - Alternative `hdmap_process_method="pixel_shuffle"` path (lines 68-87) instead does an 8×8
     space-to-depth pixel-unshuffle of the raw RGB hdmap (no VAE) — not used by the three release
     experiments, but present as a config option.
   - Identical logic is duplicated for the self-forcing (DMD) model in
     `DMDSelfForcingModelHDMap.get_data_and_condition`
     (`post-training/omnidreams/_src/omnidreams/self_forcing/self_forcing_dmd_hdmap.py:22-94`) and
     its multi-view sibling `self_forcing_dmd_mv_hdmap.py`.

2. **Conditioner passthrough** — the hint is carried through as a first-class `Condition` field,
   not dropped: `MultiViewConditionCausal.control_input_hdmap_bbox`
   (`post-training/omnidreams/_src/omnidreams/configs/causal_cosmos2/defaults/conditioner.py:29-33`),
   broadcast/split for context-parallel training at lines ~95-110, and registered into the
   conditioner config as
   `MultiViewCausalConditionerPerViewDropoutHdmapConfig.control_input_hdmap_bbox =
   L(ReMapkey)(input_key="control_input_hdmap_bbox", output_key="control_input_hdmap_bbox",
   dropout_rate=0.0)` (`conditioner.py:175-186`) — note dropout is `0.0`, i.e. the hdmap condition
   is never CFG-dropped (unlike text, which has `dropout_rate=0.2`).

3. **Network-level additive fusion** — `CosmosCausalHdmapDiT`
   (`post-training/omnidreams/_src/omnidreams/networks/causal_cosmos_hdmap.py`), the single-view
   causal-student/E1/E3-student network:
   - `additional_patch_embedding = PatchEmbed(in_channels=additional_concat_ch,
     out_channels=model_channels, ...)` built in `__init__` (lines 44-60), a **second,
     independent `PatchEmbed`** parallel to the main `x_embedder`.
   - In `_forward_train`/`_forward_inference` (lines 204-212 and 378-386):
     `x_B_T_H_W_D = self.x_embedder(x_B_C_T_H_W); addition_x_B_T_H_W_D =
     self.additional_patch_embedding(control_input_hdmap_bbox); x_B_T_H_W_D = x_B_T_H_W_D +
     addition_x_B_T_H_W_D`. So the hdmap latent is patch-embedded through its **own** learned
     projection and **summed elementwise** into the video token embedding before the DiT
     transformer blocks (no cross-attention, no channel-concat pre-patchify).
   - `additional_init_method`: `"random_init"` or `"zero_init"` (zero-initializes the extra
     patch-embed weights so training starts as a no-op — classic ControlNet-style zero-init,
     `_zero_init_additional_patch_embedding`, lines 70-76).
   - Same exact pattern in `MinimalV1LVGDiTHdmapConcat` (bidirectional teacher net,
     `post-training/omnidreams/_src/omnidreams/networks/minimal_v1_lvg_dit_hdmap.py:38-51,103-108`)
     — despite the class name containing "Concat," the fusion is additive, not concatenative
     (channel concat is used only for the separate `condition_video_input_mask` channel, unrelated
     to hdmap).
   - Multi-view crossview variant `CausalCrossViewCosmosDiTHDMapConcat`
     (`post-training/omnidreams/_src/omnidreams/networks/causal_crossview_hdmap_cosmos.py:28-60,179-183`)
     adds an optional **learnable scalar gate** (`use_control_gate`,
     `self.control_gate = nn.Parameter(torch.zeros(1))`, zero-initialized) that could scale the
     additive hdmap term — this MV/gated variant isn't used by E1/E2/E3 (which are single-view),
     but exists in the vendored tree.

4. **`additional_concat_ch=16`** is the config knob controlling the channel width of this extra
   patch-embed input — it matches the tokenizer's latent channel count (16), confirming the hdmap
   branch consumes VAE latents, not raw pixels, in the release recipes.

## 3. Config wiring — per experiment

Config-group chain for all three: `net` (adds `additional_patch_embedding`) × `model`
(`fsdp_hdmap`, wraps `CausalJointCosmosModelHdmap`/DMD-HDMap variant, sets
`preset_hint_keys=["control_input_hdmap_bbox"]`) × `conditioner`
(`..._per_view_dropout_hdmap`, adds the `control_input_hdmap_bbox` `ReMapkey`) ×
`data_train`/`data_val` (`video_local_720p_30fps_93frames_1view`, wires
`camera_control_key_mapping`).

- **E1 — `causal_cosmos2_2B_single_view_chunk2_t24_hdmap_vae`**
  (`post-training/omnidreams/experiments/causal/release.py:37-146`, class
  `COSMOS2_2B_DF_HDMAP_VAE_CHUNK2`):
  - `/net = cosmos_v2_2b_causal_hdmap` → `CosmosCausalHdmapDiT`
    (`causal_cosmos2/defaults/net.py:56-86,156-158`).
  - `/model = fsdp_hdmap` → `CausalJointCosmosModelHdmap` +
    `preset_hint_keys=["control_input_hdmap_bbox"]` (`causal_cosmos2/defaults/model.py:38-58`).
  - `/conditioner = video_prediction_multiview_causal_conditioner_per_view_dropout_hdmap`.
  - `model.config.hdmap_process_method="vae_encoding"`, `hdmap_selection_mode="all"`,
    `model.config.net.additional_concat_ch=16` (release.py:84-92).
  - Causal student config: `num_frame_per_block=2` (chunk2), `state_t=24`,
    `max_latent_frames_per_gpu=24`, `split_cp_in_model=False`, `context_parallel_size=4`.
  - Checkpoint resume: `load_path=S3_URI_L2A_STUDENT_INIT` (student-init ancestry).

- **E2 — `teacher_cosmos2_2B_single_view_t24_hdmap_vae`** (`release.py:152-264`, class
  `TEACHER_COSMOS2_2B_HDMAP_VAE`):
  - `/net = cosmos_v1_2B_hdmap` → `MinimalV1LVGDiTHdmapConcat` (bidirectional,
    `causal_cosmos2/defaults/net.py:120-160`).
  - Same `/model=fsdp_hdmap`, same conditioner override.
  - `num_frame_per_block=24` (= `state_t`, i.e. full-block/bidirectional, not causal-chunked),
    `split_cp_in_model=True`, `context_parallel_size=8`.
  - `load_path=S3_URI_L1B_TEACHER`.

- **E3 — `cosmos_v2_2b_SF_res720p_fps30_i2v_hdmap_chunk2_vae_encode_loc6_release`**
  (`post-training/omnidreams/experiments/self_forcing/release.py:40-197`, class
  `COSMOS2_2B_SF_RES720P_FPS30_I2V_HDMAP_CHUNK2_VAE_ENCODE_LOC6`):
  - `/model = fsdp_hdmap` (self-forcing defaults) → `DMDSelfForcingModelHDMap`/
    `DMDSelfForcingModelHDMapConfig` (`self_forcing/defaults/model.py:33-46`, impl
    `self_forcing_dmd_hdmap.py`).
  - `/net = cosmos_v2_2b_causal_hdmap` (student, `CosmosCausalHdmapDiT`); `/net_real_score =
    /net_fake_score = cosmos_v1_2B_hdmap` (teacher net, `MinimalV1LVGDiTHdmapConcat`, used only as
    DMD score functions).
  - `additional_concat_ch=16` set independently on `net`, `net_real_score`, `net_fake_score`
    (lines 92-116) — all three nets get the hdmap adapter.
  - `net.local_attn_size=6` — **this is the "loc6" in the experiment name** (see §4).
  - `model_type="i2v"`, `i2v_zero_latent_condition=True`, `num_frame_per_block=2` (chunk2),
    `context_parallel_size=1`.
  - Distillation parents resolved via checkpoint registry: `net_ckpt=S3_URI_L2A_STUDENT_INIT`
    (E1's output), `net_real_score_ckpt=net_fake_score_ckpt=S3_URI_L1B_TEACHER` (E2's output) —
    i.e. E3 literally chains E1+E2, matching the pipeline description in `CLAUDE.md`.

- **Sample-side override** — `samples/post-training/configs/exp_pai_nurec_sv_hdmap.py:28-46`
  imports `COSMOS2_2B_DF_HDMAP_VAE_CHUNK2` (E1's config object) as `_base` and clones it under
  `job.name="exp_pai_nurec_sv_hdmap"` (dict-merge, not attribute override, to avoid a `job` kwarg
  collision), leaving `dataloader_train.repeat_factor` unset so `torchrun_smoke.sh` can inject
  `repeat_factor=200` as a CLI Hydra override for all three experiments uniformly.
  `samples/post-training/configs/config.py:32-42` is the actual entry point: it imports the
  vendored `causal_cosmos2/config.py` (triggering
  `import_all_modules_from_package("omnidreams.experiments", reload=True)`, which registers
  E1/E2/E3 into Hydra's `ConfigStore`), then registers this sample override on top.

## 4. What "loc6" and "vae_encode" actually mean

- **`vae_encode`** = `hdmap_process_method="vae_encoding"` (§2) — the hdmap raster is run through
  the shared video tokenizer, not a bespoke map-specific encoder.
- **`loc6` is *not* a location/camera/pose count** — it is `local_attn_size=6`, the **local
  (windowed) self-attention / KV-cache size** for the causal student's block-causal attention, set
  explicitly in the E3 config comment: *"chunk2 self-forcing distillation, local attention window
  of 6"* (`post-training/omnidreams/experiments/self_forcing/release.py:77-94`,
  `net=dict(local_attn_size=6, ...)`). Consumption sites:
  - `CosmosCausalDiT.local_attn_size`
    (`post-training/omnidreams/_src/omnidreams/networks/causal_cosmos.py:78,92,113,279,329-330`)
    — restricts attention (and its causal mask/window) to the last `local_attn_size` latent
    frames.
  - `_initialize_kv_cache` in `joint_causal_cosmos_model.py:539-549` and
    `joint_causal_cosmos_mv_model.py:448-466`: `kv_cache_size = frame_seq_length *
    local_attn_size` (falls back to `frame_seq_length * max_latent_frames_per_gpu` if
    `local_attn_size==-1`, i.e. global attention) — this bounds the per-GPU KV cache used for
    autoregressive chunked inference.
  - Also consumed at `self_forcing_dmd.py:1372-1377`.
  - Corroborated by the pre-staged checkpoint name in
    `post-training/omnidreams/checkpoints_omnidreams.py:59,94`:
    `..._hdmap_chunk2_vae_encode_189f_loc6_sft_...` where `189f` = 189-frame teacher window and
    `loc6` = the same local-attention-window-6 setting, distinct numbers side by side, confirming
    `loc6` is unrelated to frame/camera counts.

## 5. Conceptual documentation pointers

- `samples/post-training/README.md:1-3,109-210` — top-level description ("Post-training fine-tune
  of the Cosmos2 single-view HDMap world model...") and the exact directory layout
  `data/{video,hdmap,caption}/<camera>/`.
- `samples/post-training/QUICKSTART.md:1,33,104,125-145,160-165,272` — conceptual framing:
  "generates photorealistic driving video from a single RGB frame + text prompt + per-frame
  HD-map/trajectory conditioning" (mirrored in root `CLAUDE.md:7-9`); explains the PAI-NuRec
  dataset's per-camera `RGB+HDMap+prompt` media, `prepare.py`'s file-presence-based
  trainable-scene filter, and per-camera glob defaults `OMNI_HF_DATA_INCLUDE='*_rgb.mp4
  *_hdmap.mp4 *_prompt.txt *.prompt.txt'` (QUICKSTART.md:272).
- `samples/post-training/prepare.py:16-38` — docstring detailing the exact per-scene source
  layout (`<camera_key>_hdmap.mp4`) mapped into the per-camera dataloader tree.
- `post-training/omnidreams/experiments/causal/release.py:24-36,148-151` and
  `post-training/omnidreams/experiments/self_forcing/release.py:24-37` — inline docstrings
  explicitly naming the mirrored internal recipe names and giving the L2a/L1b/L0 ancestry
  rationale used to justify the hdmap+VAE-encoding config choices.
- No standalone `docs/*.md` file in `post-training/docs/` mentions "hdmap" by name; the conceptual
  documentation lives in the sample-layer README/QUICKSTART and in code comments/docstrings as
  above.

## 6. Training usage: applied every batch, never dropped

**HD-map conditioning is applied on every training batch — it is never randomly dropped.**

- The hdmap signal enters the conditioner as a `ReMapkey` embedder:
  ```python
  control_input_hdmap_bbox=L(ReMapkey)(
      input_key="control_input_hdmap_bbox",
      output_key="control_input_hdmap_bbox",
      dropout_rate=0.0,
      dtype=None,
  )
  ```
  `post-training/omnidreams/_src/omnidreams/configs/causal_cosmos2/defaults/conditioner.py:178-182`
  (and the identical self-forcing conditioner config).
- None of the three release experiments (`causal/release.py`, `self_forcing/release.py`) override
  this `dropout_rate` for `control_input_hdmap_bbox`. Compare to **text**, which *is* dropped:
  `conditioner.text.dropout_rate=0.2` in both E1/E2 (`causal/release.py:100-103,214-218`) and
  forced to `0.0` only in E3 (`self_forcing/release.py:130-137`, since self-forcing distillation
  doesn't use CFG-style text dropout).
- Mechanically, dropout is per-embedder random masking used to build **condition vs.
  uncondition** branches for classifier-free guidance
  (`AbstractEmbModel.random_dropout_input`, `post-training/omnidreams/_src/predict2/conditioner.py:205-372`,
  orchestrated in `Conditioner.get_condition_uncondition` at lines ~505-516:
  `cond_dropout_rates[emb] = 0.0` for the conditional branch, `dropout_rates[emb] = <configured>`
  for the unconditional branch). Because hdmap's configured rate is `0.0` in every experiment,
  **both** the "condition" and "uncondition" branches retain the hdmap signal — i.e., HD-map is
  **not part of the CFG mechanism at all**; it behaves as an always-on, non-guided structural
  conditioning signal, distinct from text (which participates in CFG via its 0.2/0.0 dropout).
- This is orthogonal to the *other* form of conditioning randomness in these configs —
  `min_num_conditional_frames`/`max_num_conditional_frames`/`conditional_frames_probs` (e.g.
  `min_num_conditional_frames=0, max_num_conditional_frames=2` for E1/E2, `min=max=1` for E3's I2V
  setup) — which controls how many **ground-truth RGB frames** are used as the causal
  "first-frame" I2V condition (a different mechanism,
  `condition.set_video_condition(...)` in `joint_causal_cosmos_model_hdmap.py:148-167`). That
  randomization applies to the *video* conditioning frames, not to whether the hdmap raster itself
  is present.
- At the raw-data level there is also no sampling/omission logic for hdmap frames when
  `hdmap_process_method="vae_encoding"` — `hdmap_selection_mode="all"` is set in all three
  experiments, meaning every frame of the hdmap clip is encoded and fused (the
  `"first_frame"`/`"last_frame"` frame-subsampling modes only apply to the alternative, unused
  `"pixel_shuffle"` path, `joint_causal_cosmos_model_hdmap.py:74-81`).

**Net effect:** every training step (E1, E2, E3 alike) sees the hdmap-conditioned branch fully
populated and additively fused into the DiT tokens; the only "dropout" that exists at all in these
recipes targets the *text* embedding (and, in E1/E2, is CFG-style, disabled again in E3), never the
HD-map/trajectory signal.

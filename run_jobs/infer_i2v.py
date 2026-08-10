#!/usr/bin/env python3
"""Thin wrapper around inference_i2v with Hydra override support."""

from __future__ import annotations

import argparse
import os

import torch

from omnidreams._src.imaginaire.lazy_config import instantiate
from omnidreams._src.imaginaire.utils import distributed, log, misc
from omnidreams._src.imaginaire.visualize.video import save_img_or_video
from omnidreams._src.omnidreams.inference.inference_i2v import (
    I2VInference,
    NUM_CONDITIONAL_FRAMES_KEY,
    _DEFAULT_NEGATIVE_PROMPT,
)
from omnidreams._src.omnidreams.utils.model_loader import (
    load_model_from_checkpoint,
    load_model_state_dict_from_checkpoint,
)


def _resolve_dcp_model_path(ckpt_path: str) -> str:
    ckpt_path = str(ckpt_path)
    if ckpt_path.endswith(".pt"):
        return ckpt_path
    if ckpt_path.rstrip("/").endswith("/model"):
        return ckpt_path
    return os.path.join(ckpt_path, "model")


def _load_training_checkpoint(model, config, ckpt_path: str) -> None:
    ckpt_path = str(ckpt_path)
    if ckpt_path.endswith(".pt"):
        load_model_state_dict_from_checkpoint(
            model,
            config,
            ckpt_path,
            load_ema_to_reg=False,
        )
        return

    from omnidreams._src.omnidreams.checkpointer.dcp import (
        DefaultLoadPlanner,
        DistributedCheckpointerS3Auto,
        ModelWrapper,
        load,
    )

    model_path = _resolve_dcp_model_path(ckpt_path)
    log.info(f"Loading DCP checkpoint from {model_path}")
    checkpointer = DistributedCheckpointerS3Auto(config.checkpoint, config.job, callbacks=None, disable_async=True)
    model_wrapper = ModelWrapper(model, load_ema_to_reg=False)
    state_dict = model_wrapper.state_dict()
    storage_reader = checkpointer.get_storage_reader(model_path)
    load_planner = DefaultLoadPlanner(allow_partial_load=True)
    load(state_dict, storage_reader=storage_reader, planner=load_planner)
    model_wrapper.load_state_dict(state_dict)


class I2VInferenceWithOverrides(I2VInference):
    def __init__(
        self,
        experiment_name: str,
        ckpt_path: str,
        config_file: str = "omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py",
        context_parallel_size: int = 1,
        guidance: float = 5.0,
        shift: float = 5.0,
        num_sampling_steps: int = 35,
        seed: int = 1,
        experiment_opts: list[str] | None = None,
    ):
        self.experiment_name = experiment_name
        self.ckpt_path = ckpt_path
        self.config_file = config_file
        self.context_parallel_size = context_parallel_size
        self.guidance = guidance
        self.shift = shift
        self.num_sampling_steps = num_sampling_steps
        self.process_group = None

        if "RANK" in os.environ:
            self._init_distributed()

        misc.set_random_seed(seed=seed, by_rank=True)

        self.model, self.config = load_model_from_checkpoint(
            experiment_name=self.experiment_name,
            s3_checkpoint_dir=self.ckpt_path,
            config_file=self.config_file,
            load_ema_to_reg=False,
            instantiate_ema=False,
            cache_text_encoder=True,
            local_cache_dir=os.path.expanduser(
                os.getenv(
                    "IMAGINAIRE_CACHE_DIR",
                    f"{os.getenv('OMNI_CACHE_DIR', os.path.expanduser('~/.cache/omni-dreams'))}/imaginaire4-cache",
                )
            ),
            experiment_opts=experiment_opts or [],
            skip_load_model=True,
            skip_validation=True,
        )
        _load_training_checkpoint(self.model, self.config, self.ckpt_path)

        self.rank0 = True
        if self.context_parallel_size > 1:
            self.model.net.enable_context_parallel(self.process_group)
            self.rank0 = distributed.get_rank() == 0

        self.model.eval()
        self.model = self.model.to(dtype=torch.bfloat16)

        if hasattr(self.model, "net") and hasattr(self.model.net, "pos_embedder"):
            log.info("Resetting pos_embedder parameters to restore float32 precision after bf16 cast")
            self.model.net.pos_embedder.reset_parameters()
        else:
            log.warning("self.model.net.pos_embedder not available, skipping reset_parameters()")

        # Do NOT force split_cp_in_model=False here. It's a no-op for causal/
        # chunked checkpoints (E1: split_cp_in_model=False at training time —
        # CP is realized externally via the chunk-by-chunk generation loop,
        # enable_context_parallel() above is enough). But bidirectional
        # full-block checkpoints (E2/E5: num_frame_per_block == state_t,
        # split_cp_in_model=True at training time — see
        # post-training/omnidreams/experiments/causal/release.py:201,470)
        # have no chunk loop to split CP across externally; CP must be
        # realized inside the single full-block forward pass instead. Forcing
        # this to False for those checkpoints desyncs the per-rank tensor
        # shapes fed into pos_embedder (rope embedding concat failures like
        # "Expected size 128 but got size 192"). Leave it at whatever value
        # load_model_from_checkpoint already resolved from the experiment's
        # own training config.
        self.batch_size = 1
        self.generate_cnt = 0
        torch.cuda.empty_cache()


def parse_arguments() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Causal I2V inference with Hydra overrides")
    parser.add_argument("--experiment", type=str, required=True, help="Hydra experiment config name")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to checkpoint dir (iter_*/model) or consolidated .pt",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default="omnidreams/_src/omnidreams/configs/causal_cosmos2/config.py",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--context_parallel_size",
        type=int,
        default=8,
        help="Context parallel size (number of GPUs)",
    )
    parser.add_argument("--guidance", type=float, default=3.0, help="Classifier-free guidance scale")
    parser.add_argument("--shift", type=float, default=5.0, help="Shift parameter for diffusion")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second for output video")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument("--num_steps", type=int, default=35, help="Number of sampling steps")
    parser.add_argument("--num_conditional_frames", type=int, default=1, help="Number of conditional frames")
    parser.add_argument(
        "--use_negative_prompt",
        action="store_true",
        default=True,
        help="Use negative prompt for classifier-free guidance (default: True)",
    )
    parser.add_argument(
        "--no_negative_prompt",
        action="store_false",
        dest="use_negative_prompt",
        help="Disable negative prompt for classifier-free guidance",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=_DEFAULT_NEGATIVE_PROMPT,
        help="Custom negative prompt for classifier-free guidance",
    )
    parser.add_argument(
        "--input_is_train_data",
        action="store_true",
        help="Run on dataloader_train batches (set data_root via Hydra overrides after --)",
    )
    parser.add_argument("--save_root", type=str, default="results/causal_i2v", help="Output directory")
    parser.add_argument("--max_samples", type=int, default=1, help="Maximum number of samples to generate")
    parser.add_argument(
        "--save_output_for_viz",
        action="store_true",
        help="Save generated video together with ground truth for comparison",
    )
    parser.add_argument(
        "--sample_index",
        type=int,
        default=0,
        help="First dataloader-enumerated sample index to use with --compare_static_recon",
    )
    parser.add_argument(
        "--num_compare_samples",
        type=int,
        default=1,
        help="With --compare_static_recon: how many consecutive samples starting at "
        "--sample_index to process (e.g. 20 to scan the first 20 scenes for the right one)",
    )
    parser.add_argument(
        "--compare_static_recon",
        action="store_true",
        help="Ignore --max_samples; instead take --num_compare_samples consecutive samples "
        "starting at --sample_index and generate each twice with the same seed (once as-is, "
        "once with control_input_static_recon zeroed out), saving one "
        "[gt, with_static_recon, without_static_recon] stacked video per sample so the effect "
        "of the static-recon hint can be inspected directly.",
    )
    args, unknown = parser.parse_known_args()
    if unknown and unknown[0] == "--":
        unknown = unknown[1:]
    return args, unknown


def _to01(x: torch.Tensor) -> torch.Tensor:
    """Normalize a (B,C,T,H,W) or (C,T,H,W) tensor to [0,1] float, dropping any batch dim."""
    x = x.detach().cpu()
    is_uint8 = x.dtype == torch.uint8
    x = x.float()
    if x.ndim == 5:
        x = x[0]
    return x.div(255.0) if is_uint8 else ((x + 1.0) / 2.0).clamp(0, 1)


def _compare_one_sample(i2v_cli, idx: int, target_batch: dict, args, rank0: bool) -> None:
    import copy

    if "control_input_static_recon" not in target_batch:
        log.warning(f"[compare_static_recon] sample {idx}: no control_input_static_recon in batch, skipping")
        return

    gen_kwargs = dict(
        guidance=args.guidance,
        seed=args.seed,
        num_steps=args.num_steps,
        shift=args.shift,
        use_negative_prompt=args.use_negative_prompt,
        negative_prompt=args.negative_prompt,
        save_output_for_viz=False,
    )

    # Separate deepcopies so generate_from_batch's in-place mutations (normalization,
    # VAE-encoding hints via get_data_and_condition) on one variant can't leak into the other.
    batch_with = copy.deepcopy(target_batch)
    batch_with[NUM_CONDITIONAL_FRAMES_KEY] = args.num_conditional_frames
    i2v_cli.clear_cache()
    log.info(f"[compare_static_recon] sample {idx}: generating WITH static_recon")
    video_with = i2v_cli.generate_from_batch(batch_with, **gen_kwargs)

    batch_without = copy.deepcopy(target_batch)
    batch_without[NUM_CONDITIONAL_FRAMES_KEY] = args.num_conditional_frames
    # Zero the raw hint (matches how conditioner.control_input_static_recon.dropout_rate
    # ablates it during training) rather than dropping the key entirely — the model
    # architecture always expects this hint to be present when hint_channels configures it.
    batch_without["control_input_static_recon"] = torch.zeros_like(batch_without["control_input_static_recon"])
    i2v_cli.clear_cache()
    log.info(f"[compare_static_recon] sample {idx}: generating WITHOUT static_recon")
    video_without = i2v_cli.generate_from_batch(batch_without, **gen_kwargs)

    if not rank0:
        return

    tensors = [_to01(video_with), _to01(video_without)]
    gt_video = target_batch.get("video")
    if torch.is_tensor(gt_video):
        tensors.insert(0, _to01(gt_video))

    min_t = min(t.shape[1] for t in tensors)
    tensors = [t[:, :min_t] for t in tensors]
    stacked = torch.cat(tensors, dim=2)  # (C,T,H,W) -> stack along H: gt / with / without, top to bottom

    save_name = f"compare_static_recon_sample{idx}"
    save_img_or_video(stacked, f"{args.save_root}/{save_name}", fps=args.fps)
    log.info(f"[compare_static_recon] sample {idx}: saved gt+with+without to {args.save_root}/{save_name}")


def _run_compare_static_recon(i2v_cli, dataloader, args, rank0: bool) -> None:
    start = args.sample_index
    end = start + args.num_compare_samples
    n_done = 0
    for i, batch in enumerate(dataloader):  # type: ignore[arg-type]
        if i < start:
            continue
        if i >= end:
            break
        _compare_one_sample(i2v_cli, i, batch, args, rank0)
        n_done += 1
    if n_done == 0:
        raise RuntimeError(
            f"sample_index={start} not found (dataloader exhausted before reaching it — fewer samples than that)"
        )
    if n_done < args.num_compare_samples:
        log.warning(
            f"[compare_static_recon] requested {args.num_compare_samples} samples starting at {start}, "
            f"but dataloader only had {n_done}"
        )


def main() -> None:
    os.environ["NVTE_FUSED_ATTN"] = "0"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_grad_enabled(False)

    args, experiment_opts = parse_arguments()

    i2v_cli = I2VInferenceWithOverrides(
        experiment_name=args.experiment,
        ckpt_path=args.ckpt_path,
        config_file=args.config_file,
        context_parallel_size=args.context_parallel_size,
        guidance=args.guidance,
        shift=args.shift,
        num_sampling_steps=args.num_steps,
        seed=args.seed,
        experiment_opts=experiment_opts,
    )

    rank0 = True
    if args.context_parallel_size > 1:
        rank0 = distributed.get_rank() == 0

    os.makedirs(args.save_root, exist_ok=True)

    if not args.input_is_train_data:
        raise NotImplementedError(
            "Only --input_is_train_data is supported. Pass val/train data_root after --, e.g. "
            "dataloader_train.data_root=/path/to/val"
        )

    dataloader = instantiate(i2v_cli.config.dataloader_train, is_train=False, num_workers=0)

    if args.compare_static_recon:
        _run_compare_static_recon(i2v_cli, dataloader, args, rank0)
        i2v_cli.cleanup()
        return

    for i, batch in enumerate(dataloader):  # type: ignore[arg-type]
        if i >= args.max_samples:
            break

        i2v_cli.clear_cache()
        batch[NUM_CONDITIONAL_FRAMES_KEY] = args.num_conditional_frames

        if rank0 and "video" in batch:
            gt_video = batch["video"]
            if torch.is_tensor(gt_video):
                gt_video = gt_video.detach().cpu()
                if gt_video.ndim == 5:
                    gt_video = gt_video[0]
                if gt_video.dtype == torch.uint8:
                    gt_for_save = gt_video.float().div(255.0)
                else:
                    gt_for_save = ((gt_video.float() + 1.0) / 2.0).clamp(0, 1)
                gt_name = f"infer_sample_{i}_original"
                save_img_or_video(gt_for_save, f"{args.save_root}/{gt_name}", fps=args.fps)
                log.info(f"Saved original clip to {args.save_root}/{gt_name}")

        video = i2v_cli.generate_from_batch(
            batch,
            guidance=args.guidance,
            seed=args.seed,
            num_steps=args.num_steps,
            shift=args.shift,
            use_negative_prompt=args.use_negative_prompt,
            negative_prompt=args.negative_prompt,
            save_output_for_viz=args.save_output_for_viz,
            output_path=args.save_root,
        )

        if rank0:
            video_normalized = ((video + 1.0) / 2.0).clamp(0, 1)
            save_name = f"infer_sample_{i}"
            save_img_or_video(video_normalized[0], f"{args.save_root}/{save_name}", fps=args.fps)
            log.info(f"Saved sample {i} to {args.save_root}/{save_name}")

    i2v_cli.cleanup()


if __name__ == "__main__":
    main()

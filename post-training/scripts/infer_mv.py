from __future__ import annotations

import argparse
import os

import torch
from einops import rearrange

from omnidreams._src.imaginaire.lazy_config import instantiate
from omnidreams._src.imaginaire.utils import distributed, log, misc
from omnidreams._src.imaginaire.visualize.video import save_img_or_video
from omnidreams._src.omnidreams.inference.inference_mv import (
    I2VInference,
    NUM_CONDITIONAL_FRAMES_KEY,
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


class MVInferenceWithOverrides(I2VInference):

    def __init__(
        self,
        experiment_name: str,
        ckpt_path: str,
        config_file: str = "omnidreams/_src/omnidreams/configs/causal_cosmos2_multiview/config.py",
        context_parallel_size: int = 1,
        guidance: float = 5.0,
        shift: float = 5.0,
        num_sampling_steps: int = 35,
        seed: int = 1,
        chunk_duration: int | None = None,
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

        # Optionally override the causal chunk size (num_frame_per_block).
        if chunk_duration is not None and hasattr(self.model.config, "num_frame_per_block"):
            log.info(
                f"Overwriting num_frame_per_block "
                f"{self.model.config.num_frame_per_block} -> {chunk_duration}",
                rank0_only=True,
            )
            self.model.config.num_frame_per_block = chunk_duration
            self.model.num_frame_per_block = chunk_duration
            self.model.net.num_frame_per_block = chunk_duration

        self.rank0 = True
        if self.context_parallel_size > 1:
            self.model.net.enable_context_parallel(self.process_group)
            self.rank0 = distributed.get_rank() == 0

        self.model.eval()
        self.model = self.model.to(dtype=torch.bfloat16)

        try:
            for pos_embedder in self.model.net.pos_embedder_options.values():
                pos_embedder.reset_parameters()
            log.info("Reset pos_embedder_options parameters (float32)")
        except Exception:
            try:
                self.model.net.pos_embedder.reset_parameters()
                log.info("Reset pos_embedder parameters (float32)")
            except Exception as e:
                log.warning(f"Could not reset pos_embedder parameters: {e}")

        self.model.config.split_cp_in_model = False
        self.batch_size = 1
        self.generate_cnt = 0
        torch.cuda.empty_cache()


def parse_arguments() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Causal multiview I2V inference with Hydra overrides")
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
        default="omnidreams/_src/omnidreams/configs/causal_cosmos2_multiview/config.py",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--context_parallel_size",
        type=int,
        default=1,
        help="Context parallel size (num GPUs). Must divide n_views * state_t (e.g. 3*24=72).",
    )
    parser.add_argument("--guidance", type=float, default=3.0, help="Classifier-free guidance scale")
    parser.add_argument("--shift", type=float, default=5.0, help="Shift parameter for diffusion")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second for output video")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument("--num_steps", type=int, default=35, help="Number of sampling steps")
    parser.add_argument(
        "--num_conditional_frames",
        type=lambda s: [int(x) for x in s.split(",")] if "," in s else int(s),
        default=1,
        help="Conditional latent frames per view: one int for every view, or a list in the dataloader camera order, "
        "e.g. 0,1,0 = centre camera only for 3frontal (left, center, right)",
    )
    parser.add_argument(
        "--use_negative_prompt",
        action="store_true",
        default=True,
        help="Use the default negative prompt for CFG (multiview ignores custom text).",
    )
    parser.add_argument(
        "--no_negative_prompt",
        action="store_false",
        dest="use_negative_prompt",
        help="Disable negative prompt (use zeros).",
    )
    parser.add_argument(
        "--chunk_duration",
        type=int,
        default=None,
        help="Override num_frame_per_block (causal chunk size).",
    )
    parser.add_argument("--save_root", type=str, default="results/causal_mv", help="Output directory")
    parser.add_argument("--max_samples", type=int, default=1, help="Maximum number of samples to generate")
    parser.add_argument(
        "--save_output_for_viz",
        action="store_true",
        help="Also save generated video next to ground truth (and hdmap) for comparison.",
    )
    args, unknown = parser.parse_known_args()
    if unknown and unknown[0] == "--":
        unknown = unknown[1:]
    return args, unknown


def _save_multiview(video_bcvthw: torch.Tensor, model, save_root: str, sample_idx: int, fps: int) -> None:
    """Save a generated multiview clip: side-by-side panorama + per-view videos."""
    video_normalized = ((video_bcvthw + 1.0) / 2.0).clamp(0, 1)

    state_t = model.config.state_t if hasattr(model.config, "state_t") else model.state_t
    pixel_frames_per_view = int(model.tokenizer.get_pixel_num_frames(state_t))
    n_views = video_normalized.shape[2] // pixel_frames_per_view

    # Side-by-side: B C (V T) H W -> C T H (V W)
    video_mv = rearrange(
        video_normalized[0],
        "c (v t) h w -> c t h (v w)",
        v=n_views,
        t=pixel_frames_per_view,
    )
    save_name = f"infer_sample_{sample_idx}_multiview"
    save_img_or_video(video_mv, f"{save_root}/{save_name}", fps=fps)
    log.info(f"Saved multiview sample {sample_idx} ({n_views} views) to {save_root}/{save_name}")

    for v in range(n_views):
        start = v * pixel_frames_per_view
        view_video = video_normalized[0, :, start : start + pixel_frames_per_view, :, :]
        save_img_or_video(view_video, f"{save_root}/infer_sample_{sample_idx}_view{v}", fps=fps)
    log.info(f"Saved {n_views} individual views for sample {sample_idx}")


def main() -> None:
    os.environ["NVTE_FUSED_ATTN"] = "0"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_grad_enabled(False)

    args, experiment_opts = parse_arguments()

    mv_cli = MVInferenceWithOverrides(
        experiment_name=args.experiment,
        ckpt_path=args.ckpt_path,
        config_file=args.config_file,
        context_parallel_size=args.context_parallel_size,
        guidance=args.guidance,
        shift=args.shift,
        num_sampling_steps=args.num_steps,
        seed=args.seed,
        chunk_duration=args.chunk_duration,
        experiment_opts=experiment_opts,
    )

    rank0 = True
    if args.context_parallel_size > 1:
        rank0 = distributed.get_rank() == 0

    os.makedirs(args.save_root, exist_ok=True)

    # The local loader emits control_input_hdmap_bbox for every stage, but only the
    # hdmap models consume it (their conditioner carries the field; the others leave
    # it None). Drop it for the rest so the map is not normalized, moved to GPU and
    # rendered next to a model that was never conditioned on it.
    uses_hdmap = getattr(mv_cli.model.config, "hdmap_process_method", None) is not None
    if not uses_hdmap:
        log.info(
            f"{args.experiment} is not an hdmap-conditioned model; "
            "dropping control_input_hdmap_bbox from the batch",
            rank0_only=True,
        )

    dataloader = instantiate(mv_cli.config.dataloader_train, is_train=False, num_workers=0)
    for i, batch in enumerate(dataloader):  # type: ignore[arg-type]
        if i >= args.max_samples:
            break

        if rank0:
            try:
                log.info(f"[sample {i}] caption: {batch['ai_caption'][0][0]}")
            except Exception:
                pass

        mv_cli.clear_cache()
        batch[NUM_CONDITIONAL_FRAMES_KEY] = args.num_conditional_frames
        if not uses_hdmap:
            batch.pop("control_input_hdmap_bbox", None)

        video = mv_cli.generate_from_batch(
            batch,
            guidance=args.guidance,
            seed=args.seed,
            num_steps=args.num_steps,
            shift=args.shift,
            use_negative_prompt=args.use_negative_prompt,
            save_output_for_viz=args.save_output_for_viz,
            output_path=args.save_root,
            output_name=f"sample_{i}",
            fps=args.fps,
        )

        if rank0:
            _save_multiview(video, mv_cli.model, args.save_root, i, args.fps)

    mv_cli.cleanup()


if __name__ == "__main__":
    main()

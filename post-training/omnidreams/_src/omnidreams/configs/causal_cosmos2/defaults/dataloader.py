# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


from hydra.core.config_store import ConfigStore

from omnidreams._src.imaginaire.lazy_config import LazyCall as L
from omnidreams._src.predict2_multiview.datasets.multiview import (
    DEFAULT_CAMERA_VIEW_MAPPING,
    DEFAULT_CAMERAS,
    DEFAULT_VIDEO_KEY_MAPPING,
)
from omnidreams._src.omnidreams.datasets.multiview import (
    AugmentationConfig,
    get_multiview_video_loader,
)


AV2_FRONTAL_CAMERAS = [
    "camera_ring_front_left",
    "camera_ring_front_center",
    "camera_ring_front_right",
]

DEFAULT_CAMERA_VIEW_CONFIGS = {
    "7views": DEFAULT_CAMERAS,
    "4views": [
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
    ],
    "3frontal": AV2_FRONTAL_CAMERAS,
    "1view": [
        "camera_front_wide_120fov",
    ],
}

# Extra AV2 cameras that are not part of the alpamayo DEFAULT_CAMERAS set.
_EXTRA_CAMERAS = ["camera_ring_front_center", "camera_ring_front_left", "camera_ring_front_right"]

INDEX_TO_CAMERA_MAPPING = {v: k for k, v in DEFAULT_CAMERA_VIEW_MAPPING.items()}
# <<<<<<< HEAD
_ALL_CAMERAS = list(DEFAULT_CAMERAS) + _EXTRA_CAMERAS
DEFAULT_CAPTION_KEY_MAPPING = {k: f"metas_{k}" for k in _ALL_CAMERAS}
DEFAULT_CONTROL_KEY_MAPPING: dict[str, str] = {k: f"world_scenario_{k}" for k in _ALL_CAMERAS}
# =======
DEFAULT_CAPTION_KEY_MAPPING = dict(zip(DEFAULT_CAMERAS, [f"metas_{k}" for k in DEFAULT_CAMERAS]))
DEFAULT_CONTROL_KEY_MAPPING: dict[str, str] = {
    camera_name: f"world_scenario_{camera_name}" for i, camera_name in INDEX_TO_CAMERA_MAPPING.items()
}
DEFAULT_STATIC_RECON_KEY_MAPPING: dict[str, str] = {
    camera_name: f"static_recon_{camera_name}" for i, camera_name in INDEX_TO_CAMERA_MAPPING.items()
}
# >>>>>>> origin/static_reаf



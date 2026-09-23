# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# PAI-NuRec post-training override with a second static-recon hint branch
# alongside HD-map conditioning.
#
# Inherits from the release-redacted SV-HDMap+static-recon teacher base (the
# static-recon counterpart of L1b). Requires
# ``data/static_recon/<camera_key>/<uuid>.mp4`` staged alongside
# ``data/{video,hdmap,caption}`` (see prepare.py).
from __future__ import annotations

from omnidreams._src.imaginaire.lazy_config import LazyDict
from omnidreams.experiments.causal.release import (
    TEACHER_COSMOS2_2B_HDMAP_STATIC_RECON_VAE as _base,
)

# Explicit dict merge — `LazyDict(**_base, job=…)` would pass `job` twice.
exp_pai_nurec_sv_hdmap_static_recon = LazyDict(
    {
        **_base,
        "job": {**_base["job"], "name": "exp_pai_nurec_sv_hdmap_static_recon"},
    }
)

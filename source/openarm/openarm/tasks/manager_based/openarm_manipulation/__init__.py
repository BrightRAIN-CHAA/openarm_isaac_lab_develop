# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from isaaclab.assets import AssetBaseCfg
from .assets import *  # noqa
OPENARM_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

_ISAACLAB_QUAT_IS_XYZW = AssetBaseCfg.InitialStateCfg().rot[3] == 1.0


def quat_from_wxyz(w: float, x: float, y: float, z: float) -> tuple[float, float, float, float]:
    """Convert a (w, x, y, z) quaternion to the active Isaac Lab quaternion convention."""
    return (x, y, z, w) if _ISAACLAB_QUAT_IS_XYZW else (w, x, y, z)

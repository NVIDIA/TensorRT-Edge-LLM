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
"""Named roots for the shared storage exports that model configs reference.

Each export is mounted at a different path on CI than on a developer cluster, so
model configs name the root (``${LLM_MODELS_DIR}/...``) instead of hard-coding
either mount. The environment variable wins when set, which is what lets a user
outside NVIDIA's CI point these at their own storage.
"""

import os
from typing import Optional, Tuple

SHARED_ROOT_CANDIDATES = {
    "LLM_MODELS_DIR": (
        "/scratch.trt_llm_data/llm-models",
        "/scratch.trt_llm_data_ci/llm-models",
        "/home/scratch.trt_llm_data/llm-models",
        "/home/scratch.trt_llm_data_ci/llm-models",
    ),
    "EDGELLM_DATA_DIR": (
        "/scratch.edge_llm_cache",
        "/home/edge_llm_cache",
        "/home/scratch.edge_llm_cache",
    ),
}


def shared_root_names() -> Tuple[str, ...]:
    return tuple(SHARED_ROOT_CANDIDATES)


def resolve_shared_root(name: str) -> Optional[str]:
    """Resolve one named root, or None when neither the variable nor a mount exists."""
    value = os.environ.get(name)
    if value:
        return value
    for candidate in SHARED_ROOT_CANDIDATES.get(name, ()):
        if os.path.exists(candidate):
            return candidate
    return None


def resolve_shared_path(name: str, relative: str) -> Optional[str]:
    """Resolve ``<root><relative>``, preferring a root where that path exists.

    Some runners mount more than one model export (for example the original
    ``trt_llm_data`` and the newer ``trt_llm_data_ci``), and a model can live on
    only one of them. The variable, when set, is tried first, then each known
    mount in order. When no root has the path, the result is the same as
    ``resolve_shared_root(name) + relative`` so a missing model still reports
    the primary root. Returns None when no root resolves at all.
    """
    roots = []
    value = os.environ.get(name)
    if value:
        roots.append(value)
    roots.extend(c for c in SHARED_ROOT_CANDIDATES.get(name, ())
                 if os.path.exists(c))
    for root in roots:
        candidate = root.rstrip("/") + relative
        if os.path.exists(candidate):
            return candidate
    primary = resolve_shared_root(name)
    if primary is None:
        return None
    return primary.rstrip("/") + relative

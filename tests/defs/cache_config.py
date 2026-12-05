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
"""Load explicit cache configuration and its selected storage provider.

Providers expose configure(settings, mode), which validates backend settings
without storage access and returns an ArtifactStoreFactory. Provider modules
must be importable in both the pytest and model-execution environments.
"""

import importlib
import typing

import pydantic

from tests.defs.artifacts.store import ArtifactStoreFactory


class EngineCacheConfig(pydantic.BaseModel):
    """Engine reuse and identity settings, independent of storage and executor."""

    model_config = pydantic.ConfigDict(strict=True, frozen=True)

    mode: typing.Literal["off", "read", "read-write", "refresh"] = "off"
    image_identity: typing.Optional[str] = None
    epoch: str = "1"
    excluded_gpu_names: typing.List[str] = pydantic.Field(default_factory=list)

    @pydantic.model_validator(mode="after")
    def require_image_identity(self):
        if self.mode != "off" and not self.image_identity:
            raise ValueError("enabled engine caching requires image_identity")
        return self


class CacheConfig(EngineCacheConfig):
    """Serializable run configuration; invalid providers or settings fail setup."""

    provider: typing.Optional[str] = None
    store: typing.Optional[typing.Dict[str, typing.Any]] = None
    server_enabled: bool = False
    _factory: typing.Optional[ArtifactStoreFactory] = pydantic.PrivateAttr(
        default=None)

    @pydantic.model_validator(mode="after")
    def configure_provider(self):
        if self.provider is None:
            if self.mode != "off" or self.store is not None:
                raise ValueError("cache storage requires an explicit provider")
            return self
        if self.store is None:
            raise ValueError("a cache provider requires storage settings")
        try:
            module = importlib.import_module(self.provider)
            configure = module.configure
        except (ImportError, AttributeError) as error:
            raise ValueError(
                f"Cannot load cache provider {self.provider!r}: {error}"
            ) from error
        self._factory = configure(self.store, self.mode)
        return self

    @property
    def factory(self) -> typing.Optional[ArtifactStoreFactory]:
        """Validated backend factory; absent when no provider was supplied."""
        return self._factory

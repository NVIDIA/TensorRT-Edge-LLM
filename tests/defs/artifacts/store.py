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
"""Cache interface for artifact bundles, such as engines and ONNX exports.

A bundle is a group of files cached together. Callers validate the contents;
store implementations handle reading, writing, and temporary-file cleanup.
"""

import dataclasses
import enum
import pathlib
import typing


class CacheError(RuntimeError):
    """An invalid or unavailable cache operation."""


class RejectionReason(enum.Enum):
    """Stable lookup outcomes, independent of backend error messages."""

    NOT_FOUND = "not-found"
    DESCRIPTOR_CHANGE = "descriptor-change"
    INVALID_MANIFEST = "invalid-manifest"
    INVALID_INVENTORY = "invalid-inventory"
    CORRUPTION = "corruption"


class InvalidInventoryError(CacheError):
    """A bundle component is missing or contains unsafe filesystem entries."""


class PublicationError(CacheError):
    """A failed publication with its destination label and operation stage."""

    def __init__(self, message, source, stage):
        super().__init__(message)
        self.source = source
        self.stage = stage


@dataclasses.dataclass(frozen=True)
class ArtifactCandidate:
    """A temporary local bundle for caller validation, removed on advance or exit."""

    path: pathlib.Path
    source: str


@dataclasses.dataclass(frozen=True)
class PublicationResult:
    """Published payload size and destination label for diagnostics."""

    files: int
    bytes: int
    source: str


class ArtifactStore(typing.Protocol):
    """Read and write cached bundles using caller-provided identities."""

    def retrieve_candidates(
        self, slot: str, fingerprint: str,
        roots: typing.Sequence[pathlib.PurePosixPath],
        on_rejection: typing.Callable[[
            str, RejectionReason, typing.Optional[Exception], typing.
            Optional[typing.Mapping[str, typing.Any]]
        ], None]
    ) -> typing.ContextManager[typing.Iterator[ArtifactCandidate]]:
        """Read matching bundles from configured cache locations for caller validation.

        Args:
            slot: Logical bundle name within each cache location.
            fingerprint: Identity of the requested build inputs.
            roots: Relative directories that must match the stored bundle's roots.
            on_rejection: Observer receiving (source, reason, error, metadata).
                The reason determines the lookup outcome; error text is only
                explanatory. Missing entries report NOT_FOUND with no error.
                Metadata is supplied when parsed. Schema, fingerprint, and root
                mismatches report DESCRIPTOR_CHANGE.

        Returns:
            A context manager yielding an iterator in configured read order.
            No matches produces an empty iterator. Each candidate is a temporary
            local copy; validate and install it before advancing the iterator or
            exiting the context, which removes that copy.

        Identity mismatches are rejected before transferring bundle payloads.
        Missing or invalid cache entries are skipped. Storage failures are
        reported through on_rejection before trying the
        next location. The caller decides whether matching contents are usable.
        """
        ...

    def check_publication_access(self, slot: str) -> None:
        """Check access before the caller spends time validating a bundle.

        May create destination directories and temporary probe files, but must
        not replace cached bundles. Expected failures raise CacheError, OSError,
        or ValueError. Success does not guarantee a later publish will succeed;
        publish also remains usable without this optional early check.
        """
        ...

    def publish(
            self, source: pathlib.Path, slot: str, fingerprint: str,
            roots: typing.Sequence[pathlib.PurePosixPath],
            metadata: typing.Mapping[str, typing.Any]) -> PublicationResult:
        """Publish selected directories, replacing the slot's previous bundle.

        The caller supplies validated relative roots and serializable diagnostic
        metadata. Publication must be configured on the store. Payloads exceeding
        its byte limit are rejected before replacement. Expected storage failures
        raise CacheError, OSError, or ValueError for the caller to report.
        """
        ...


class ArtifactStoreFactory(typing.Protocol):
    """Construct stores with staging on the consumer's output filesystem."""

    def create(self, staging_parent: pathlib.Path,
               shared_reads: bool) -> ArtifactStore:
        """Create a store; shared_reads permits another user to validate its files."""
        ...

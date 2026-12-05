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
"""Engine reuse decisions independent of storage backend and CI policy."""

import contextlib
import pathlib

import pytest

from tests.defs import cache_config
from tests.defs.artifacts import store as artifact_store
from tests.defs.utils import engine_cache


class FakeStore:

    def __init__(self, candidates=(), retrieval_error=None, rejections=()):
        self.candidates = candidates
        self.retrieval_error = retrieval_error
        self.rejections = rejections

    @contextlib.contextmanager
    def retrieve_candidates(self, slot, fingerprint, roots, on_rejection):
        if self.retrieval_error:
            raise self.retrieval_error
        for source, reason, error, metadata in self.rejections:
            on_rejection(source, reason, error, metadata)
        yield iter(self.candidates)

    def check_publication_access(self, slot):
        pass

    def publish(self, source, slot, fingerprint, roots, metadata):
        raise artifact_store.CacheError("publication unavailable")


@pytest.mark.parametrize("trusted_valid", [True, False])
def test_engine_validation_continues_to_next_candidate(tmp_path, monkeypatch,
                                                       trusted_valid):
    """Rejected engines fall back to a usable candidate or a build-triggering miss."""
    candidates = []
    for name, content in (("first", "invalid"),
                          ("second", "valid" if trusted_valid else "invalid")):
        source = tmp_path / name
        (source / "model").mkdir(parents=True)
        (source / "model" / "llm.engine").write_text(content)
        candidates.append(artifact_store.ArtifactCandidate(source, name))

    def validate(bundle, plugins):
        return (bundle / "model" / "llm.engine").read_text() == "valid"

    monkeypatch.setattr(engine_cache, "_probe_engines", validate)
    output = tmp_path / "output"
    consumer = engine_cache.EngineBundleCache.from_descriptor(
        output, [pathlib.PurePosixPath("model")], {}, {}, [],
        cache_config.EngineCacheConfig(mode="read",
                                       image_identity="native-host"),
        FakeStore(candidates))

    assert consumer.restore_bundle() is trusted_valid
    if trusted_valid:
        assert (output / "model" / "llm.engine").read_text() == "valid"
    else:
        assert not (output / "model").exists()


def test_publication_failure_preserves_built_engines(tmp_path, monkeypatch):
    """Storage publication failure neither raises nor removes the built engine."""
    monkeypatch.setattr(engine_cache, "_probe_engines", lambda *args: True)
    (tmp_path / "model").mkdir()
    payload = tmp_path / "model" / "llm.engine"
    payload.write_bytes(b"built engine")
    coordinator = engine_cache.EngineBundleCache.from_descriptor(
        tmp_path, [pathlib.PurePosixPath("model")], {}, {}, [],
        cache_config.EngineCacheConfig(mode="refresh",
                                       image_identity="native-host"),
        FakeStore())

    coordinator.publish_bundle()

    assert payload.read_bytes() == b"built engine"


def test_storage_setup_failure_returns_build_triggering_miss(tmp_path):
    """Unavailable storage returns a cache miss so the caller can rebuild."""
    coordinator = engine_cache.EngineBundleCache.from_descriptor(
        tmp_path / "output", [pathlib.PurePosixPath("model")], {}, {}, [],
        cache_config.EngineCacheConfig(mode="read",
                                       image_identity="native-host"),
        FakeStore(retrieval_error=OSError("storage unavailable")))

    assert coordinator.restore_bundle() is False


def test_rejection_reason_is_independent_of_error_wording(
        tmp_path, monkeypatch):
    """Backend mismatch wording cannot suppress the reported descriptor difference."""

    class MismatchedStore:

        @contextlib.contextmanager
        def retrieve_candidates(self, slot, fingerprint, roots, on_rejection):
            on_rejection(
                "previous", artifact_store.RejectionReason.DESCRIPTOR_CHANGE,
                artifact_store.CacheError("stored fingerprint differs"),
                {"key_descriptor": {
                    "platform": {
                        "cuda_version": "12.8"
                    }
                }})
            yield iter(())

    events = []

    class Recorder:

        def record(self, event_type, data):
            events.append(data)

    coordinator = engine_cache.EngineBundleCache.from_descriptor(
        tmp_path, [pathlib.PurePosixPath("model")],
        {"platform": {
            "cuda_version": "13.2"
        }}, {}, [],
        cache_config.EngineCacheConfig(mode="read",
                                       image_identity="native-host"),
        MismatchedStore(),
        recorder=Recorder())

    coordinator.restore_bundle()

    event, = events
    assert event["decision"] == "descriptor-change"
    assert event["diagnostics"][0]["changes"] == [{
        "field": "platform.cuda_version",
        "change": "changed",
        "old": {
            "value": "12.8"
        },
        "new": {
            "value": "13.2"
        },
    }]


def test_failed_publication_access_skips_engine_validation(tmp_path):
    """Failed publication access skips engine validation and publication without raising."""

    class UnavailableStore(FakeStore):

        def check_publication_access(self, slot):
            raise OSError("storage unavailable")

        def publish(self, *args):
            pytest.fail("publication must not run after access fails")

    def validate(*args):
        pytest.fail("engine validation must not run after access fails")

    coordinator = engine_cache.EngineBundleCache.from_descriptor(
        tmp_path, [pathlib.PurePosixPath("model")], {}, {}, [],
        cache_config.EngineCacheConfig(mode="refresh",
                                       image_identity="native-host"),
        UnavailableStore(),
        probe=validate)

    coordinator.publish_bundle()


@pytest.mark.parametrize("fault", ["comparison", "normalization"])
@pytest.mark.parametrize("matching", [False, True])
def test_diagnostics_do_not_change_restore_outcome(tmp_path, fault, matching):
    """Diagnostic errors are reported without blocking valid restores or admitting stale engines."""
    source = tmp_path / "candidate"
    (source / "model").mkdir(parents=True)
    (source / "model" / "llm.engine").write_bytes(b"engine")
    candidates = [artifact_store.ArtifactCandidate(source, "candidate")
                  ] if matching else []
    # An incomplete descriptor fails comparison; a source label containing a
    # slash cannot be represented by the engine diagnostic namespace schema.
    rejected_source = "stale" if fault == "comparison" else "stale/source"
    previous = {"builders": [{}]} if fault == "comparison" else {}
    store = FakeStore(candidates,
                      rejections=[
                          (rejected_source,
                           artifact_store.RejectionReason.DESCRIPTOR_CHANGE,
                           artifact_store.CacheError("identity mismatch"), {
                               "key_descriptor": previous
                           })
                      ])
    events = []

    class Recorder:

        def record(self, event_type, data):
            events.append(data)

    output = tmp_path / "output"
    coordinator = engine_cache.EngineBundleCache.from_descriptor(
        output, [pathlib.PurePosixPath("model")], {}, {}, [],
        cache_config.EngineCacheConfig(mode="read",
                                       image_identity="native-host"),
        store,
        probe=lambda bundle, plugins: True,
        recorder=Recorder())

    assert coordinator.restore_bundle() is matching
    if matching:
        assert (output / "model" / "llm.engine").read_bytes() == b"engine"
    else:
        assert not (output / "model").exists()
    assert any(
        candidate.get("diagnostic_error") for event in events
        for candidate in event["diagnostics"])

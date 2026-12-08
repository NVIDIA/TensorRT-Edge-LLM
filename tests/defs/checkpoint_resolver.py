# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Resolve test checkpoints from local storage or Hugging Face."""

import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Sequence

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_CHECKPOINT_FILES = ("*.safetensors", "*.bin")
# Components of a modular pipeline that carry weights; tokenizer, processor and
# scheduler directories hold only configuration.
_MODULAR_WEIGHT_COMPONENTS = ("text_encoder", "transformer", "vae",
                              "audio_vae")


@contextmanager
def _exclusive_file_lock(lock_file):
    if os.name == "nt":
        lock_file.seek(0)
        lock_file.write("\0")
        lock_file.flush()
        os.lseek(lock_file.fileno(), 0, os.SEEK_SET)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            os.lseek(lock_file.fileno(), 0, os.SEEK_SET)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _build_alias_index(checkpoints: dict, *,
                       quantized: bool) -> dict[str, str]:
    index: dict[str, str] = {}
    for checkpoint_id, checkpoint in checkpoints.items():
        if quantized:
            metadata = checkpoint.get("quantized")
            aliases = () if not metadata else tuple(
                f"{metadata['name']}-{suffix}"
                for suffix in metadata["quantizations"])
        else:
            paths = checkpoint.get("torch", ())
            metadata = checkpoint.get("quantized")
            family_aliases = () if not metadata else (metadata["name"], )
            default_aliases = (checkpoint_id.rsplit("/", maxsplit=1)[-1],
                               *paths, *(Path(path).name
                                         for path in paths), *family_aliases)
            aliases = (checkpoint_id,
                       *checkpoint.get("aliases", default_aliases))

        for alias in aliases:
            previous = index.setdefault(alias, checkpoint_id)
            if previous != checkpoint_id:
                kind = "quantized" if quantized else "direct"
                raise ValueError(
                    f"Ambiguous {kind} checkpoint alias {alias!r}: "
                    f"{previous!r} and {checkpoint_id!r}")
    return index


class CheckpointInventory:
    """Checkpoint records and alias indexes for one test run."""

    def __init__(self, public: dict, private: dict):
        overlap = public.keys() & private.keys()
        if overlap:
            raise ValueError(
                f"Duplicate public/private checkpoint IDs: {overlap}")
        self.checkpoints = {**public, **private}
        self.private_ids = frozenset(private)
        self.direct_aliases = _build_alias_index(self.checkpoints,
                                                 quantized=False)
        self.quantized_aliases = _build_alias_index(self.checkpoints,
                                                    quantized=True)

    @classmethod
    def from_file(cls, path: Path) -> "CheckpointInventory":
        """Read checkpoint records from an explicitly selected file."""
        with path.open(encoding="utf-8") as stream:
            document = json.load(stream)
        return cls(document["public"], document["private"])


EMPTY_INVENTORY = CheckpointInventory({}, {})


def is_direct_checkpoint_alias(alias: str,
                               inventory: CheckpointInventory = EMPTY_INVENTORY
                               ) -> bool:
    """Return whether alias identifies a registered direct checkpoint."""
    return alias in inventory.direct_aliases


def is_quantized_checkpoint_alias(
        alias: str, inventory: CheckpointInventory = EMPTY_INVENTORY) -> bool:
    """Return whether alias identifies a managed quantized checkpoint."""
    return alias in inventory.quantized_aliases


def is_registered_checkpoint_alias(
        alias: str, inventory: CheckpointInventory = EMPTY_INVENTORY) -> bool:
    """Return whether alias identifies any registered checkpoint."""
    return (is_direct_checkpoint_alias(alias, inventory)
            or is_quantized_checkpoint_alias(alias, inventory))


def is_hf_checkpoint_id(value: str) -> bool:
    """Return whether value is an explicit Hugging Face repository ID."""
    parts = value.split("/")
    return (len(parts) == 2
            and all(part not in ("", ".", "..") for part in parts))


def _diffusers_weights_complete(path: Path) -> bool:
    """Return whether every shard named by the root safetensors index exists."""
    try:
        weight_map = json.loads(
            (path / "model.safetensors.index.json").read_text())["weight_map"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    shards = set(weight_map.values())
    return bool(shards) and all((path / shard).is_file() for shard in shards)


def _component_weights_complete(component: Path) -> bool:
    """Return whether a component directory holds weights and every indexed shard."""
    if not any(any(component.glob(pattern)) for pattern in _CHECKPOINT_FILES):
        return False
    for index in component.glob("*.safetensors.index.json"):
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if not all((component / shard).is_file() for shard in shards):
            return False
    return True


def is_checkpoint_dir(path: Path) -> bool:
    """Return whether path contains a complete Hugging Face checkpoint.

    Accepts a standard HF layout (config.json + top-level weight shards), a
    diffusers layout (config.json + model_index.json, weights nested per
    component, e.g. Cosmos3-Edge) whose root `model.safetensors.index.json`
    lists only shards that exist, or a modular pipeline without a top-level
    config.json (model_index.json + one directory per component, e.g.
    MiniMax-H3) in which every component in `_MODULAR_WEIGHT_COMPONENTS` holds
    its weights.

    The modular check only looks for weight files and the shards their index
    names. It does not validate file sizes or contents, so it is not a
    complete integrity check.
    """
    if not path.is_dir():
        return False
    if (path / "config.json").is_file():
        if any(any(path.glob(pattern)) for pattern in _CHECKPOINT_FILES):
            return True
        return ((path / "model_index.json").is_file()
                and _diffusers_weights_complete(path))
    return ((path / "model_index.json").is_file() and all(
        _component_weights_complete(path / component)
        for component in _MODULAR_WEIGHT_COMPONENTS))


def _find_in_roots(relative_paths: Sequence[str],
                   roots: Sequence[str]) -> Optional[str]:
    for root in roots:
        if not root:
            continue
        root_path = Path(root).expanduser()
        for relative_path in relative_paths:
            candidate = root_path / relative_path
            if is_checkpoint_dir(candidate):
                return str(candidate)
    return None


def _quantized_relative_paths(
        checkpoint_id: str, variant: str,
        inventory: CheckpointInventory) -> tuple[str, ...]:
    metadata = inventory.checkpoints[checkpoint_id].get("quantized")
    if not metadata:
        return ()
    prefix = f"{metadata['name']}-"
    if not variant.startswith(prefix):
        return ()
    quantization = variant[len(prefix):]
    if quantization not in metadata["quantizations"]:
        return ()
    scopes = (("private", ) if checkpoint_id in inventory.private_ids else
              ("public", "private"))
    return tuple(f"{scope}/{variant}" for scope in scopes)


def _quantized_managed_paths(
        checkpoint_id: str, variant: str,
        inventory: CheckpointInventory) -> tuple[str, ...]:
    metadata = inventory.checkpoints[checkpoint_id].get("quantized")
    if not metadata:
        return ()
    prefix = f"{metadata['name']}-"
    if not variant.startswith(prefix):
        return ()
    quantization = variant[len(prefix):]
    return tuple(metadata.get("paths", {}).get(quantization, ()))


def _managed_download_path(hf_id: str,
                           download_root: str) -> tuple[Path, Path]:
    root = Path(download_root).expanduser()
    if not root.is_absolute():
        raise ValueError("HF_CHECKPOINT_DOWNLOAD_DIR must be absolute")
    root = root.resolve()
    parts = hf_id.split("/")
    if len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid Hugging Face checkpoint ID: {hf_id}")
    return root, root.joinpath(*parts)


def _download_from_hf(hf_id: str,
                      download_root: Optional[str],
                      *,
                      local_files_only: bool = False) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "huggingface_hub is required to resolve a Hugging Face checkpoint"
        ) from error

    if not download_root:
        try:
            checkpoint = Path(
                snapshot_download(repo_id=hf_id,
                                  local_files_only=local_files_only))
        except Exception as error:
            if local_files_only:
                raise ValueError(
                    f"Checkpoint {hf_id} is not in the Hugging Face cache and "
                    "EDGE_LLM_ALLOW_HF_DOWNLOAD=0") from error
            raise
        if not is_checkpoint_dir(checkpoint):
            raise RuntimeError(
                f"Hugging Face cache does not contain a complete checkpoint: "
                f"{checkpoint}")
        return str(checkpoint)

    root, local_dir = _managed_download_path(hf_id, download_root)
    namespace, model = hf_id.split("/")
    lock_path = root / ".locks" / namespace / f"{model}.lock"
    cache_dir = root / ".cache"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    with lock_path.open("w") as lock_file:
        with _exclusive_file_lock(lock_file):
            if is_checkpoint_dir(local_dir):
                return str(local_dir)
            snapshot_download(repo_id=hf_id,
                              local_dir=local_dir,
                              cache_dir=cache_dir)

    if not is_checkpoint_dir(local_dir):
        raise RuntimeError(
            f"Hugging Face download did not produce a checkpoint: {local_dir}")
    return str(local_dir)


def resolve_checkpoint(
    alias: str,
    *,
    torch_roots: Sequence[str],
    quantized_root: Optional[str] = None,
    managed_roots: Sequence[str] = (),
    quantized_variant: Optional[str] = None,
    allow_download: bool = False,
    download_root: Optional[str] = None,
    inventory: CheckpointInventory = EMPTY_INVENTORY,
) -> str:
    """Resolve a local name, registered checkpoint or explicit Hugging Face ID.

    Direct checkpoints use declared TRT-LLM paths, an existing managed
    download, then an optional Hugging Face download. An explicit Hugging Face
    ID may be downloaded without an inventory entry. Quantized variants are
    resolved only under ``quantized_root`` so a base checkpoint cannot be
    mistaken for a missing quantized checkpoint.
    """
    if quantized_variant:
        checkpoint_id = inventory.direct_aliases.get(alias)
        variant = quantized_variant
    elif alias in inventory.direct_aliases:
        quantized_checkpoint_id = inventory.quantized_aliases.get(alias)
        if quantized_checkpoint_id:
            relative_paths = _quantized_relative_paths(quantized_checkpoint_id,
                                                       alias, inventory)
            if quantized_root:
                found = _find_in_roots(relative_paths, (quantized_root, ))
                if found:
                    return found
            managed_paths = _quantized_managed_paths(quantized_checkpoint_id,
                                                     alias, inventory)
            found = _find_in_roots(managed_paths, managed_roots)
            if found:
                return found
        checkpoint_id = inventory.direct_aliases[alias]
        variant = None
    elif is_hf_checkpoint_id(alias):
        checkpoint_id = alias
        variant = None
    else:
        checkpoint_id = inventory.quantized_aliases.get(alias)
        variant = alias if checkpoint_id else None

    if checkpoint_id is None:
        if (not quantized_variant and alias not in ("", ".", "..")
                and "/" not in alias):
            found = _find_in_roots((alias, ), torch_roots)
            if found:
                return found
        raise ValueError(f"Checkpoint is not registered: {alias}")

    if variant:
        relative_paths = _quantized_relative_paths(checkpoint_id, variant,
                                                   inventory)
        if not relative_paths:
            raise ValueError("Quantized checkpoint is not registered for "
                             f"{checkpoint_id}: {variant}")
        if quantized_root:
            found = _find_in_roots(relative_paths, (quantized_root, ))
            if found:
                return found
        managed_paths = _quantized_managed_paths(checkpoint_id, variant,
                                                 inventory)
        found = _find_in_roots(managed_paths, managed_roots)
        if found:
            return found
        raise ValueError("Registered quantized checkpoint not found: "
                         f"{list(relative_paths)} "
                         f"under {quantized_root}; managed paths "
                         f"{list(managed_paths)} under {list(managed_roots)}")

    checkpoint = inventory.checkpoints.get(checkpoint_id, {})
    declared_paths = checkpoint.get("torch", ())
    if not checkpoint:
        declared_paths = (checkpoint_id, checkpoint_id.rsplit("/",
                                                              maxsplit=1)[-1])
    ordered_roots = (tuple(reversed(torch_roots)) if checkpoint_id
                     in inventory.private_ids else torch_roots)
    found = _find_in_roots(declared_paths, ordered_roots)
    if found:
        return found

    found = _find_in_roots(checkpoint.get("managed", ()), managed_roots)
    if found:
        return found

    if checkpoint_id in inventory.private_ids:
        raise ValueError(
            f"Private CI checkpoint {checkpoint_id} was not found in its "
            "declared managed roots")

    if download_root:
        _, managed_path = _managed_download_path(checkpoint_id, download_root)
        if is_checkpoint_dir(managed_path):
            return str(managed_path)
    if allow_download:
        return _download_from_hf(checkpoint_id, download_root)
    if not download_root:
        return _download_from_hf(checkpoint_id, None, local_files_only=True)

    raise ValueError(
        f"Checkpoint {checkpoint_id} was not found in TRT-LLM roots "
        f"{list(torch_roots)}. "
        "Set EDGE_LLM_ALLOW_HF_DOWNLOAD=1 to download it into the managed "
        "HF_CHECKPOINT_DOWNLOAD_DIR.")


def resolve_checkpoint_alias(
    alias: str,
    *,
    torch_roots: Sequence[str],
    quantized_root: Optional[str] = None,
    managed_roots: Sequence[str] = (),
    allow_download: bool = False,
    download_root: Optional[str] = None,
    inventory: CheckpointInventory = EMPTY_INVENTORY,
) -> Optional[str]:
    """Resolve a draft or paired checkpoint by a registered alias."""
    if not is_registered_checkpoint_alias(alias, inventory):
        return None
    return resolve_checkpoint(
        alias,
        torch_roots=torch_roots,
        quantized_root=quantized_root,
        managed_roots=managed_roots,
        allow_download=allow_download,
        download_root=download_root,
        inventory=inventory,
    )


def _main():
    parser = argparse.ArgumentParser(
        description="Check that a checkpoint inventory can be loaded.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()

    try:
        CheckpointInventory.from_file(args.path)
    except (OSError, ValueError, KeyError) as error:
        print(f"Invalid checkpoint inventory {args.path}: {error}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main())

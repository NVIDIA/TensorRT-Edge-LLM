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
"""Fingerprint and reuse the latest complete TensorRT engine bundle."""

import contextlib
import ctypes
import enum
import functools
import hashlib
import json
import mmap
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import time
import typing
import uuid

from infra.telemetry import cache_events, recording
from tests.defs.artifacts import bundle as artifact_bundle
from tests.defs.artifacts import store as artifact_store
from tests.defs.utils import engine_diagnostics

if typing.TYPE_CHECKING:
    from tests.defs import cache_config

_ENGINE_KIND_PREFIX = "trt-engine-"
_ENGINE_ARGUMENTS = ("--engineDir=", "--onnxDir=")
_ONNX_METADATA = {".export_meta"}
_LDD_PATH = re.compile(r"(?:=>\s+)?(/[^\s(]+)")
_REMOTE_DESCRIPTOR_MARKER = "EDGE_LLM_REMOTE_ENGINE_DESCRIPTOR="
_REMOTE_HELPER = "tests.defs.utils.engine_cache"
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76

CacheError = artifact_store.CacheError


class CacheMode(enum.Enum):
    """Supported cache read and write policies."""

    OFF = "off"
    READ = "read"
    READ_WRITE = "read-write"
    REFRESH = "refresh"

    @property
    def reads(self):
        return self in (CacheMode.READ, CacheMode.READ_WRITE)

    @property
    def writes(self):
        return self in (CacheMode.READ_WRITE, CacheMode.REFRESH)


def _content_key(value) -> str:
    encoded = json.dumps(value,
                         sort_keys=True,
                         separators=(",", ":"),
                         ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _log(logger, level: str, message: str, *args) -> None:
    if logger:
        getattr(logger, level)(message, *args)


def _cache_event(recorder,
                 logger,
                 artifact: str,
                 operation: str,
                 started: float,
                 decision: str,
                 key: str = "",
                 result=None,
                 detail: str = "") -> None:
    payload = {
        "artifact": artifact,
        "operation": operation,
        "decision": decision,
        "elapsed_seconds": round(time.monotonic() - started, 6),
    }
    if key:
        payload["key"] = key
    if result is not None:
        payload.update({
            name: result[name]
            for name in ("namespace", "files", "bytes") if name in result
        })
        if not detail:
            detail = result.get("detail", "")
    if detail:
        payload["detail"] = detail
    _log(logger, "info", "EDGE_LLM_CACHE_RESULT=%s",
         json.dumps(payload, sort_keys=True))

    telemetry_decision = "skipped" if operation == "key" else decision
    reason = "fingerprint" if operation == "key" else (detail or decision)
    rejected = {
        "corruption", "descriptor-change", "deserialization-failure",
        "invalid-inventory", "invalid-manifest", "not-found",
        "restore-cost-gate", "schema-mismatch", "unrepresentable-input"
    }
    if decision == "miss" and reason in rejected:
        telemetry_decision = reason
    elif decision == "error":
        if "quota" in detail:
            telemetry_decision = reason = "oversized"
        elif "Permission denied" in detail:
            reason = "permission-denied"
        else:
            reason = "error"

    event = {
        "artifact": "engine",
        "operation": operation,
        "decision": telemetry_decision,
        "reason": reason,
        "elapsed_seconds": payload["elapsed_seconds"],
    }
    if artifact:
        event["lane"] = artifact.lower()
    if key:
        event["key_prefix"] = key[:12]
    if result is not None:
        if result.get("diagnostics"):
            try:
                event["diagnostics"] = engine_diagnostics.normalize(
                    result["diagnostics"])
            except (ValueError, TypeError, KeyError, AttributeError):
                event["diagnostics"] = [{
                    "namespace": "unknown",
                    "decision": "diagnostic-error",
                    "changes": [],
                    "diagnostic_error": True
                }]
        if result.get("field"):
            event["field"] = result["field"]
        if result.get("namespace"):
            event["namespace"] = result["namespace"].lower()
        if result.get("files") is not None:
            event["files"] = result["files"]
        if result.get("bytes") is not None:
            name = ("bytes_read"
                    if operation == "restore" else "bytes_written")
            event[name] = result["bytes"]
    if operation == "restore" and telemetry_decision == "hit":
        event["materialization"] = "copy"
        event["build_skipped"] = True
    cache_events.record(event, recorder)


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file_descriptor(
        path: pathlib.Path) -> typing.Dict[str, typing.Any]:
    resolved = path.resolve(strict=True)
    if path.is_symlink() or not resolved.is_file():
        raise CacheError(
            "engine cache input is not a regular file: {}".format(path))
    return {
        "name": path.name,
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _tree_descriptor(path_text: str) -> typing.Dict[str, typing.Any]:
    root = pathlib.Path(path_text)
    if root.is_symlink() or not root.is_dir():
        raise CacheError(
            "ONNX input is not a regular directory: {}".format(root))
    files = []
    directories = []
    for current, dir_names, file_names in os.walk(str(root),
                                                  followlinks=False):
        current_path = pathlib.Path(current)
        dir_names.sort()
        file_names.sort()
        for name in dir_names:
            candidate = current_path / name
            if candidate.is_symlink() or not candidate.is_dir():
                raise CacheError(
                    "unsafe ONNX directory entry: {}".format(candidate))
            directories.append(candidate.relative_to(root).as_posix())
        for name in file_names:
            if (current_path == root and name in _ONNX_METADATA):
                continue
            candidate = current_path / name
            if candidate.is_symlink() or not candidate.is_file():
                raise CacheError(
                    "unsafe ONNX file entry: {}".format(candidate))
            files.append({
                "path": candidate.relative_to(root).as_posix(),
                "bytes": candidate.stat().st_size,
                "sha256": _sha256(candidate),
            })
    return {"directories": directories, "files": files}


def _argument_value(command: typing.Sequence[str],
                    prefix: str) -> typing.Optional[str]:
    return next((value[len(prefix):]
                 for value in command if value.startswith(prefix)), None)


def _normalized_commands(
    commands: typing.Sequence[typing.Tuple[typing.List[str], int]]
) -> typing.List[typing.Dict[str, typing.Any]]:
    normalized = []
    for command, timeout in commands:
        arguments = []
        for value in command[1:]:
            replacement = value
            for prefix in _ENGINE_ARGUMENTS:
                if value.startswith(prefix):
                    replacement = prefix + "<path>"
                    break
            arguments.append(replacement)
        normalized.append({
            "builder": pathlib.Path(command[0]).name,
            "arguments": arguments,
            "timeout": timeout,
        })
    return normalized


def _linked_libraries(executable: pathlib.Path) -> typing.List[pathlib.Path]:
    result = subprocess.run(["ldd", str(executable)],
                            capture_output=True,
                            check=False,
                            text=True,
                            timeout=30)
    if result.returncode != 0:
        raise CacheError("ldd failed for {}: {}".format(
            executable, (result.stderr or result.stdout).strip()))
    paths = []
    for line in result.stdout.splitlines():
        match = _LDD_PATH.search(line)
        if match:
            candidate = pathlib.Path(match.group(1)).resolve(strict=True)
            if candidate.is_file():
                paths.append(candidate)
    return paths


def _plugin_libraries(executable: pathlib.Path) -> typing.List[pathlib.Path]:
    paths = []
    configured = os.environ.get("EDGELLM_PLUGIN_PATH", "").strip()
    if configured:
        plugin = pathlib.Path(configured).resolve(strict=True)
        if not plugin.is_file():
            raise CacheError(
                "configured Edge-LLM plugin is not a regular file: {}".format(
                    plugin))
        paths.append(plugin)
    current = executable.parent
    for _ in range(6):
        paths.extend(current.glob("libNvInfer_edgellm_plugin.so*"))
        paths.extend(
            plugin for directory in (current / "lib", current / "lib64")
            for plugin in directory.glob("libNvInfer_edgellm_plugin.so*"))
        if current == current.parent:
            break
        current = current.parent
    return sorted(
        {path.resolve(strict=True)
         for path in paths if path.is_file()})


def _builder_descriptor(
    commands: typing.Sequence[typing.Tuple[typing.List[str], int]]
) -> typing.Tuple[typing.List[typing.Dict[str, typing.Any]],
                  typing.List[pathlib.Path]]:
    executables = sorted({
        pathlib.Path(command[0]).resolve(strict=True)
        for command, _ in commands
    })
    inputs = set(executables)
    plugins = set()
    for executable in executables:
        if not executable.is_file():
            raise CacheError(
                "builder executable is missing: {}".format(executable))
        inputs.update(_linked_libraries(executable))
        discovered_plugins = _plugin_libraries(executable)
        inputs.update(discovered_plugins)
        plugins.update(discovered_plugins)
    descriptors = []
    for path in sorted(inputs):
        descriptor = _regular_file_descriptor(path)
        descriptor["role"] = "builder" if path in executables else "library"
        descriptors.append(descriptor)
    return descriptors, sorted(plugins)


def _nvidia_smi_gpu_descriptor() -> typing.Dict[str, str]:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    selected_device = visible_devices.partition(",")[0].strip() or "0"
    query = subprocess.run([
        "nvidia-smi", "-i", selected_device,
        "--query-gpu=name,compute_cap,driver_version",
        "--format=csv,noheader,nounits"
    ],
                           capture_output=True,
                           check=False,
                           text=True,
                           timeout=30)
    if query.returncode != 0 or not query.stdout.strip():
        raise CacheError(
            "GPU identity is unavailable; refusing engine cache reuse")
    rows = [line.strip() for line in query.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise CacheError(
            "selected GPU identity is ambiguous; refusing engine cache reuse")
    fields = [field.strip() for field in rows[0].split(",")]
    if len(fields) != 3 or any(not field for field in fields):
        raise CacheError(
            "selected GPU identity is malformed; refusing engine cache reuse")
    return {
        "name": fields[0],
        "compute_capability": fields[1],
        "driver_version": fields[2],
    }


def _cuda_driver_gpu_descriptor() -> typing.Dict[str, str]:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    selected = visible_devices.partition(",")[0].strip()
    ordinal = int(selected) if selected.isdecimal() else 0
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGetName.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int
    ]
    cuda.cuDeviceGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int
    ]
    cuda.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    device = ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    major = ctypes.c_int()
    minor = ctypes.c_int()
    driver = ctypes.c_int()
    calls = (
        cuda.cuInit(0),
        cuda.cuDeviceGet(ctypes.byref(device), ordinal),
        cuda.cuDeviceGetName(name, len(name), device),
        cuda.cuDeviceGetAttribute(
            ctypes.byref(major), _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            device),
        cuda.cuDeviceGetAttribute(
            ctypes.byref(minor), _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            device),
        cuda.cuDriverGetVersion(ctypes.byref(driver)),
    )
    if any(result != 0 for result in calls):
        raise CacheError("CUDA driver could not identify the selected GPU")
    driver_identity = str(driver.value)
    driver_path = pathlib.Path("/proc/driver/nvidia/version")
    if driver_path.is_file():
        driver_identity = "kernel-" + _sha256(driver_path)
    return {
        "name": name.value.decode("utf-8"),
        "compute_capability": "{}.{}".format(major.value, minor.value),
        "driver_version": driver_identity,
    }


def _target_descriptor() -> typing.Dict[str, typing.Any]:
    try:
        gpu = _nvidia_smi_gpu_descriptor()
    except (CacheError, OSError, subprocess.SubprocessError):
        gpu = _cuda_driver_gpu_descriptor()
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "gpu": gpu,
    }


def _platform_descriptor(image_identity: str, cuda_version, trt_version,
                         trt_rtx_version,
                         lunowud) -> typing.Dict[str, typing.Any]:
    descriptor = _target_descriptor()
    descriptor.update({
        "cuda_version":
        cuda_version if cuda_version is not None else "<unset>",
        "trt_version":
        trt_version if trt_version is not None else "<unset>",
        "trt_rtx_version":
        trt_rtx_version if trt_rtx_version is not None else "<unset>",
        "job_image":
        image_identity,
        "lunowud":
        lunowud if lunowud is not None else "<unset>",
    })
    return descriptor


def _remote_descriptor(commands, runner, image_identity, cuda_version,
                       trt_version, trt_rtx_version, lunowud):
    builders = sorted({command[0] for command, _ in commands})
    result = runner([
        "python3", "-m", _REMOTE_HELPER, "describe",
        json.dumps(builders, separators=(",", ":")), image_identity,
        json.dumps([cuda_version, trt_version, trt_rtx_version, lunowud])
    ], 900)
    if not result.get("success"):
        raise CacheError(
            "remote engine cache fingerprinting failed: {}".format(
                result.get("error") or result.get("output", "unknown error")))
    line = next((value for value in result.get("output", "").splitlines()
                 if value.startswith(_REMOTE_DESCRIPTOR_MARKER)), None)
    if line is None:
        raise CacheError("remote engine cache fingerprint is missing")
    descriptor = json.loads(line[len(_REMOTE_DESCRIPTOR_MARKER):])
    if (not isinstance(descriptor, dict) or descriptor.get("schema_version")
            != "edgellm-ci-remote-engine-descriptor/v2"):
        raise CacheError("remote engine cache fingerprint schema is invalid")
    builders = descriptor.get("builders")
    plugins = descriptor.get("plugins")
    target = descriptor.get("target")
    if (not isinstance(builders, list) or not isinstance(plugins, list)
            or not all(isinstance(value, str) for value in plugins)
            or not isinstance(target, dict)):
        raise CacheError("remote engine cache fingerprint payload is invalid")
    required = ("system", "machine", "cuda_version", "trt_version",
                "trt_rtx_version", "job_image", "lunowud")
    gpu = target.get("gpu")
    if (any(not isinstance(target.get(name), str) or
            (not target[name] and name != "lunowud")
            for name in required) or not isinstance(gpu, dict) or any(
                not isinstance(gpu.get(name), str) or not gpu[name]
                for name in ("name", "compute_capability", "driver_version"))):
        raise CacheError("remote engine cache platform identity is incomplete")
    return builders, [pathlib.Path(value) for value in plugins], target


def _remote_probe_engines(bundle: pathlib.Path,
                          plugin_paths: typing.Sequence[pathlib.Path], runner,
                          trtexec_path: str) -> bool:
    engine_paths = sorted(bundle.rglob("*.engine"))
    if not engine_paths:
        return False
    for engine in engine_paths:
        command = [
            trtexec_path, "--loadEngine={}".format(engine), "--skipInference"
        ]
        command.extend("--dynamicPlugins={}".format(path)
                       for path in plugin_paths)
        if not runner(command, 900).get("success"):
            return False
    return True


def _bundle_roots(commands: typing.Sequence[typing.Tuple[typing.List[str],
                                                         int]],
                  base: pathlib.Path) -> typing.List[pathlib.PurePosixPath]:
    resolved_base = base.resolve(strict=False)
    roots = set()
    for command, _ in commands:
        value = _argument_value(command, "--engineDir=")
        if not value:
            continue
        output = pathlib.Path(value).resolve(strict=False)
        try:
            relative = output.relative_to(resolved_base)
        except ValueError as error:
            raise CacheError(
                "engine output is outside its TestConfig bundle root: {}".
                format(output)) from error
        if not relative.parts:
            raise CacheError("engine bundle root cannot be the model root")
        roots.add(pathlib.PurePosixPath(*relative.parts))
    ordered = sorted(roots,
                     key=lambda item: (len(item.parts), item.as_posix()))
    selected = []
    for root in ordered:
        nested = False
        for parent in selected:
            try:
                root.relative_to(parent)
                nested = True
                break
            except ValueError:
                pass
        if not nested:
            selected.append(root)
    return selected


def _install_bundle(source_base: pathlib.Path, target_base: pathlib.Path,
                    roots: typing.Sequence[pathlib.PurePosixPath]) -> None:
    staged = []
    backups = []
    installed = []
    preserved_backups = set()
    target_base.mkdir(parents=True, exist_ok=True)
    try:
        for relative in roots:
            source = source_base.joinpath(*relative.parts)
            artifact_bundle.validate_tree(source)
            destination = target_base.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(".{}.restore.{}".format(
                destination.name,
                uuid.uuid4().hex))
            os.rename(str(source), str(temporary))
            staged.append((temporary, destination))
        for temporary, destination in staged:
            backup = destination.with_name(".{}.backup.{}".format(
                destination.name,
                uuid.uuid4().hex))
            if destination.exists():
                os.rename(str(destination), str(backup))
                backups.append((backup, destination))
            os.rename(str(temporary), str(destination))
            installed.append(destination)
        for backup, _ in backups:
            shutil.rmtree(str(backup), ignore_errors=True)
    except BaseException:
        for destination in reversed(installed):
            with contextlib.suppress(OSError):
                if destination.exists():
                    shutil.rmtree(str(destination))
        for backup, destination in reversed(backups):
            try:
                if destination.exists():
                    shutil.rmtree(str(destination))
                os.rename(str(backup), str(destination))
            except OSError:
                preserved_backups.add(backup)
        raise
    finally:
        for temporary, _ in staged:
            shutil.rmtree(str(temporary), ignore_errors=True)
        for backup, _ in backups:
            if backup not in preserved_backups:
                shutil.rmtree(str(backup), ignore_errors=True)


def _probe_engines(bundle: pathlib.Path,
                   plugin_paths: typing.Sequence[pathlib.Path],
                   trt_rtx_version=None) -> bool:
    try:
        if trt_rtx_version:
            import tensorrt_rtx as tensorrt
        else:
            import tensorrt
        for plugin in plugin_paths:
            ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)
        logger = tensorrt.Logger(tensorrt.Logger.ERROR)
        runtime = tensorrt.Runtime(logger)
        engine_paths = sorted(bundle.rglob("*.engine"))
        if not engine_paths:
            return False
        for path in engine_paths:
            with path.open("rb") as stream:
                with mmap.mmap(stream.fileno(), 0,
                               access=mmap.ACCESS_READ) as serialized:
                    engine = runtime.deserialize_cuda_engine(serialized)
                    if engine is None:
                        return False
                    del engine
        return True
    except Exception:
        return False


class EngineBundleCache:
    """Cache coordinator for one TestConfig engine bundle.

    Attributes:
        key: Content key covering ONNX, build commands, builder payload, and platform.
    """

    def __init__(self,
                 config,
                 commands,
                 settings: "cache_config.EngineCacheConfig",
                 store: typing.Optional[artifact_store.ArtifactStore],
                 cuda_version,
                 trt_version,
                 trt_rtx_version,
                 lunowud,
                 logger=None,
                 probe=None,
                 remote_runner=None,
                 trtexec_path=None,
                 recorder=None):
        """Initialize a fail-open cache coordinator.

        Args:
            config: TestConfig that owns the engine output root.
            commands: Generated engine builder commands and timeouts.
            settings: Validated cache mode and engine identity settings.
            store: Caller-owned storage, or None when caching is off.
            cuda_version: Declared target CUDA version.
            trt_version: Declared target TensorRT version, or None for RTX-only configuration.
            trt_rtx_version: RTX version, or None to validate with standard TensorRT.
            lunowud: Incoming compiler flags recorded in the fingerprint; does not change the build environment.
            logger: Optional pytest logger.
            probe: Optional engine-deserialization callback for tests.
            remote_runner: Optional command callback for a shared-storage board.
            trtexec_path: Target-side trtexec used to validate remote bundles.
            recorder: Telemetry recorder supplied by execution setup; absent disables recording.
        """
        self._recorder = recorder or recording.Recorder()
        self._logger = logger
        self._commands = commands
        self._probe = probe or functools.partial(
            _probe_engines, trt_rtx_version=trt_rtx_version)
        self._mode = CacheMode(settings.mode)
        self._store = store
        self._base = pathlib.Path(config.get_engine_base_dir())
        self._roots = []
        self._plugin_paths = []
        self._kind = ""
        self._engine_descriptor = None
        self.key = ""
        if self._mode is CacheMode.OFF:
            started = time.monotonic()
            _cache_event(self._recorder,
                         logger,
                         "engine",
                         "lookup",
                         started,
                         "policy-disabled",
                         detail="policy-disabled")
            return
        if not commands:
            return
        key_started = time.monotonic()
        try:
            self._roots = _bundle_roots(commands, self._base)
            if not self._roots:
                raise CacheError(
                    "no engine output roots were found in build commands")
            if remote_runner is None:
                builders, self._plugin_paths = _builder_descriptor(commands)
                platform_identity = _platform_descriptor(
                    settings.image_identity, cuda_version, trt_version,
                    trt_rtx_version, lunowud)
            else:
                if not trtexec_path:
                    raise CacheError(
                        "remote engine validation requires trtexec")
                builders, self._plugin_paths, platform_identity = _remote_descriptor(
                    commands, remote_runner, settings.image_identity,
                    cuda_version, trt_version, trt_rtx_version, lunowud)

                def remote_probe(bundle, plugins):
                    return _remote_probe_engines(bundle, plugins,
                                                 remote_runner, trtexec_path)

                self._probe = remote_probe
            if platform_identity["gpu"]["name"] in settings.excluded_gpu_names:
                raise CacheError(
                    "engine cache is performance-gated for {}".format(
                        platform_identity["gpu"]["name"]))
            onnx_inputs = []
            seen = set()
            for command, _ in commands:
                value = _argument_value(command, "--onnxDir=")
                if value and value not in seen:
                    seen.add(value)
                    onnx_inputs.append(
                        _tree_descriptor(
                            str(pathlib.Path(value).resolve(strict=True))))
            if not onnx_inputs:
                raise CacheError("no ONNX inputs were found in build commands")
            normalized_commands = _normalized_commands(commands)
            engine_descriptor = {
                "schema_version": "edgellm-ci-engine-descriptor/v1",
                "artifact": "trt-engine-bundle",
                "builders": builders,
                "platform": platform_identity,
                "epoch": settings.epoch,
                "commands": normalized_commands,
                "onnx": onnx_inputs,
            }
            self.key = _content_key(engine_descriptor)
            logical_descriptor = {
                "schema_version": "edgellm-ci-engine-kind/v1",
                "commands": normalized_commands,
                "platform": {
                    "system":
                    platform_identity["system"],
                    "machine":
                    platform_identity["machine"],
                    "gpu_name":
                    platform_identity["gpu"]["name"],
                    "compute_capability":
                    platform_identity["gpu"]["compute_capability"],
                    "cuda_version":
                    platform_identity["cuda_version"],
                    "trt_version":
                    platform_identity["trt_version"],
                    "trt_rtx_version":
                    platform_identity["trt_rtx_version"],
                },
            }
            self._kind = (_ENGINE_KIND_PREFIX +
                          _content_key(logical_descriptor)[:24])
            self._engine_descriptor = engine_descriptor
            _cache_event(self._recorder, self._logger, self._kind, "key",
                         key_started, "ready", self.key)
        except (CacheError, OSError, RuntimeError, subprocess.SubprocessError,
                ValueError) as error:
            _log(logger, "warning", "TensorRT cache disabled: %s", error)
            decision = ("restore-cost-gate" if "performance-gated"
                        in str(error) else "unrepresentable-input")
            _cache_event(self._recorder,
                         logger,
                         "engine",
                         "lookup",
                         key_started,
                         decision,
                         detail=("unresolved-image-identity" if str(error)
                                 == "unresolved-image-identity" else decision))
            self._mode = CacheMode.OFF

    @classmethod
    def from_descriptor(cls,
                        base,
                        roots,
                        descriptor,
                        logical,
                        plugins,
                        settings: "cache_config.EngineCacheConfig",
                        store: typing.Optional[artifact_store.ArtifactStore],
                        probe=None,
                        recorder=None):
        """Reuse bundle storage with an independently verified engine key."""
        instance = cls.__new__(cls)
        instance._recorder = recorder or recording.Recorder()
        instance._logger = None
        instance._commands = []
        instance._probe = probe or _probe_engines
        instance._mode = CacheMode(settings.mode)
        instance._store = store
        instance._base = pathlib.Path(base)
        instance._roots = roots
        instance._plugin_paths = plugins
        instance._engine_descriptor = descriptor
        instance.key = _content_key(descriptor)
        instance._kind = "server-engine-" + _content_key(logical)[:24]
        return instance

    @property
    def enabled(self) -> bool:
        """Return whether strict cache identity was established."""
        return self._mode is not CacheMode.OFF and bool(self.key)

    def prepare_build(self) -> None:
        """Remove declared bundle roots before rebuilding after a cache miss."""
        if not self.enabled:
            return
        try:
            for relative in self._roots:
                destination = self._base.joinpath(*relative.parts)
                if destination.is_symlink():
                    destination.unlink()
                elif destination.exists():
                    if not destination.is_dir():
                        raise CacheError(
                            "engine output root is not a directory: {}".format(
                                destination))
                    shutil.rmtree(str(destination))
        except (CacheError, OSError) as error:
            _log(
                self._logger, "warning",
                "Could not clean TensorRT engine roots; disabling publication: %s",
                error)
            self._mode = CacheMode.OFF

    def restore_bundle(self) -> bool:
        """Restore and deserialize-probe a complete bundle; return hit status."""
        if not self.enabled:
            return False
        started = time.monotonic()
        if not self._mode.reads:
            _cache_event(self._recorder,
                         self._logger,
                         self._kind,
                         "restore",
                         started,
                         "forced-cold",
                         self.key,
                         detail="forced-cold")
            return False
        miss_reason = "not-found"
        miss_field = ""
        diagnostics = []

        def report_rejection(namespace, reason, error, metadata):
            nonlocal miss_reason, miss_field
            if reason == "not-found":
                engine_diagnostics.append(diagnostics, namespace, "not-found")
                return
            miss_reason = reason
            if reason == "descriptor-change":
                try:
                    miss_field = cache_events.changed_field(
                        metadata.get("key_descriptor", {}),
                        self._engine_descriptor)
                except (OSError, ValueError, AttributeError):
                    miss_field = "unknown"
            _log(self._logger, "warning",
                 "Ignoring TensorRT engine cache entry %s: %s", namespace,
                 error)
            engine_diagnostics.append(diagnostics,
                                      namespace,
                                      miss_reason,
                                      current=self._engine_descriptor,
                                      metadata=metadata)

        def rejected(namespace, reason, error, metadata):
            report_rejection(namespace, reason.value, error, metadata)

        try:
            with self._store.retrieve_candidates(
                    self._kind, self.key, self._roots,
                    on_rejection=rejected) as candidates:
                for candidate in candidates:
                    try:
                        if not self._probe(candidate.path, self._plugin_paths):
                            report_rejection(
                                candidate.source, "deserialization-failure",
                                CacheError(
                                    "TensorRT could not deserialize every cached engine"
                                ), None)
                            continue
                        files, size = artifact_bundle.tree_size(candidate.path)
                        _install_bundle(candidate.path, self._base,
                                        self._roots)
                    except (KeyError, TypeError, ValueError, CacheError,
                            OSError) as error:
                        if isinstance(error,
                                      artifact_store.InvalidInventoryError):
                            reason = "invalid-inventory"
                        elif isinstance(error,
                                        (KeyError, TypeError, ValueError)):
                            reason = "invalid-manifest"
                        else:
                            reason = "corruption"
                        report_rejection(candidate.source, reason, error, None)
                        continue
                    engine_diagnostics.append(diagnostics, candidate.source,
                                              "hit")
                    result = {
                        "diagnostics": diagnostics,
                        "namespace": candidate.source,
                        "files": files,
                        "bytes": size,
                    }
                    _cache_event(self._recorder, self._logger, self._kind,
                                 "restore", started, "hit", self.key, result)
                    return True
        except (CacheError, OSError) as error:
            # Storage setup and iteration failures are misses, so builders can run.
            report_rejection("cache", "corruption", error, None)
        _cache_event(self._recorder,
                     self._logger,
                     self._kind,
                     "restore",
                     started,
                     "miss",
                     self.key,
                     result={
                         "field": miss_field,
                         "diagnostics": diagnostics
                     },
                     detail=miss_reason)
        return False

    def publish_bundle(self) -> None:
        """Replace the latest bundle after all builders succeed."""
        if not self.enabled or not self._mode.writes:
            return
        started = time.monotonic()
        stage = "access-probe"
        try:
            self._store.check_publication_access(self._kind)
            stage = "deserialize"
            if not self._probe(self._base, self._plugin_paths):
                raise CacheError(
                    "refusing to publish an invalid TensorRT engine bundle")
            stage = "publish"
            published = self._store.publish(self._base, self._kind, self.key,
                                            self._roots,
                                            self._engine_descriptor)
            result = {
                "namespace": published.source,
                "files": published.files,
                "bytes": published.bytes,
            }
            _cache_event(self._recorder, self._logger, self._kind, "publish",
                         started, "published", self.key, result)
        except (CacheError, OSError, ValueError) as error:
            _log(self._logger, "warning",
                 "TensorRT engine cache publish failed open: %s", error)
            _cache_event(
                self._recorder,
                self._logger,
                self._kind,
                "publish",
                started,
                "error",
                self.key,
                result={
                    "namespace": error.source,
                    "field": error.stage,
                } if isinstance(error, artifact_store.PublicationError) else
                {"field": stage},
                detail=str(error))


def _describe_remote(builders_json: str, image_identity: str,
                     run_settings_json: str) -> typing.Dict[str, typing.Any]:
    cuda_version, trt_version, trt_rtx_version, lunowud = json.loads(
        run_settings_json)
    builders = json.loads(builders_json)
    if (not isinstance(builders, list) or not builders
            or any(not isinstance(value, str) or not value
                   for value in builders)):
        raise CacheError("remote builder list is invalid")
    descriptors, plugins = _builder_descriptor([([value], 0)
                                                for value in builders])
    return {
        "schema_version":
        "edgellm-ci-remote-engine-descriptor/v2",
        "builders":
        descriptors,
        "plugins": [str(path) for path in plugins],
        "target":
        _platform_descriptor(image_identity, cuda_version, trt_version,
                             trt_rtx_version, lunowud),
    }


def _main(argv: typing.Sequence[str]) -> int:
    if len(argv) != 4 or argv[0] != "describe":
        raise SystemExit(
            "usage: python3 -m tests.defs.utils.engine_cache describe <builders-json> <image-identity> <run-settings-json>"
        )
    descriptor = _describe_remote(argv[1], argv[2], argv[3])
    print(_REMOTE_DESCRIPTOR_MARKER + json.dumps(descriptor, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))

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
"""Plugin-layer insertion on TensorRT and TensorRT-RTX.

The GPU-free tests cover dispatch and TensorRT module selection. The
integration test inserts a plugin through the plugin library's conduit path,
which TensorRT-RTX needs and TensorRT also supports, and builds an engine.
"""

import ctypes
import importlib
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tensorrt_edgellm._native import dependencies
from tensorrt_edgellm.builder.core.plugin_layer import (PluginLayerInserter,
                                                        add_plugin_v3)


class _Network:
    """A network whose Python API may or may not have add_plugin_v3."""

    def __init__(self, native: bool):
        self.calls = []
        if native:
            self.add_plugin_v3 = lambda inputs, shape_inputs, plugin: (
                self.calls.append(("native", inputs, shape_inputs, plugin)
                                  ) or "native_layer")


class _Inserter:

    def __init__(self):
        self.calls = []

    def add_plugin_v3(self, network, inputs, shape_inputs, plugin):
        self.calls.append((network, inputs, shape_inputs, plugin))
        return "inserted_layer"


_LINUX_KEY = ("__pybind11_module_local_v11_system_libstdcpp_gxx_abi_1xxx_"
              "use_cxx11_abi_1__")
_WINDOWS_KEY = "__pybind11_module_local_v11_TRTPyBinds_abi_mt_mscver1942__"
_CAPSULE_NAME = ctypes.create_string_buffer(b"St9type_info")


def _fake_library():
    """A plugin library whose own ABI ID matches neither binding below."""
    return types.SimpleNamespace(
        edgellmPybind11PlatformAbiId=lambda: b"msvc_md_mscver19",
        edgellmTypeInfoCapsuleName=lambda: ctypes.addressof(_CAPSULE_NAME),
        edgellmTensorRTTypeInfo=lambda kind: 0x1000 + kind,
        edgellmAddPluginV3=lambda *args: 0)


def _fake_binding_object(key, accepted_abi_id, tried):
    """A pybind11 object whose conduit accepts one ABI ID."""
    from tensorrt_edgellm.builder.core import plugin_layer

    def conduit(self, abi_id, type_info, pointer_kind):
        tried.append(abi_id)
        if abi_id != accepted_abi_id:
            return None
        return plugin_layer._capsule_new(0x5678,
                                         ctypes.addressof(_CAPSULE_NAME), None)

    attributes = {"_pybind11_conduit_v1_": conduit}
    if key:
        attributes[key] = None
    return type("ITensor", (), attributes)()


def test_binding_abi_ids_read_both_spellings():
    from tensorrt_edgellm.builder.core.plugin_layer import binding_abi_ids

    assert binding_abi_ids(_fake_binding_object(_LINUX_KEY, b"", [])) == [
        b"_system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_1",
        b"system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_1"
    ]
    assert binding_abi_ids(_fake_binding_object(_WINDOWS_KEY, b"", [])) == [
        b"_TRTPyBinds_abi_mt_mscver1942", b"TRTPyBinds_abi_mt_mscver1942"
    ]
    assert binding_abi_ids(_fake_binding_object(None, b"", [])) == []


@pytest.mark.parametrize(
    ("key", "accepted"),
    ((_LINUX_KEY, b"system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_1"),
     (_WINDOWS_KEY, b"_TRTPyBinds_abi_mt_mscver1942"),
     (None, b"msvc_md_mscver19")))
def test_conduit_uses_the_binding_abi_id(key, accepted):
    """The binding's ABI ID, not the plugin library's, opens the conduit."""
    inserter = PluginLayerInserter(_fake_library())
    tried = []
    assert inserter._pointer(_fake_binding_object(key, accepted, tried),
                             1) == 0x5678
    assert tried[-1] == accepted
    tried.clear()
    assert inserter._pointer(_fake_binding_object(key, accepted, tried),
                             1) == 0x5678
    assert tried == [accepted]


def test_conduit_rejection_names_the_abi_ids_it_tried():
    inserter = PluginLayerInserter(_fake_library())
    with pytest.raises(TypeError, match="TRTPyBinds_abi_mt_mscver1942"):
        inserter._pointer(_fake_binding_object(_WINDOWS_KEY, b"other", []), 1)


def test_python_add_plugin_v3_is_used_when_present():
    network = _Network(native=True)
    inserter = _Inserter()
    layer = add_plugin_v3(network, ("x", ), (), "plugin", inserter)
    assert layer == "native_layer"
    assert network.calls == [("native", ["x"], [], "plugin")]
    assert inserter.calls == []


def test_plugin_library_inserts_when_python_api_lacks_add_plugin_v3():
    network = _Network(native=False)
    inserter = _Inserter()
    layer = add_plugin_v3(network, ["x"], [], "plugin", inserter)
    assert layer == "inserted_layer"
    assert inserter.calls == [(network, ["x"], [], "plugin")]


def test_missing_add_plugin_v3_without_plugin_library_fails():
    with pytest.raises(RuntimeError, match="no add_plugin_v3"):
        add_plugin_v3(_Network(native=False), ["x"], [], "plugin", None)


def test_plugin_library_without_insertion_entry_points_fails():
    from tensorrt_edgellm._native.plugin_library import plugin_library_name

    with pytest.raises(RuntimeError,
                       match=f"rebuild {re.escape(plugin_library_name())}"):
        PluginLayerInserter(types.SimpleNamespace())


def test_tensorrt_rtx_is_imported_as_tensorrt(monkeypatch):
    rtx = types.ModuleType("tensorrt_rtx")
    real_import = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name == "tensorrt":
            raise ImportError("No module named 'tensorrt'")
        if name == "tensorrt_rtx":
            return rtx
        return real_import(name, *args, **kwargs)

    # setitem, not delitem: teardown then removes the alias even when the host
    # had no tensorrt entry to restore.
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    monkeypatch.setattr(dependencies.importlib, "import_module", import_module)
    assert dependencies.import_tensorrt() is rtx
    assert sys.modules["tensorrt"] is rtx


@pytest.mark.parametrize("error", (ImportError, OSError))
def test_builder_package_imports_when_tensorrt_cannot_load(monkeypatch, error):
    """A model-specific build imports the builder package without TensorRT."""
    import tensorrt_edgellm.builder as builder_package

    def fail():
        raise error("TensorRT cannot load")

    monkeypatch.setattr(dependencies, "import_tensorrt", fail)
    importlib.reload(builder_package)


def test_tensorrt_is_preferred(monkeypatch):
    enterprise = types.ModuleType("tensorrt")
    monkeypatch.setitem(sys.modules, "tensorrt", enterprise)
    assert dependencies.import_tensorrt() is enterprise


@pytest.mark.parametrize(
    ("name", "version", "platform", "soname"),
    (("tensorrt", "10.16.1.11", "linux", "libnvinfer.so.10"),
     ("tensorrt_rtx", "1.8.1.60", "linux", "libtensorrt_rtx.so.1"),
     ("tensorrt", "10.16.1.11", "win32", "nvinfer_10.dll"),
     ("tensorrt_rtx", "1.8.1.40", "win32", "tensorrt_rtx_1_8.dll")))
def test_runtime_library_matches_python_package(monkeypatch, name, version,
                                                platform, soname):
    """The runtime library name follows the Python package and the OS."""
    module = types.ModuleType(name)
    module.__version__ = version
    monkeypatch.setattr(dependencies.sys, "platform", platform)
    assert dependencies._runtime_soname(module) == soname


@pytest.mark.parametrize("platform", ("win32", "linux"))
def test_plugin_library_dependencies_resolve_from_path_on_windows(
        monkeypatch, tmp_path, platform):
    """On Windows, the plugin library loads with the standard DLL search order,
    which includes PATH; Python 3.8+ otherwise ignores PATH for its
    dependencies. Nothing changes the DLL search of other libraries."""
    _tensorrt()
    from tensorrt_edgellm.builder.core import builder

    loaded = []
    monkeypatch.setattr(builder.sys, "platform", platform)
    monkeypatch.setattr(
        builder.ctypes, "CDLL", lambda path, **kwargs: loaded.append(
            (path, kwargs)) or "handle")
    monkeypatch.setattr(builder.os,
                        "add_dll_directory",
                        lambda path: pytest.fail("process-wide DLL directory"),
                        raising=False)
    plugin = tmp_path / "NvInfer_edgellm_plugin.dll"
    plugin.write_bytes(b"")

    assert builder.load_plugin_library(str(plugin)) == "handle"
    expected = ({
        "winmode": builder._LOAD_WITH_ALTERED_SEARCH_PATH
    } if platform == "win32" else {
        "mode": builder.ctypes.RTLD_GLOBAL
    })
    assert loaded == [(str(plugin), expected)]


def _tensorrt():
    try:
        return dependencies.import_tensorrt()
    except (ImportError, OSError):
        # OSError: the bindings are installed but their library is not loadable.
        pytest.skip("TensorRT Python bindings are not available")


@pytest.mark.parametrize(("rtx", "single_value_shape"), [(True, ()),
                                                         (False, (1, ))])
def test_single_value_scale_is_rank_zero_only_on_tensorrt_rtx(
        monkeypatch, rtx, single_value_shape):
    trt = _tensorrt()
    from tensorrt_edgellm.builder.ops import backend

    monkeypatch.setattr(backend, "is_tensorrt_rtx", lambda module: rtx)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    net = backend.Net(builder, network)
    assert tuple(net.scale_const(np.array([0.5]), np.float32,
                                 "s").shape) == single_value_shape
    assert tuple(net.scale_const(0.25, np.float16,
                                 "s").shape) == single_value_shape
    assert tuple(
        net.scale_const(np.array([0.5, 0.25]), np.float32, "s").shape) == (2, )


def _plugin_library_path(repo_root: Path) -> Path:
    from tensorrt_edgellm._native.plugin_library import (
        find_plugin_library, plugin_library_candidates)

    path = Path(
        os.environ.get(
            "EDGELLM_PLUGIN_LIB",
            find_plugin_library(repo_root)
            or plugin_library_candidates(repo_root)[0]))
    if not path.is_file():
        pytest.skip(f"{path} is not built")
    return path


def test_plugin_library_inserts_plugin_layer_that_builds(repo_root):
    trt = _tensorrt()
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    library = ctypes.CDLL(str(_plugin_library_path(repo_root)),
                          mode=ctypes.RTLD_GLOBAL)

    hidden = 4096
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x = network.add_input("x", trt.float16, (-1, hidden))
    gamma = network.add_input("gamma", trt.float16, (hidden, ))
    creator = trt.get_plugin_registry().get_creator("RmsNormPlugin", "1", "")
    assert creator is not None
    eps = np.array([1e-6], dtype=np.float32)
    weight_before_cast = np.array([0], dtype=np.int32)
    plugin = creator.create_plugin(
        "rms_norm",
        trt.PluginFieldCollection([
            trt.PluginField("rms_norm_eps", eps, trt.PluginFieldType.FLOAT32),
            trt.PluginField("weight_before_cast", weight_before_cast,
                            trt.PluginFieldType.INT32)
        ]), trt.TensorRTPhase.BUILD)
    assert plugin is not None

    layers_before = network.num_layers
    layer = PluginLayerInserter(library).add_plugin_v3(network, [x, gamma], [],
                                                       plugin)
    assert layer is not None
    assert network.num_layers == layers_before + 1
    assert layer.type == trt.LayerType.PLUGIN_V3
    assert layer.num_inputs == 2
    assert layer.get_input(0).name == "x"
    output = layer.get_output(0)
    assert output.dtype == trt.float16
    assert tuple(output.shape) == (-1, hidden)
    network.mark_output(output)

    profile = builder.create_optimization_profile()
    profile.set_shape("x", (1, hidden), (4, hidden), (8, hidden))
    config = builder.create_builder_config()
    config.add_optimization_profile(profile)
    assert builder.build_serialized_network(network, config) is not None

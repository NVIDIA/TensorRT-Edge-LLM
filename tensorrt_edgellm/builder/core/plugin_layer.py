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
"""Add ``IPluginV3`` layers on TensorRT and TensorRT-RTX.

TensorRT's Python ``INetworkDefinition`` has ``add_plugin_v3``. TensorRT-RTX's
does not, so the plugin library inserts the layer through the TensorRT-RTX
private network API, as TensorRT's ONNX parser does. The native objects behind
the Python handles come from the pybind11 conduit protocol
(https://github.com/pybind/pybind11/pull/5296).
"""

from __future__ import annotations

import ctypes
from typing import Dict, List, Optional, Sequence

from tensorrt_edgellm._native.plugin_library import plugin_library_name

_NETWORK_DEFINITION = 0
_TENSOR = 1
_PLUGIN_V3 = 2
_POINTER_KIND = b"raw_pointer_ephemeral"
_MODULE_LOCAL_PREFIX = "__pybind11_module_local_v"

# Private prototypes: other modules may change ctypes.pythonapi signatures.
_capsule_new = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p,
                                 ctypes.c_void_p, ctypes.c_void_p)(
                                     ("PyCapsule_New", ctypes.pythonapi))
_capsule_name = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object)(
    ("PyCapsule_GetName", ctypes.pythonapi))
_capsule_pointer = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object,
                                     ctypes.c_void_p)(("PyCapsule_GetPointer",
                                                       ctypes.pythonapi))


def binding_abi_ids(obj) -> List[bytes]:
    """The pybind11 platform ABI IDs the binding of ``obj`` may check.

    The conduit accepts only the binding's own ID. TensorRT's bindings set
    their own (on Windows, ``_TRTPyBinds_abi_mt_mscver<version>``), so the
    plugin library's compiler cannot predict it. pybind11 names a module-local
    type attribute ``__pybind11_module_local_v<N>`` + ``_`` + ID + ``__``,
    where the ``_`` is absent when the binding defines its compiler type, so
    the ID is read both ways.
    """
    for key in dir(type(obj)):
        if not (key.startswith(_MODULE_LOCAL_PREFIX) and key.endswith("__")):
            continue
        suffix = key[len(_MODULE_LOCAL_PREFIX):-2].lstrip("0123456789")
        ids = [suffix, suffix[1:]] if suffix.startswith("_") else [suffix]
        return [abi_id.encode() for abi_id in ids if abi_id]
    return []


class PluginLayerInserter:
    """Insert plugin layers through one loaded Edge-LLM plugin library."""

    def __init__(self, library: ctypes.CDLL) -> None:
        try:
            abi_id = library.edgellmPybind11PlatformAbiId
            capsule_name = library.edgellmTypeInfoCapsuleName
            type_info = library.edgellmTensorRTTypeInfo
            add = library.edgellmAddPluginV3
        except AttributeError as error:
            raise RuntimeError(
                "the plugin library cannot add plugin layers for this "
                f"TensorRT; rebuild {plugin_library_name()} from this "
                "Edge-LLM revision") from error
        abi_id.restype = ctypes.c_char_p
        abi_id.argtypes = []
        # A raw pointer, not c_char_p: PyCapsule keeps the name pointer, which
        # must outlive the capsule, and c_char_p would return a temporary copy.
        capsule_name.restype = ctypes.c_void_p
        capsule_name.argtypes = []
        type_info.restype = ctypes.c_void_p
        type_info.argtypes = [ctypes.c_int32]
        add.restype = ctypes.c_void_p
        add.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32, ctypes.c_void_p
        ]
        # The plugin library's own ID; the fallback for a binding whose types
        # name none (binding_abi_ids).
        self._library_abi_id = abi_id()
        self._abi_id: Optional[bytes] = None
        name = capsule_name()
        self._type_infos: Dict[int, object] = {
            kind: _capsule_new(type_info(kind), name, None)
            for kind in (_NETWORK_DEFINITION, _TENSOR, _PLUGIN_V3)
        }
        self._add = add

    def _pointer(self, obj, kind: int) -> int:
        conduit = getattr(obj, "_pybind11_conduit_v1_", None)
        if conduit is None:
            raise TypeError(
                f"{type(obj).__name__} does not support the pybind11 conduit "
                "protocol; use a TensorRT Python package built with pybind11 "
                ">= 2.11.2")
        if self._abi_id is not None:
            candidates = [self._abi_id]
        else:
            candidates = binding_abi_ids(obj) or [self._library_abi_id]
        capsule = None
        for abi_id in candidates:
            if abi_id:
                capsule = conduit(abi_id, self._type_infos[kind],
                                  _POINTER_KIND)
            if capsule is not None:
                self._abi_id = abi_id
                break
        if capsule is None:
            tried = ", ".join(c.decode() for c in candidates if c)
            raise TypeError(
                f"the TensorRT Python package rejected the pybind11 conduit "
                f"for {type(obj).__name__} (ABI IDs tried: {tried or 'none'})")
        pointer = _capsule_pointer(capsule, _capsule_name(capsule))
        if not pointer:
            raise TypeError(f"{type(obj).__name__} wraps a null pointer")
        return pointer

    def _pointers(self, tensors: Sequence[object]):
        return (ctypes.c_void_p *
                max(len(tensors), 1))(*(self._pointer(tensor, _TENSOR)
                                        for tensor in tensors))

    def add_plugin_v3(self, network, inputs: Sequence[object],
                      shape_inputs: Sequence[object], plugin):
        """Add ``plugin`` and return the new layer, or None if TensorRT
        rejects it, as ``INetworkDefinition.add_plugin_v3`` does.

        The caller keeps ``plugin`` alive until the network is built.
        """
        index = network.num_layers
        layer = self._add(self._pointer(network, _NETWORK_DEFINITION),
                          self._pointers(inputs), len(inputs),
                          self._pointers(shape_inputs), len(shape_inputs),
                          self._pointer(plugin, _PLUGIN_V3))
        if not layer:
            return None
        return network.get_layer(index)


def add_plugin_v3(network, inputs: Sequence[object],
                  shape_inputs: Sequence[object], plugin,
                  inserter: PluginLayerInserter | None):
    """Add a plugin layer with the TensorRT Python API when it has one.

    Returns the new layer, or None if TensorRT rejects it.
    """
    if hasattr(network, "add_plugin_v3"):
        return network.add_plugin_v3(list(inputs), list(shape_inputs), plugin)
    if inserter is None:
        raise RuntimeError(
            "this TensorRT Python package has no add_plugin_v3; build through "
            "a loaded Edge-LLM plugin library")
    return inserter.add_plugin_v3(network, inputs, shape_inputs, plugin)

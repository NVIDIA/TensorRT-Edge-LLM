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
"""Keep NVCC source-path-derived symbols stable across CI checkouts.

Engine-cache keys include full builder/plugin hashes. NVCC incorporates the
absolute source filename into anonymous-namespace symbols even with prefix maps
and fixed random seeds. Compile a verified, content-addressed source copy at a
stable path while keeping headers and build outputs in their job workspace.
"""

import argparse
import hashlib
import os
import pathlib
import stat
import sys
import tempfile


def _private_directory(path):
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("CUDA source mirror must be an absolute path")
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("CUDA source mirror cannot traverse symlinks")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError(
            "CUDA source mirror must be private to the compiler user")


def _source_identity(source, source_root, build_root):
    for root, prefix in ((build_root, "build/"), (source_root, "")):
        try:
            return prefix + source.relative_to(root).as_posix()
        except ValueError:
            continue
    return None


def mirrored_command(command, source_root, build_root, cache_root, compiler):
    """Verify a private immutable source copy and preserve quote-include lookup."""
    result = list(command)
    sources = [(index, pathlib.Path(value).resolve())
               for index, value in enumerate(command)
               if not value.startswith("-") and value.endswith(".cu")]
    if len(sources) != 1:
        return result
    index, source = sources[0]
    identity = _source_identity(source, source_root.resolve(),
                                build_root.resolve())
    if identity is None:
        return result
    payload = source.read_bytes()
    # Distinct sources and edited revisions need distinct compiler-visible paths.
    digest = hashlib.sha256(identity.encode() + b"\0" + payload).hexdigest()
    _private_directory(cache_root)
    directory = cache_root / digest
    _private_directory(directory)
    mirrored = directory / source.name
    if mirrored.exists() or mirrored.is_symlink():
        info = mirrored.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) & 0o077):
            raise ValueError(
                "CUDA source mirror entry is not a private regular file")
    # Verify existing entries too; atomic replacement prevents concurrent builds
    # from reading a partially written source file.
    if not mirrored.exists() or mirrored.read_bytes() != payload:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory,
                                             delete=False) as output:
                temporary = pathlib.Path(output.name)
                output.write(payload)
            temporary.replace(mirrored)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    result[index] = str(mirrored)
    # Restore source-local quote lookup before explicit quote paths. Using -I
    # would also change angle-include lookup and could select different headers.
    # Keep this flag visible to ccache; CMake enables NVCC host-option forwarding.
    result.insert(result.index(compiler) + 1, f"-iquote{source.parent}")
    result.append(f"-ffile-prefix-map={mirrored}=./{identity}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=pathlib.Path, required=True)
    parser.add_argument("--build-root", type=pathlib.Path, required=True)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a compiler command is required")
    cache_root = pathlib.Path(
        os.environ.get("EDGELLM_CUDA_SOURCE_CACHE_DIR",
                       f"/tmp/edgellm-cuda-sources-{os.geteuid()}"))
    try:
        command = mirrored_command(command, args.source_root, args.build_root,
                                   cache_root, args.compiler)
    except (OSError, ValueError) as error:
        # Mirror failures may reduce cache reuse but must not block compilation.
        print(
            f"WARN: CUDA source normalization unavailable; compiling original source: {error}",
            file=sys.stderr)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()

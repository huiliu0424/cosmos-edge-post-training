# Copyright 2026 The RLInf Authors.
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

"""Fail-closed hashing for manifest-bound regular files."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

_HASH_CHUNK_SIZE = 1024 * 1024


def _file_state(file_stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_size,
        file_stat.st_mtime_ns,
        file_stat.st_ctime_ns,
    )


def _file_identity(file_stat: os.stat_result) -> tuple[int, int]:
    return file_stat.st_dev, file_stat.st_ino


def _open_flags(*, directory: bool = False) -> int:
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("O_NOFOLLOW is required for secure file hashing")
    flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    if directory:
        if not hasattr(os, "O_DIRECTORY"):
            raise RuntimeError("O_DIRECTORY is required for secure inventory walks")
        flags |= os.O_DIRECTORY
    return flags


def _secure_sha256_regular_file_at(
    name: str,
    *,
    directory_fd: int,
    path_before: os.stat_result,
    display_path: Path,
    label: str,
) -> tuple[str, int]:
    changed_message = f"{label} file changed during secure hash: {display_path}"
    if not stat.S_ISREG(path_before.st_mode):
        raise ValueError(changed_message)
    try:
        descriptor = os.open(name, _open_flags(), dir_fd=directory_fd)
    except OSError as error:
        raise ValueError(changed_message) from error
    try:
        stream = os.fdopen(descriptor, "rb")
    except OSError as error:
        os.close(descriptor)
        raise ValueError(changed_message) from error

    with stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or _file_state(opened) != _file_state(
            path_before
        ):
            raise ValueError(changed_message)
        digest = hashlib.sha256()
        size = 0
        for chunk in iter(lambda: stream.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
            size += len(chunk)
        opened_after = os.fstat(stream.fileno())

    try:
        path_after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as error:
        raise ValueError(changed_message) from error
    expected_state = _file_state(path_before)
    if (
        not stat.S_ISREG(opened_after.st_mode)
        or not stat.S_ISREG(path_after.st_mode)
        or _file_state(opened) != expected_state
        or _file_state(opened_after) != expected_state
        or _file_state(path_after) != expected_state
        or size != opened_after.st_size
    ):
        raise ValueError(changed_message)
    return digest.hexdigest(), size


def secure_regular_file_inventory(root: Path, *, label: str) -> list[dict[str, object]]:
    """Inventory one directory tree through root-anchored no-follow descriptors."""
    root = Path(root)
    root_changed = f"{label} root changed during secure inventory: {root}"
    ancestor_changed = f"{label} ancestor changed during secure inventory: {root}"
    if not root.is_absolute() or root == Path("/") or ".." in root.parts:
        raise ValueError(ancestor_changed)

    descriptors: list[int] = []
    chain: list[tuple[int, str, int, tuple[int, int], str]] = []
    try:
        current_fd = os.open(Path("/"), _open_flags(directory=True))
        descriptors.append(current_fd)
        components = root.parts[1:]
        for index, component in enumerate(components):
            changed_message = (
                root_changed if index == len(components) - 1 else ancestor_changed
            )
            try:
                entry_before = os.stat(
                    component,
                    dir_fd=current_fd,
                    follow_symlinks=False,
                )
                child_fd = os.open(
                    component,
                    _open_flags(directory=True),
                    dir_fd=current_fd,
                )
            except OSError as error:
                raise ValueError(changed_message) from error
            descriptors.append(child_fd)
            child_opened = os.fstat(child_fd)
            if (
                not stat.S_ISDIR(entry_before.st_mode)
                or not stat.S_ISDIR(child_opened.st_mode)
                or _file_identity(entry_before) != _file_identity(child_opened)
            ):
                raise ValueError(changed_message)
            chain.append(
                (
                    current_fd,
                    component,
                    child_fd,
                    _file_identity(child_opened),
                    changed_message,
                )
            )
            current_fd = child_fd
        root_fd = current_fd
    except BaseException:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
        raise

    records: list[dict[str, object]] = []

    def visit(directory_fd: int, relative_directory: Path) -> None:
        display_directory = root / relative_directory
        changed_message = root_changed
        if relative_directory.parts:
            changed_message = (
                f"{label} directory changed during secure inventory: "
                f"{display_directory}"
            )
        try:
            directory_before = os.fstat(directory_fd)
            names_before = sorted(os.listdir(directory_fd))
        except OSError as error:
            raise ValueError(changed_message) from error
        if not stat.S_ISDIR(directory_before.st_mode):
            raise ValueError(changed_message)

        for name in names_before:
            relative_path = relative_directory / name
            display_path = root / relative_path
            try:
                entry_before = os.stat(
                    name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except OSError as error:
                raise ValueError(changed_message) from error
            if stat.S_ISLNK(entry_before.st_mode):
                raise ValueError(f"{label} contains a symlink: {display_path}")
            if stat.S_ISDIR(entry_before.st_mode):
                try:
                    child_fd = os.open(
                        name,
                        _open_flags(directory=True),
                        dir_fd=directory_fd,
                    )
                except OSError as error:
                    raise ValueError(changed_message) from error
                try:
                    child_opened = os.fstat(child_fd)
                    if not stat.S_ISDIR(child_opened.st_mode) or _file_state(
                        child_opened
                    ) != _file_state(entry_before):
                        raise ValueError(changed_message)
                    visit(child_fd, relative_path)
                    try:
                        entry_after = os.stat(
                            name,
                            dir_fd=directory_fd,
                            follow_symlinks=False,
                        )
                    except OSError as error:
                        raise ValueError(changed_message) from error
                    if not stat.S_ISDIR(entry_after.st_mode) or _file_state(
                        entry_after
                    ) != _file_state(child_opened):
                        raise ValueError(changed_message)
                finally:
                    os.close(child_fd)
            elif stat.S_ISREG(entry_before.st_mode):
                digest, size = _secure_sha256_regular_file_at(
                    name,
                    directory_fd=directory_fd,
                    path_before=entry_before,
                    display_path=display_path,
                    label=label,
                )
                records.append(
                    {
                        "path": relative_path.as_posix(),
                        "sha256": digest,
                        "size": size,
                    }
                )
            else:
                raise ValueError(f"{label} contains a special file: {display_path}")

        try:
            names_after = sorted(os.listdir(directory_fd))
            directory_after = os.fstat(directory_fd)
        except OSError as error:
            raise ValueError(changed_message) from error
        if (
            names_after != names_before
            or not stat.S_ISDIR(directory_after.st_mode)
            or _file_state(directory_after) != _file_state(directory_before)
        ):
            raise ValueError(changed_message)

    try:
        visit(root_fd, Path())
        for parent_fd, component, child_fd, identity, changed_message in reversed(
            chain
        ):
            try:
                child_after = os.fstat(child_fd)
                entry_after = os.stat(
                    component,
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
            except OSError as error:
                raise ValueError(changed_message) from error
            if (
                not stat.S_ISDIR(child_after.st_mode)
                or not stat.S_ISDIR(entry_after.st_mode)
                or _file_identity(child_after) != identity
                or _file_identity(entry_after) != identity
            ):
                raise ValueError(changed_message)
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)

    records.sort(key=lambda item: item["path"])
    return records


__all__ = ["secure_regular_file_inventory"]

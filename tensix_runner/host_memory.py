# SPDX-License-Identifier: Apache-2.0
"""Weight shards whose tensors are copies in ordinary memory, never views of the mapped file.

With IOMMU address translation, TT-NN pins the host memory that it uploads. A process that pins parts of a private
file mapping in large pages can stay in the kernel without an end.
"""


class _Slice:
    def __init__(self, part):
        self._part = part

    def __getitem__(self, index):
        return self._part[index].clone()

    def __getattr__(self, name):  # get_shape, get_dtype
        return getattr(self._part, name)


class Shard:
    def __init__(self, handle):
        self._handle = handle
        self._names = frozenset(handle.keys())

    def __contains__(self, name):
        return name in self._names

    def get_tensor(self, name):
        return self._handle.get_tensor(name).clone()

    def get_slice(self, name):
        return _Slice(self._handle.get_slice(name))

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *error):
        return self._handle.__exit__(*error)

    def __getattr__(self, name):  # keys, metadata
        return getattr(self._handle, name)


def safe_open(path, framework="pt", device="cpu"):
    """`safetensors.safe_open`, with copies."""
    from safetensors import safe_open as mapped

    return Shard(mapped(path, framework=framework, device=device))

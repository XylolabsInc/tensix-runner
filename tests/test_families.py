# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Every model class on the host: each method that prefill and decode reach, through the methods they call on
self, exists on the class. A class that borrows another family's methods (Qwen35 takes Qwen3's prefill and
greedy helpers) then cannot reach a helper that was not borrowed, which otherwise fails only on a device."""

import ast
import importlib
import inspect
import pkgutil
import sys
import textwrap

import pytest

from tensix_runner import models


def _model_classes():
    """Every class defined in tensix_runner.models and its subpackages that has a prefill method."""
    out = []
    for info in pkgutil.walk_packages(models.__path__, "tensix_runner.models."):
        mod = importlib.import_module(info.name)
        for cls in vars(mod).values():
            if (
                inspect.isclass(cls)
                and cls.__module__ == mod.__name__
                and inspect.isfunction(inspect.getattr_static(cls, "prefill", None))
            ):
                out.append(cls)
    return out


def _self_calls(fn):
    """The names of the methods fn calls on self."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        f = getattr(node, "func", None)
        if (
            isinstance(node, ast.Call)
            and isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and f.value.id == "self"
        ):
            yield f.attr


def _self_assigned(cls):
    """Attributes the modules of cls and its bases assign on self (callables set in __init__)."""
    names = set()
    for klass in cls.__mro__[:-1]:
        for node in ast.walk(ast.parse(inspect.getsource(sys.modules[klass.__module__]))):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                names.add(node.attr)
    return names


def _unreachable(cls):
    """Methods called on self, from prefill and decode onward, that cls neither has nor assigns."""
    assigned, seen, todo, missing = _self_assigned(cls), set(), ["prefill", "decode"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        attr = inspect.getattr_static(cls, name, None)
        if attr is None:
            if name not in assigned and name != "decode":
                missing.add(name)
            continue
        fn = attr.fget if isinstance(attr, property) else getattr(attr, "__func__", attr)
        if inspect.isfunction(fn):
            todo.extend(_self_calls(fn))
    return missing


@pytest.mark.parametrize(
    "cls", _model_classes(), ids=lambda c: f"{c.__module__.rsplit('.', 1)[-1]}.{c.__name__}"
)
def test_prefill_and_decode_reach_only_methods_the_class_has(cls):
    assert _unreachable(cls) == set()

"""Tests for the Pydantic-validated allowlisted Blender ToolRegistry."""

from __future__ import annotations

import pytest

from forge3d.tools.registry import build_default_tool_registry


def test_registry_validates_active_tools() -> None:
    reg = build_default_tool_registry()
    params = reg.validate_call("potion_step", {"step": 3, "preview_glb_path": "p.glb"})
    assert params["step"] == 3
    assert params["reset_if_step_1"] is True


def test_registry_rejects_invalid_params_and_unknown_tools() -> None:
    reg = build_default_tool_registry()
    with pytest.raises(ValueError):
        reg.validate_call("potion_step", {"step": 99})
    with pytest.raises(ValueError):
        reg.validate_call("exec_arbitrary_python", {"code": "import os"})
    with pytest.raises(NotImplementedError):
        reg.validate_call("voxel_remesh", {})


def test_registry_sculpt_tools_active_with_defaults() -> None:
    """Phase 4 headless sculpt brushes are implemented (no GUI brush context required)."""
    reg = build_default_tool_registry()
    for name in ("sculpt_draw", "sculpt_grab", "smooth_region"):
        tool = reg.get(name)
        assert tool is not None and tool.implemented_in_phase1, f"{name} must be active"
        assert tool.requires_gui is False

    draw = reg.validate_call("sculpt_draw", {"center": [0.1, 0.2, 0.3], "radius": 0.2, "strength": 0.4})
    assert draw["direction"] == "normal"
    assert draw["vertex_group"] == ""

    grab = reg.validate_call("sculpt_grab", {"offset": [0.05, 0.0, -0.03]})
    assert grab["offset"] == [0.05, 0.0, -0.03]
    assert grab["radius"] > 0.0

    smooth = reg.validate_call("smooth_region", {})
    assert smooth["iterations"] == 4
    assert smooth["factor"] == 0.5


def test_registry_sculpt_tools_reject_bad_params() -> None:
    reg = build_default_tool_registry()
    with pytest.raises(ValueError):
        reg.validate_call("sculpt_draw", {"direction": "sideways"})
    with pytest.raises(ValueError):
        reg.validate_call("sculpt_grab", {"center": [0.0, 1.0]})  # must be 3 components
    with pytest.raises(ValueError):
        reg.validate_call("smooth_region", {"iterations": 0})

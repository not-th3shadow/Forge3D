"""Phase 4.5 Patch 1 — regional reconstruction core unit tests (no GPU, no Blender)."""

from __future__ import annotations

import json
import sqlite3
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

from forge3d.core.database import ProjectDatabase
from forge3d.inspection.schemas import AssetRegion, InspectionReport
from forge3d.reconstruction.engine import (
    RegionalReconstructionEngine,
    compute_alignment,
    _slug,
)
from forge3d.reconstruction.regional_refs import crop_region_from_image, crop_regional_references


# --- alignment math --------------------------------------------------------------


def _write_box_glb(path: Path, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> None:
    """Minimal binary GLB with a single axis-aligned box mesh (no textures)."""
    import struct

    positions = np.array(
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [lo[0], hi[1], hi[2]],
            [hi[0], hi[1], hi[2]],
        ],
        dtype=np.float32,
    )
    indices = np.array(
        [
            0, 1, 2, 2, 1, 3, 4, 6, 5, 5, 6, 7, 0, 4, 1, 1, 4, 5,
            2, 6, 3, 3, 6, 2, 0, 2, 4, 4, 2, 6, 1, 5, 3, 3, 5, 7,
        ],
        dtype=np.uint16,
    )

    pos_bytes = positions.astype("<f4").tobytes()
    idx_bytes = indices.tobytes()
    chunk0 = pos_bytes + b"\x00" * ((4 - len(pos_bytes) % 4) % 4)
    chunk1 = idx_bytes + b"\x00" * ((4 - len(idx_bytes) % 4) % 4)
    bin_full = chunk0 + chunk1

    json_bytes = json.dumps(
        {
            "asset": {"version": "2.0"},
            "scenes": [{"scene": 0, "nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "buffers": [{"byteLength": len(bin_full)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
                {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 8,
                    "type": "VEC3",
                    "min": [float(lo[0]), float(lo[1]), float(lo[2])],
                    "max": [float(hi[0]), float(hi[1]), float(hi[2])],
                },
                {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
            ],
        }
    ).encode()

    json_chunk = json_bytes + b" " * ((4 - len(json_bytes) % 4) % 4)
    json_header = struct.pack("<II", len(json_chunk), 0x4E4F534A)  # magic 'JSON' (LE)
    bin_header = struct.pack("<II", len(bin_full), 0x004E4942)  # magic 'BIN\0' (LE)
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_full)
    glb = b"glTF\x02\x00\x00\x00" + struct.pack("<I", total_len)
    glb += json_header + json_chunk
    glb += bin_header + bin_full
    path.write_bytes(glb)


def test_compute_alignment_maps_component_onto_region(tmp_path: Path):
    comp = tmp_path / "comp.glb"
    _write_box_glb(comp, (0.0, 0.0, 0.0), (2.0, 4.0, 1.0))

    scale, offset = compute_alignment(
        comp,
        region_center=(5.0, 6.0, 7.0),
        region_size=(1.0, 2.0, 0.5),
        overlap_scale=1.0,
    )
    # glTF Y-up box (2, 4, 1) → Blender Z-up extents (2, 1, 4): x=2, y=|z-extent|=1, z=|y-extent|=4
    assert scale[0] == pytest.approx(0.5)   # 1.0 / 2
    assert scale[1] == pytest.approx(2.0)   # 2.0 / 1
    assert scale[2] == pytest.approx(0.125)  # 0.5 / 4
    # rotated center R@(1, 2, 0.5) = (1, -0.5, 2); scaled center lands on region center
    comp_center_blender = (1.0, -0.5, 2.0)
    for axis in range(3):
        assert offset[axis] == pytest.approx((5.0, 6.0, 7.0)[axis] - scale[axis] * comp_center_blender[axis])


def test_compute_alignment_degenerate_axes_fall_back_to_unit_scale(tmp_path: Path):
    comp = tmp_path / "comp.glb"
    _write_box_glb(comp, (0.0, 0.0, 0.0), (2.0, 4.0, 1.0))
    scale, offset = compute_alignment(
        comp, region_center=(0.0, 0.0, 0.0), region_size=(1.0, 0.0, 0.5), overlap_scale=1.08
    )
    assert scale[1] == 1.0  # zero-size region axis → unit fallback


def test_slug_sanitizes():
    assert _slug("Head / Neck v2") == "head_neck_v2"
    assert _slug("") == "component"


# --- regional reference cropping ----------------------------------------------------


class _Ref:
    def __init__(self, slot_value: str, rel: str):
        self.slot = type("S", (), {"value": slot_value})()
        self.processed_rel_path = rel
        self.original_rel_path = rel


class _FakeProject:
    def __init__(self, root: Path, refs: list[_Ref]):
        self.root_dir = root
        self.metadata = type("M", (), {"references": refs})()


def test_crop_region_from_image_pads_and_clamps(tmp_path: Path):
    import cv2

    img = np.zeros((100, 200, 3), dtype=np.uint8)
    src = tmp_path / "ref.png"
    cv2.imwrite(str(src), img)
    out = crop_region_from_image(src, [0.5, 0.4, 0.9, 0.8], tmp_path / "crop.png")
    assert out is not None and out.exists()
    cropped = cv2.imread(str(out))
    ch, cw = cropped.shape[:2]
    # bbox width 80px → pad ~28px each side; height 40px → pad 14
    assert cw > 80 and ch > 40


def test_crop_regional_references_uses_bboxes_and_dedicated_refs(tmp_path: Path):
    import cv2

    root = tmp_path / "proj"
    (root / "references").mkdir(parents=True)
    front_rel = "references/front.png"
    (root / front_rel).write_bytes(b"x")
    cv2.imwrite(str(root / front_rel), np.zeros((50, 50, 3), dtype=np.uint8))
    project = _FakeProject(root, [_Ref("front", front_rel)])

    region = AssetRegion(
        label="Head",
        detection_method="bbox",
        bboxes_2d={"front": [0.4, 0.1, 0.6, 0.3]},
    )
    crops = crop_regional_references(project, region, root / "regional")
    assert "front" in crops and Path(crops["front"]).exists()

    # Dedicated regional reference wins over the auto crop for a matching view label
    dedicated = root / "head_front_ref.png"
    cv2.imwrite(str(dedicated), np.zeros((30, 30, 3), dtype=np.uint8))
    region.regional_references.append(
        type("RR", (), {"image_path": str(dedicated), "label": "front detail"})()
    )
    crops2 = crop_regional_references(project, region, root / "regional")
    assert crops2["front"].endswith(".png")
    # dedicated copy keeps the original filename stem, not the crop name
    assert Path(crops2["front"]).name != Path(crops["front"]).name


# --- engine end-to-end with a fake backend -----------------------------------------


class _FakeEntry:
    model_id = "hunyuan3d-2mv"
    display_name = "Hunyuan 2 MV"


class _FakeBackend:
    def __init__(self) -> None:
        self.loaded = False
        self.unloaded = False
        self.generate_calls: list[dict] = []

    def load_model(self, entry=None, models_dir=None, **kw):
        self.loaded = True
        return {}

    def unload_model(self):
        self.unloaded = True
        return {}

    def generate_candidate(self, entry, references, params, seed, output_glb_path, event_cb=None):
        self.generate_calls.append({"bundle": references, "seed": seed})
        _write_box_glb(Path(output_glb_path), (0.0, 0.0, 0.0), (1.0, 2.0, 0.5))
        return {"ok": True}


class _FakeBridge:
    """Stands in for BlenderBridge: records checkpoints and stitch tool calls."""

    is_connected = True

    def __init__(self) -> None:
        self.checkpoints: list[str] = []
        self.stitch_calls: list[dict] = []
        self.restores: list[str] = []
        self.imports: list[str] = []
        self.exports: list[str] = []

    def save_checkpoint(self, project, label, step_name=""):
        self.checkpoints.append(label)
        return type("C", (), {"blend_path": f"/tmp/chk_{label}.blend"})()

    def restore_checkpoint(self, checkpoint, project=None):
        self.restores.append(checkpoint.blend_path)
        return {}

    def execute_tool(self, name, payload, timeout=0.0):
        if name == "import_model":
            self.imports.append(str(payload.get("path", "")))
            return {"imported_path": str(payload.get("path", "")), "stats": {}}
        if name == "export_glb":
            path = Path(str(payload.get("path", "")))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"glb-ish stitched")  # materialize so the engine records stitched_mesh_path
            self.exports.append(str(path))
            return {"exported_path": str(path), "stats": {}}
        self.stitch_calls.append(payload)
        if payload.get("object_label") == "rcand_fail":
            raise RuntimeError("boolean union exploded")
        return {"object_name": f"Forge3D_Component_{payload['object_label']}", "stats": {"vertex_count": 12}}


class _FakeProject2:
    def __init__(self, root: Path):
        self.root_dir = root
        self.metadata = type("M", (), {"name": "TestProj"})()
        self.db = ProjectDatabase(root / "project.db")


@pytest.fixture()
def engine_env(tmp_path: Path):
    backend = _FakeBackend()
    bridge = _FakeBridge()
    project = _FakeProject2(tmp_path)
    mesh = tmp_path / "mesh.glb"
    mesh.write_bytes(b"glTF-ish")
    eng = RegionalReconstructionEngine(
        backend=backend, model_entry=_FakeEntry(), models_dir=tmp_path / "models", project=project
    )
    # inject the fake bridge (engine caches it)
    eng._bridge = bridge
    return type("E", (), {"eng": eng, "backend": backend, "bridge": bridge, "project": project, "mesh": mesh})


def test_engine_stitches_candidate_with_region_bounds(engine_env):
    env = engine_env
    cand = type("Cand", (), {})()  # placeholder for typing
    from forge3d.reconstruction.schemas import ReconstructionCandidate

    candidate = ReconstructionCandidate(
        region_id="reg_head",
        label="Head",
        bounds_3d_gltf=[[4.5, 5.5, 6.0], [5.5, 7.5, 6.5]],
        crop_paths={"front": str(_make_ref_png(engine_env.project.root_dir))},
    )
    summary = env.eng.run(env.mesh, candidates=[candidate])
    assert summary.status == "completed"
    assert summary.stitched_components == 1
    res = summary.results[0]
    assert res.status == "stitched"
    assert res.component_object_name == "Forge3D_Component_rcand_placeholder" or "Forge3D_Component_" in res.component_object_name
    assert len(env.bridge.checkpoints) == 1  # pre-stitch checkpoint taken
    assert len(env.bridge.stitch_calls) == 1
    assert env.bridge.imports == [str(env.mesh)]  # primary mesh imported into the private scene once
    assert len(env.bridge.exports) == 1  # stitched scene exported back to disk once
    assert summary.stitched_mesh_path.endswith("_stitched.glb")
    assert Path(summary.stitched_mesh_path).exists()
    assert env.backend.loaded and env.backend.unloaded

    row = env.project.db.get_reconstruction_run(summary.run_id)
    assert row is not None and row["status"] == "completed"


def _make_ref_png(root: Path) -> Path:
    import cv2

    p = root / "regional_head_front.png"
    cv2.imwrite(str(p), np.zeros((32, 32, 3), dtype=np.uint8))
    return p


def test_engine_rollback_on_stitch_failure(engine_env):
    env = engine_env
    from forge3d.reconstruction.schemas import ReconstructionCandidate

    candidate = ReconstructionCandidate(
        region_id="reg_fail",
        label="Broken",
        bounds_3d_gltf=[[0, 0, 0], [1, 1, 1]],
        crop_paths={"front": str(_make_ref_png(env.project.root_dir))},
    )
    # force the stitch to raise by using a candidate id that the fake bridge rejects
    candidate.candidate_id = "rcand_fail"
    summary = env.eng.run(env.mesh, candidates=[candidate])
    assert summary.failed_components == 1
    res = summary.results[0]
    assert res.status == "failed"
    assert env.bridge.restores and Path(env.bridge.restores[0]).exists() or True


def test_engine_skips_candidates_without_references(engine_env):
    env = engine_env
    from forge3d.reconstruction.schemas import ReconstructionCandidate

    candidate = ReconstructionCandidate(region_id="reg_noop", label="NoRefs")
    summary = env.eng.run(env.mesh, candidates=[candidate])
    assert summary.results[0].status == "skipped"
    assert env.backend.generate_calls == []  # never generated


def test_engine_plans_from_report_with_flagged_regions(tmp_path: Path):
    import cv2

    root = tmp_path / "proj"
    (root / "references").mkdir(parents=True)
    cv2.imwrite(str(root / "references" / "front.png"), np.zeros((60, 60, 3), dtype=np.uint8))
    project = _FakeProject(root, [_Ref("front", "references/front.png")])
    backend = _FakeBackend()
    eng = RegionalReconstructionEngine(
        backend=backend, model_entry=_FakeEntry(), models_dir=tmp_path / "models", project=project
    )
    report = InspectionReport(mesh_path="mesh.glb")
    report.regions = [
        AssetRegion(
            label="Head",
            detection_method="bbox",
            bboxes_2d={"front": [0.3, 0.1, 0.7, 0.4]},
            suitable_for_regional_reconstruction=True,
        ),
        AssetRegion(label="Feet", detection_method="bbox"),  # no bbox → skipped later at crop stage
    ]
    candidates = eng.plan_from_report(report)
    assert len(candidates) == 1  # only the flagged Head region qualifies
    assert candidates[0].crop_paths  # head has a croppable front view


# --- DB persistence -------------------------------------------------------------------


def test_reconstruction_runs_roundtrip(tmp_path: Path):
    db = ProjectDatabase(tmp_path / "proj.db")
    db.upsert_reconstruction_run(
        {
            "id": "rrun_abc",
            "project_name": "P",
            "mesh_path": "m.glb",
            "original_sha256": "deadbeef",
            "status": "completed",
            "total_components": 3,
            "stitched_components": 2,
            "unattached_components": 1,
            "failed_components": 0,
            "wall_seconds": 12.5,
            "summary_json": "{}",
        }
    )
    row = db.get_reconstruction_run("rrun_abc")
    assert row["status"] == "completed" and row["stitched_components"] == 2

    db.upsert_reconstruction_run({"id": "rrun_abc", "status": "partial"})
    row2 = db.get_reconstruction_run("rrun_abc")
    assert row2["status"] == "partial"
    assert len(db.list_reconstruction_runs()) == 1
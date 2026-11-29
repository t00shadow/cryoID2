from __future__ import annotations

from pathlib import Path

import numpy as np
import mrcfile
import pytest

from cryoid_pipeline.models import PredictionBundle
from H_Backbone_tracing import protein_patch
from H_Backbone_tracing.common import clustering
from H_Backbone_tracing.common.density_pruning import limit_edges_global as standard_limit_edges_global
from H_Backbone_tracing.protein import masking, pipeline
from H_Backbone_tracing.protein_patch import (
    R_A3_limit_degree_skipclustering_SAVEconnectedcomponents_betterpruning_fix3_CHOP_LONG_PIECES as patch_tracer,
)


def _write_volume(path, *, size=20):
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(np.ones((size, size, size), dtype=np.float32))
        mrc.voxel_size = 1.0
    return path


def _write_ca_pdb(path, x_positions):
    path.write_text(
        "".join(
            f"ATOM  {index:5d}  CA  GLY A{index:4d}    "
            f"{x:8.3f}{4.0:8.3f}{4.0:8.3f}  1.00  0.00           C\n"
            for index, x in enumerate(x_positions, start=1)
        ),
        encoding="ascii",
    )
    return path


def test_patch_edge_scores_match_scalar_geometry_and_standard_pruning():
    coords = np.asarray(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 3.0, 0.0], [0.0, 3.0, 0.0]],
        dtype=np.float32,
    )
    rng = np.random.default_rng(42)
    voxels = np.vstack(
        [
            np.asarray(
                [[0.0, 0.0, 0.0], [2.0, 0.5, 0.0], [2.0, 1.1, 0.0], [4.0, 3.0, 0.0]],
                dtype=np.float32,
            ),
            rng.uniform(-5.0, 8.0, size=(500, 3)),
        ]
    )
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)]
    expected_scores = {}
    for i, j in edges:
        start, end = coords[i], coords[j]
        segment = end - start
        length = np.linalg.norm(segment)
        unit = segment / length
        count = 0
        for voxel in voxels:
            projection = np.dot(voxel - start, unit)
            if 0 <= projection <= length:
                closest = start + projection * unit
                count += int(np.linalg.norm(voxel - closest) <= 1.0)
        expected_scores[(i, j)] = count / length
        assert patch_tracer.edge_density_score(
            coords, voxels, i, j, 1.0, metric="raw_count"
        ) == count

    patch_result = patch_tracer.limit_edges_global(coords, edges, voxels, radius=1.0)
    standard_result = standard_limit_edges_global(coords, edges, voxels, radius=1.0)

    assert patch_result == standard_result
    assert patch_result[2] == expected_scores


@pytest.mark.parametrize("masking_enabled", [True, False])
def test_gui_pipeline_can_select_patch_tracer_and_toggle_masking(tmp_path, monkeypatch, masking_enabled):
    prediction_maps = [
        _write_volume(tmp_path / f"prediction_{index}.mrc")
        for index in range(8)
    ]
    clustered_pdb = _write_ca_pdb(tmp_path / "clustered.pdb", [4, 7, 10, 13, 16])
    masked_pdb = _write_ca_pdb(tmp_path / "masked.pdb", [4, 7, 10, 13, 16])
    monkeypatch.setattr(
        clustering,
        "run_clustering",
        lambda _config: {
            "output_path": str(clustered_pdb),
            "centroids": np.asarray([[4.0, 4.0, 4.0]], dtype=np.float32),
        },
    )
    if masking_enabled:
        monkeypatch.setattr(masking, "mask_and_save_pdb", lambda **_kwargs: masked_pdb)
    else:
        def unexpected_mask_call(**_kwargs):
            raise AssertionError("Masking should be skipped.")

        monkeypatch.setattr(masking, "mask_and_save_pdb", unexpected_mask_call)
    monkeypatch.setattr(pipeline, "PROTEIN_TRACING_IMPLEMENTATION", "protein_patch")
    monkeypatch.setattr(pipeline, "PROTEIN_MASKING_ENABLED", masking_enabled)
    monkeypatch.setattr(pipeline, "PROTEIN_PATCH_MAX_PIECE_SIZE", 3)
    monkeypatch.setattr(pipeline, "PROTEIN_PATCH_SPLIT_STRATEGY", "from_start")
    traced_inputs = []
    original_tracer = protein_patch.trace_backbone_components

    def record_tracing_input(**kwargs):
        traced_inputs.append(Path(kwargs["clustered_pdb_path"]))
        return original_tracer(**kwargs)

    monkeypatch.setattr(protein_patch, "trace_backbone_components", record_tracing_input)

    bundle = PredictionBundle(
        layout="test",
        density_map=prediction_maps[0],
        raw_prediction_dir=tmp_path,
        raw_key_atoms_1_path=prediction_maps[0],
        secondary_structure_paths=[prediction_maps[1]],
        residue_type_paths=prediction_maps[2:],
    )
    result = pipeline.run_protein_query_generation(
        bundle,
        tmp_path / "run",
        lambda _message: None,
        min_trace_length=2,
    )

    assert traced_inputs == [masked_pdb.resolve() if masking_enabled else clustered_pdb.resolve()]
    assert result.source == "protein_patch_backbone_tracing"
    assert result.query_fasta.read_text(encoding="utf-8") == (
        ">cc_0_updated_residues\nGGG\n\n"
        ">cc_1_updated_residues\nGG\n\n"
    )
    components = sorted((tmp_path / "run" / "tmp" / "tracing" / "components").glob("cc_*.pdb"))
    assert [
        sum(line.startswith("HETATM") for line in path.read_text(encoding="ascii").splitlines())
        for path in components
    ] == [3, 2]

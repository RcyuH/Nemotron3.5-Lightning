import pytest
import yaml

from midtraining_data.prep.adapters import sidecar_path
from midtraining_data.prep.config import SourceConfig, load_prep_config
from midtraining_data.prep.pipeline import discover, filter_missing_sidecars


def source(**kwargs):
    return SourceConfig(
        name="combined", format="masked_text", paths=["unused"], **kwargs
    )


def test_relative_yaml_roots_and_recursive_globs(tmp_path):
    roots = []
    for part in ("one", "two"):
        path = tmp_path / part / "final/issue_pr/nested/a.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        roots.append(
            {"final_root": f"../{part}/final", "auxiliary_root": f"../{part}/aux"}
        )
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    yaml_path = config_dir / "prep.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "output": "../output",
                "sources": [
                    {
                        "name": "combined",
                        "format": "masked_text",
                        "root_pairs": roots,
                        "paths": [
                            "../one/final/**/*.jsonl",
                            "../two/final/**/*.jsonl",
                            "../one/final/**/*.jsonl",
                        ],
                    }
                ],
            }
        )
    )
    cfg = load_prep_config(yaml_path)
    src = cfg.sources[0]
    paths = discover(src)
    assert len(paths) == 2  # overlapping glob entries do not duplicate files
    for index, part in enumerate(("one", "two")):
        assert (
            sidecar_path(src, paths[index])
            == tmp_path / part / "aux/provenance/issue_pr/nested/a.jsonl"
        )
    assert src.root_pairs[0].final_root == tmp_path / "one/final"
    assert src.root_pairs[1].auxiliary_root == tmp_path / "two/aux"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"root_pairs": []}, "at least 1"),
        ({"root_pairs": [{"final_root": "/a"}]}, "auxiliary_root"),
        (
            {
                "root_pairs": [{"final_root": "/a", "auxiliary_root": "/aux"}],
                "final_root": "/old",
                "auxiliary_root": "/old-aux",
            },
            "not both",
        ),
        (
            {
                "root_pairs": [
                    {"final_root": "/a", "auxiliary_root": "/aux"},
                    {"final_root": "/a", "auxiliary_root": "/aux2"},
                ]
            },
            "non-overlapping",
        ),
        (
            {
                "root_pairs": [
                    {"final_root": "/a", "auxiliary_root": "/aux"},
                    {"final_root": "/a/nested", "auxiliary_root": "/aux2"},
                ]
            },
            "non-overlapping",
        ),
    ],
)
def test_invalid_root_pair_config(kwargs, match):
    with pytest.raises(ValueError, match=match):
        source(**kwargs)


def test_roots_restricted_to_masked_text():
    with pytest.raises(ValueError, match="only supported"):
        SourceConfig(
            name="raw",
            format="raw_text",
            paths=["unused"],
            root_pairs=[{"final_root": "/a", "auxiliary_root": "/aux"}],
        )


def test_unmapped_input_remains_fatal_in_skip_mode(tmp_path):
    src = source(
        root_pairs=[
            {"final_root": tmp_path / "final", "auxiliary_root": tmp_path / "aux"}
        ]
    )
    with pytest.raises(ValueError, match="exactly one"):
        filter_missing_sidecars(src, [tmp_path / "outside/x.jsonl"], "skip")


def test_no_sidecar_fallback_to_wrong_root(tmp_path):
    src = source(
        root_pairs=[
            {"final_root": tmp_path / "one", "auxiliary_root": tmp_path / "aux1"},
            {"final_root": tmp_path / "two", "auxiliary_root": tmp_path / "aux2"},
        ]
    )
    other_sidecar = tmp_path / "aux2/provenance/a.jsonl"
    other_sidecar.parent.mkdir(parents=True)
    other_sidecar.write_text("{}\n")
    kept, skipped = filter_missing_sidecars(src, [tmp_path / "one/a.jsonl"], "skip")
    assert kept == [] and len(skipped) == 1
    assert skipped[0]["sidecar_path"] == str(tmp_path / "aux1/provenance/a.jsonl")


def test_symlink_root_alias_is_rejected(tmp_path):
    folder = tmp_path / "root"
    folder.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(folder, target_is_directory=True)
    with pytest.raises(ValueError, match="non-overlapping"):
        source(
            root_pairs=[
                {"final_root": folder, "auxiliary_root": tmp_path / "a"},
                {"final_root": alias, "auxiliary_root": tmp_path / "b"},
            ]
        )

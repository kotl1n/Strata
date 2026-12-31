"""Unit tests for native D2MoE CLI and pack inspection in Strata."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from strata_cli import cli, d2moe_cmd


def _make_fake_pack(tmp_path: Path, layers: int = 2, with_i4: bool = True, with_routers: bool = True) -> Path:
    pack = tmp_path / "fake-d2moe-pack"
    (pack / "ffn").mkdir(parents=True)
    (pack / "non_ffn").mkdir(parents=True)
    (pack / "pack_index.json").write_text(
        json.dumps({"layers": layers, "H": 64, "N": 192, "arch": "muse-glimmer"}),
        encoding="utf-8",
    )
    for li in range(layers):
        ld = pack / "ffn" / f"L{li:02d}"
        ld.mkdir()
        for fn in ("up.i8", "gate.i8", "down_t.i8"):
            (ld / fn).write_bytes(b"\x00" * 16)
        if with_i4:
            (ld / "down_t.i4").write_bytes(b"\x00" * 8)
    if with_routers:
        (pack / "routers_r64.pt").write_bytes(b"pt")
    return pack


def test_hf_repo_detection_and_slug(tmp_path: Path):
    assert d2moe_cmd.is_hf_repo_id("kotl1nML/Muse-Glimmer-1.5-30B-Uncensored-D2MoE")
    assert not d2moe_cmd.is_hf_repo_id("/tmp/local_pack")
    assert not d2moe_cmd.is_hf_repo_id("./relative/pack")
    dest = d2moe_cmd.repo_id_to_dir("kotl1nML/Muse-Glimmer-1.5-30B-Uncensored-D2MoE", root=tmp_path)
    assert dest == tmp_path / "kotl1nML--Muse-Glimmer-1.5-30B-Uncensored-D2MoE"


def test_inspect_pack_complete_and_incomplete(tmp_path: Path):
    pack = _make_fake_pack(tmp_path, layers=2, with_i4=True, with_routers=True)
    info = d2moe_cmd.inspect_pack(pack)
    assert info["arch"] == "muse-glimmer"
    assert info["layers"] == 2
    assert info["layers_present"] == 2
    assert info["has_int4_fill"] is True
    assert info["complete"] is True

    bad = _make_fake_pack(tmp_path / "sub", layers=2, with_i4=False, with_routers=False)
    info_bad = d2moe_cmd.inspect_pack(bad)
    assert info_bad["complete"] is False
    assert info_bad["has_int4_fill"] is False


def test_cli_d2moe_info_and_serve_plan(tmp_path: Path, capsys: Any):
    pack = _make_fake_pack(tmp_path, layers=2)

    rc = cli.main(["d2moe", "info", str(pack), "--output", "json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["complete"] is True
    assert out["layers"] == 2

    rc2 = cli.main(["d2moe", "serve", str(pack), "--active", "0.50", "--ctx", "8000", "--plan", "--output", "json"])
    assert rc2 == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["engine"] == "d2moe_upfirst_streaming"
    assert plan["active"] == 0.50
    assert plan["ctx"] == 8000
    assert plan["pack"]["complete"] is True

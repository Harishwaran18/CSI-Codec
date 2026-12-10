"""Smoke tests for the command-line interface."""

import json
import subprocess
import sys
from pathlib import Path

import jsonschema

from csicodec.cli import main

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "benchmark.schema.json"


def test_info_command(capsys) -> None:
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "vae-8bit" in out
    assert "type2-nr" in out


def test_verify_csinet_gate_command(capsys) -> None:
    base = ["verify-csinet", "--scenario", "indoor", "--ratio", "1/16"]
    assert main([*base, "--cosine", "0.93"]) == 0
    assert main([*base, "--cosine", "0.70"]) == 1
    assert "PASS" in capsys.readouterr().out


def test_benchmark_writes_artifacts(tmp_path, capsys) -> None:
    out_dir = tmp_path / "artifacts"
    code = main(
        [
            "benchmark",
            "--n-train",
            "8",
            "--n-val",
            "4",
            "--n-test",
            "4",
            "--presets",
            "type2-nr",
            "csinet-8bit",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert code == 0
    payload = json.loads((out_dir / "benchmark.json").read_text())
    names = {row["name"] for row in payload["results"]}
    assert {"Perfect CSI", "type2-nr", "csinet-8bit"} <= names
    assert "bits/report" in capsys.readouterr().out

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(payload)


def test_module_entry_point() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "csicodec", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "csicodec" in result.stdout

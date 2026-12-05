"""Offline unit tests for scripts/export_gguf.py (no GPU, no network)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import export_gguf  # noqa: E402


def test_plan_export_includes_text_mmproj_and_quants(tmp_path):
    llama_dir = tmp_path / "llama.cpp"
    out_dir = tmp_path / "out"
    plan = export_gguf.plan_export(
        base_model="Qwen/Qwen3-VL-2B-Instruct",
        adapter="ckpt/adapter",
        out_dir=str(out_dir),
        llama_cpp_dir=str(llama_dir),
        python_exe="/usr/bin/python3",
    )
    assert plan["merge"]["base_model"] == "Qwen/Qwen3-VL-2B-Instruct"
    assert plan["merge"]["adapter"] == "ckpt/adapter"
    assert plan["remove_f16"] is True

    labels = [label for label, _ in plan["commands"]]
    assert labels == ["convert-text-f16", "convert-mmproj", "quantize-Q4_K_M", "quantize-Q8_0"]

    cmds = dict(plan["commands"])
    assert "convert_hf_to_gguf.py" in cmds["convert-text-f16"][1]
    assert "--mmproj" in cmds["convert-mmproj"]
    assert cmds["quantize-Q4_K_M"][-1] == "Q4_K_M"
    assert cmds["quantize-Q8_0"][-1] == "Q8_0"
    assert plan["mmproj_path"].endswith("mmproj-f16.gguf")
    assert set(plan["quant_outputs"].keys()) == {"Q4_K_M", "Q8_0"}


def test_plan_export_skip_merge_and_keep_f16(tmp_path):
    plan = export_gguf.plan_export(
        base_model="Qwen/Qwen3-VL-2B-Instruct",
        adapter=None,
        out_dir=str(tmp_path / "out"),
        merged_dir=str(tmp_path / "already_merged"),
        skip_merge=True,
        llama_cpp_dir=str(tmp_path / "llama.cpp"),
        keep_f16=True,
    )
    assert plan["merge"] is None
    assert plan["merged_dir"] == str(tmp_path / "already_merged")
    assert plan["remove_f16"] is False


def test_dry_run_cli_prints_planned_commands(tmp_path):
    script = os.path.join(ROOT, "scripts", "export_gguf.py")
    out = subprocess.check_output(
        [
            sys.executable,
            script,
            "--adapter",
            "ckpt/adapter",
            "--out",
            str(tmp_path / "gguf"),
            "--llama-cpp",
            str(tmp_path / "llama.cpp"),
            "--dry-run",
        ],
        text=True,
    )
    assert "Merge LoRA adapter ckpt/adapter into Qwen/Qwen3-VL-2B-Instruct" in out
    assert "convert_hf_to_gguf.py" in out
    assert "--mmproj" in out
    assert "Q4_K_M" in out
    assert "Q8_0" in out
    assert not (tmp_path / "gguf").exists()


def test_parse_args_requires_adapter_unless_skip_merge():
    with pytest.raises(SystemExit):
        export_gguf.parse_args(["--out", "/tmp/out"])
    a = export_gguf.parse_args(["--out", "/tmp/out", "--skip-merge"])
    assert a.skip_merge is True

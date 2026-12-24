from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = (
    REPO_ROOT / "notebooks" / "colab_stage1_pretrain.ipynb",
    REPO_ROOT / "notebooks" / "colab_stage2_3_posttrain.ipynb",
)
EXPECTED_SUBCOMMANDS = (
    "preflight",
    "upcycle",
    "train-pretrain",
    "train-sft",
    "train-dpo",
    "train-grpo",
    "eval",
    "pack",
    "export-mlx",
)

# Decode secret and deprecated-brand patterns at runtime so this test file stays clean.
# Assignment and Bearer patterns require a token-like value char so prose referencing the
# env-var or header name itself does not trigger a false positive.
_SECRET_PATTERNS = (
    ("hf_token", re.compile(base64.b64decode("aGZfW0EtWmEtejAtOV17MjAsfQ==").decode("ascii"))),
    (
        "github_token_assign",
        re.compile(
            base64.b64decode(
                "R0lUSFVCX1RPS0VOPVtceDI3XHgyMl0/W0EtWmEtejAtOV8uLystXQ=="
            ).decode("ascii")
        ),
    ),
    (
        "bearer_header",
        re.compile(
            base64.b64decode(
                "QXV0aG9yaXphdGlvbjpccypCZWFyZXJccytbXHgyN1x4MjJdP1tBLVphLXowLTlfLi8rLV0="
            ).decode("ascii")
        ),
    ),
)

_FORBIDDEN_BRAND_TOKENS = tuple(
    base64.b64decode(item).decode("ascii")
    for item in ("cXdlbg==", "ZGVlcHNlZWs=", "ZGV2bG9n", "Y2xhd2Q=")
)

_TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".ipynb",
    ".txt",
    ".sh",
    ".cfg",
    ".ini",
}


def _iter_repo_text_files(rel_dirs: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for rel in rel_dirs:
        base = REPO_ROOT / rel
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            if path.suffix.lower() in _TEXT_SUFFIXES:
                files.append(path)
    return files


def _cli_cmd() -> list[str]:
    exe = shutil.which("omni-llm")
    if exe:
        return [exe]
    return [sys.executable, "-m", "omni_llm.cli"]


def test_cli_help_lists_all_subcommands() -> None:
    proc = subprocess.run(
        [*_cli_cmd(), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    for subcmd in EXPECTED_SUBCOMMANDS:
        assert subcmd in proc.stdout, f"Missing subcommand {subcmd!r} in --help output"


def test_cli_preflight_unknown_stage_exits_nonzero() -> None:
    proc = subprocess.run(
        [*_cli_cmd(), "preflight", "--stage", "unknown_stage_xyz"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = (proc.stdout + proc.stderr).lower()
    assert "unknown stage" in combined, f"Expected unknown stage error, got: {combined!r}"


def test_notebooks_valid_json_no_outputs_and_use_userdata() -> None:
    for nb_path in NOTEBOOKS:
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4, f"{nb_path.name}: expected nbformat == 4"
        assert data.get("nbformat_minor", 0) >= 4, f"{nb_path.name}: expected nbformat_minor >= 4"
        cells = data.get("cells")
        assert isinstance(cells, list) and len(cells) > 0, f"{nb_path.name}: empty cells"

        full_source_parts: list[str] = []
        for idx, cell in enumerate(cells):
            cell_type = cell.get("cell_type")
            source = cell.get("source", [])
            text = "".join(source) if isinstance(source, list) else str(source)
            full_source_parts.append(text)
            if cell_type == "code":
                assert cell.get("outputs") == [], (
                    f"{nb_path.name} cell {idx}: code cell must have empty outputs"
                )
                assert cell.get("execution_count") is None, (
                    f"{nb_path.name} cell {idx}: execution_count must be null"
                )

        combined = "\n".join(full_source_parts)
        assert 'userdata.get("HF_TOKEN")' in combined, (
            f"{nb_path.name}: must read HF_TOKEN via userdata.get(\"HF_TOKEN\")"
        )
        assert "GIT_ASKPASS" in combined, (
            f"{nb_path.name}: must configure ephemeral GIT_ASKPASS helper"
        )


def test_zero_secrets_across_repo() -> None:
    files = _iter_repo_text_files(("src", "configs", "notebooks", "docs"))
    assert files, "Expected files to scan under src/, configs/, notebooks/, docs/"
    findings: list[str] = []
    for path in files:
        content = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(REPO_ROOT)
        for label, pattern in _SECRET_PATTERNS:
            for match in pattern.finditer(content):
                findings.append(f"{rel}: matched {label} at offset {match.start()}")
    assert not findings, "Hardcoded secret patterns found:\n" + "\n".join(findings)


def test_zero_deprecated_brand_tokens() -> None:
    files = _iter_repo_text_files(("src", "configs", "notebooks", "docs/superpowers"))
    assert files, "Expected files to scan under src/, configs/, notebooks/, docs/superpowers/"
    findings: list[str] = []
    for path in files:
        content_low = path.read_text(encoding="utf-8", errors="replace").lower()
        rel = path.relative_to(REPO_ROOT)
        for token in _FORBIDDEN_BRAND_TOKENS:
            if token in content_low:
                findings.append(f"{rel}: contains forbidden token (len={len(token)})")
    assert not findings, "Deprecated brand tokens found:\n" + "\n".join(findings)


def test_eval_base_fails_closed_without_baseline_ppls() -> None:
    proc = subprocess.run(
        [*_cli_cmd(), "eval", "--stage", "base", "--model-dir", "does_not_exist"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "--seed-ppl" in combined and "--step0-ppl" in combined


def test_interleave_weighted_streams_samples_all_specs() -> None:
    from types import SimpleNamespace

    from omni_llm.cli import _interleave_weighted_streams

    specs = [
        SimpleNamespace(name="math_a", weight=0.4),
        SimpleNamespace(name="math_b", weight=0.4),
        SimpleNamespace(name="tool_c", weight=0.2),
    ]
    data = {
        "math_a": [{"i": i} for i in range(50)],
        "math_b": [{"i": i} for i in range(50)],
        "tool_c": [{"i": i} for i in range(50)],
    }
    first_30 = [
        spec.name
        for (spec, _row), _ in zip(
            _interleave_weighted_streams(specs, loader_fn=lambda s: iter(data[s.name]), seed=42),
            range(30),
        )
    ]
    # All three specs must appear in the first 30 samples (not drained sequentially).
    assert set(first_30) == {"math_a", "math_b", "tool_c"}
    assert sum(1 for n in first_30 if n == "tool_c") >= 1


def test_dpo_and_grpo_max_wall_minutes_and_mid_session_drive_sync(tmp_path: Path) -> None:
    import torch

    from omni_llm.model.configuration_omni import OmniConfig
    from omni_llm.model.modeling_omni import OmniForCausalLM
    from omni_llm.training.dpo import run_dpo
    from omni_llm.training.grpo import run_grpo

    cfg = OmniConfig.from_yaml(REPO_ROOT / "configs" / "tiny.yaml")
    model = OmniForCausalLM(cfg)

    pairs = [
        {
            "chosen_input_ids": torch.tensor([1, 2, 3, 4], dtype=torch.long),
            "rejected_input_ids": torch.tensor([1, 2, 5, 6], dtype=torch.long),
            "prompt_len": 2,
        }
        for _ in range(2)
    ]

    dpo_drive = tmp_path / "dpo_drive"
    dpo_res = run_dpo(
        model=model,
        pairs_iter=pairs,
        output_dir=tmp_path / "dpo_out",
        max_steps=2,
        save_every=1,
        keep_last=3,
        drive_dir=dpo_drive,
    )
    assert dpo_res["steps_run"] == 2
    assert (dpo_drive / "ckpt_step_1").is_dir()
    assert (dpo_drive / "ckpt_step_2").is_dir()

    dpo_wall_drive = tmp_path / "dpo_wall_drive"
    dpo_wall = run_dpo(
        model=model,
        pairs_iter=pairs,
        output_dir=tmp_path / "dpo_wall_out",
        max_steps=2,
        max_wall_minutes=0.0,
        drive_dir=dpo_wall_drive,
    )
    assert dpo_wall["stopped_reason"] == "max_wall_minutes"
    assert dpo_wall["steps_run"] == 0
    assert (dpo_wall_drive / "ckpt_step_0").is_dir()

    prompts = [
        {
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "task": "math",
            "gold_answer": "4",
            "decode_fn": lambda _ids: "#### 4",
        }
        for _ in range(2)
    ]
    grpo_drive = tmp_path / "grpo_drive"
    grpo_res = run_grpo(
        model=model,
        prompts_iter=prompts,
        output_dir=tmp_path / "grpo_out",
        max_steps=2,
        group_size=2,
        max_new_tokens=2,
        num_loops=1,
        save_every=1,
        keep_last=3,
        drive_dir=grpo_drive,
    )
    assert grpo_res["steps_run"] == 2
    assert (grpo_drive / "ckpt_step_1").is_dir()
    assert (grpo_drive / "ckpt_step_2").is_dir()

    grpo_wall_drive = tmp_path / "grpo_wall_drive"
    grpo_wall = run_grpo(
        model=model,
        prompts_iter=prompts,
        output_dir=tmp_path / "grpo_wall_out",
        max_steps=2,
        group_size=2,
        max_new_tokens=2,
        num_loops=1,
        max_wall_minutes=0.0,
        drive_dir=grpo_wall_drive,
    )
    assert grpo_wall["stopped_reason"] == "max_wall_minutes"
    assert grpo_wall["steps_run"] == 0
    assert (grpo_wall_drive / "ckpt_step_0").is_dir()


def test_cli_train_dpo_grpo_forward_wall_minutes_drive_and_save_every(
    tmp_path: Path, monkeypatch
) -> None:
    import argparse
    import yaml

    import omni_llm.cli as cli_mod
    import omni_llm.training.dpo as dpo_mod
    import omni_llm.training.grpo as grpo_mod

    cfg_path = tmp_path / "stage.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"training": {"dtype": "float32", "save_every": 77, "seq_len": 16}}),
        encoding="utf-8",
    )
    captured: dict[str, dict] = {}

    monkeypatch.setattr(cli_mod, "_load_model_dir", lambda *a, **kw: object())
    monkeypatch.setattr(cli_mod, "_load_tokenizer", lambda *a, **kw: object())
    monkeypatch.setattr(cli_mod, "_iter_dpo_pairs", lambda *a, **kw: iter([]))
    monkeypatch.setattr(cli_mod, "_iter_grpo_prompts", lambda *a, **kw: iter([]))

    def fake_dpo(**kw):
        captured["dpo"] = kw
        return {"step": 0, "checkpoint_path": None}

    def fake_grpo(**kw):
        captured["grpo"] = kw
        return {"step": 0, "checkpoint_path": None}

    monkeypatch.setattr(dpo_mod, "run_dpo", fake_dpo)
    monkeypatch.setattr(grpo_mod, "run_grpo", fake_grpo)

    drive_dir = tmp_path / "drive"
    dpo_args = argparse.Namespace(
        config=str(cfg_path),
        profile=None,
        output_dir=str(tmp_path / "dpo_out"),
        drive_dir=str(drive_dir),
        device="cpu",
        model_dir=str(tmp_path),
        tokenizer=None,
        beta=None,
        lr=None,
        num_loops=None,
        save_every=None,
        max_steps=5,
        max_wall_minutes=123.0,
    )
    assert cli_mod._cmd_train_dpo(dpo_args) == 0
    assert captured["dpo"]["save_every"] == 77
    assert captured["dpo"]["max_wall_minutes"] == 123.0
    assert captured["dpo"]["drive_dir"] == drive_dir

    grpo_args = argparse.Namespace(
        config=str(cfg_path),
        profile=None,
        output_dir=str(tmp_path / "grpo_out"),
        drive_dir=str(drive_dir),
        device="cpu",
        model_dir=str(tmp_path),
        tokenizer=None,
        group_size=None,
        kl_coef=None,
        num_loops=None,
        max_new_tokens=None,
        lr=None,
        save_every=None,
        max_steps=5,
        max_wall_minutes=456.0,
    )
    assert cli_mod._cmd_train_grpo(grpo_args) == 0
    assert captured["grpo"]["save_every"] == 77
    assert captured["grpo"]["max_wall_minutes"] == 456.0
    assert captured["grpo"]["drive_dir"] == drive_dir


def test_stage1_notebook_guards_upcycled_dir_on_resume() -> None:
    nb = json.loads(NOTEBOOKS[0].read_text(encoding="utf-8"))
    cells_by_id = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
    smoke_src = cells_by_id["s1-smoke"]
    train_src = cells_by_id["s1-train"]
    assert "find_latest_checkpoint(STAGE1_DRIVE_DIR)" in smoke_src
    assert "if resumed_ckpt is not None:" in smoke_src
    assert "find_latest_checkpoint(STAGE1_DRIVE_DIR)" in train_src
    assert "if resumed_ckpt is None:" in train_src
    assert '"--init-model-dir"' in train_src

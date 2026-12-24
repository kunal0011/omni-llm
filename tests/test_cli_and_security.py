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

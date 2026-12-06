"""Offline unit tests for space/ Gradio demo (no GPU, no network)."""
import importlib.util
import os

from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
SPACE_DIR = os.path.join(ROOT, "space")


def _load_space_app():
    spec = importlib.util.spec_from_file_location("space_app", os.path.join(SPACE_DIR, "app.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_space_readme_has_hf_yaml_and_license():
    text = open(os.path.join(SPACE_DIR, "README.md")).read()
    assert text.startswith("---\n")
    frontmatter = text.split("---", 2)[1]
    assert "sdk: gradio" in frontmatter
    assert "app_file: app.py" in frontmatter
    assert "license: cc-by-nc-sa-4.0" in frontmatter


def test_space_requirements_lists_core_deps():
    reqs = open(os.path.join(SPACE_DIR, "requirements.txt")).read().lower()
    for pkg in ("gradio", "torch", "transformers", "peft", "pillow"):
        assert pkg in reqs


def test_model_config_reads_env_vars(monkeypatch):
    app = _load_space_app()
    monkeypatch.delenv("BASE_MODEL_ID", raising=False)
    monkeypatch.delenv("ADAPTER_REPO_ID", raising=False)
    assert app.get_model_config() == ("Qwen/Qwen3-VL-2B-Instruct", None)

    monkeypatch.setenv("BASE_MODEL_ID", "org/custom-base")
    monkeypatch.setenv("ADAPTER_REPO_ID", "org/math-ocr-lora")
    assert app.get_model_config() == ("org/custom-base", "org/math-ocr-lora")


def test_extract_and_prepare_image_handles_upload_and_sketch():
    app = _load_space_app()
    assert app.extract_image(None) is None

    rgba = Image.new("RGBA", (32, 16), (0, 0, 0, 0))
    got = app.extract_image({"composite": rgba})
    assert isinstance(got, Image.Image)

    prepped = app.prepare_image(got)
    assert prepped.mode == "RGB"
    assert prepped.getpixel((0, 0)) == (255, 255, 255)
    assert min(prepped.size) >= app.MIN_SIDE
    assert max(prepped.size) <= 2 * app.MAX_SIDE


def test_clean_repair_preview_and_empty_transcribe():
    app = _load_space_app()
    raw = "```latex\n\\begin { m a t r i x } 1 & 0 \\\\ 0 & 1 \\end { m a t r i x }\n```"
    cleaned = app.repair_latex(app.clean_output(raw))
    assert cleaned == r"\begin{matrix} 1 & 0 \\ 0 & 1 \end{matrix}"
    assert app.format_preview(cleaned) == f"$$\n{cleaned}\n$$"

    latex, preview = app.transcribe(None)
    assert latex == ""
    assert "Upload or draw" in preview

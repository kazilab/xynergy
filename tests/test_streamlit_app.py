import os
import subprocess
import sys
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from pathlib import Path

import pytest


def test_streamlit_app_prints_raw_mode_hint():
    root = Path(__file__).resolve().parents[1]
    app = root / "streamlit_app.py"

    result = subprocess.run(
        [sys.executable, str(app)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "streamlit run streamlit_app.py" in result.stdout
    assert "missing ScriptRunContext" not in result.stderr


requires_tabicl_checkpoint = pytest.mark.skipif(
    not os.environ.get("XYNERGY_TEST_TABICL_CHECKPOINT"), reason="requires local model"
)


def test_hosted_checkpoint_rejects_unexpected_bytes(tmp_path, monkeypatch):
    from xynergy import checkpoint

    url = "https://models.example.org/tabicl-xynergy.ckpt"
    response = BytesIO(b"not the checkpoint")
    response.geturl = lambda: url
    monkeypatch.setattr(checkpoint, "urlopen", lambda *args, **kwargs: response)

    with pytest.raises(ValueError, match="differs from Xynergy's fixed TabICLv2 checkpoint"):
        checkpoint.download_fixed_tabicl_checkpoint(url, tmp_path / "tabicl-xynergy.ckpt")


def test_default_hosted_checkpoint_url():
    from xynergy.checkpoint import DEFAULT_TABICL_CHECKPOINT_URL

    assert DEFAULT_TABICL_CHECKPOINT_URL == (
        "https://github.com/kazilab/xynergy/releases/download/"
        "v0.0.9/tabicl-xynergy.ckpt"
    )


@pytest.mark.parametrize(("method", "source"), [
    ("xgboost", None),
    ("nmf_xgboost", None),
    ("rbf", None),
    ("rbf_xgboost", None),
    pytest.param("rbf_tabicl", "path", marks=requires_tabicl_checkpoint),
    pytest.param(
        "rbf_tabicl", "url", marks=requires_tabicl_checkpoint
    ),
])
def test_streamlit_runs_imputation_workflows(method, source, monkeypatch):
    from streamlit.testing.v1 import AppTest

    if source == "path":
        monkeypatch.setenv("XYNERGY_TABICL_CHECKPOINT", os.environ["XYNERGY_TEST_TABICL_CHECKPOINT"])
    if source == "url":
        from xynergy import checkpoint

        model = Path(os.environ["XYNERGY_TEST_TABICL_CHECKPOINT"])
        url = "https://models.example.org/tabicl-xynergy.ckpt"
        downloads = []

        @contextmanager
        def open_checkpoint(requested_url, *, timeout):
            assert requested_url == url
            downloads.append(requested_url)
            with model.open("rb") as response:
                response.geturl = lambda: url
                yield response

        monkeypatch.delenv("XYNERGY_TABICL_CHECKPOINT", raising=False)
        monkeypatch.setenv("XYNERGY_TABICL_CHECKPOINT_URL", url)
        monkeypatch.setattr(checkpoint, "urlopen", open_checkpoint)

    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=60).run()
    option = next(widget for widget in app.selectbox if widget.label == "Final imputation")
    assert "RBF + fine-tuned TabICLv2" in option.options
    option.select(method)
    next(widget for widget in app.toggle if widget.label.startswith("Use example data")).set_value(True)
    app.run()
    next(widget for widget in app.multiselect if widget.label == "Synergy methods").set_value(["bliss"])
    next(widget for widget in app.button if widget.label == "Run xynergy").click().run()
    assert not app.exception
    result = app.session_state["result"]
    assert result.height == 36
    assert result["response"].is_finite().all()
    assert result["bliss_syn"].is_finite().all()
    if method == "nmf_xgboost":
        assert [name for name in result.columns if name.startswith("resp_imputed_")] == ["resp_imputed_NMF"]
    if source == "url":
        assert downloads == [url]

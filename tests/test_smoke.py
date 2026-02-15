from pathlib import Path

def test_streamlit_app_source_compiles():
    p = Path(__file__).resolve().parents[1] / "src" / "imaginairium" / "app.py"
    src = p.read_text(encoding="utf-8")
    compile(src, str(p), "exec")

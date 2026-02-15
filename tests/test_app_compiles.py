from pathlib import Path
import py_compile

def test_streamlit_app_compiles():
    repo = Path(__file__).resolve().parents[1]
    p = repo / "src" / "imaginairium" / "app.py"
    py_compile.compile(str(p), doraise=True)

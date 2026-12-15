from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_demo_and_empty_filters():
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=60)
    assert not app.exception
    assert app.metric[0].value == "47"
    app.text_input[0].set_value("this text matches no review 98765").run()
    assert not app.exception
    assert app.metric[0].value == "0"


def test_theme_and_date_controls():
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=60)
    app.slider[0].set_value(2).run()
    assert not app.exception
    app.selectbox[1].select("None").run()
    assert not app.exception

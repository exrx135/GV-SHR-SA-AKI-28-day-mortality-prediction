from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_app_starts_in_english_with_15_inputs():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
    assert not app.exception
    assert app.selectbox[0].value == 'en'
    assert any('28-Day ICU Mortality Risk Calculator' in title.value for title in app.title)
    assert len(app.number_input) == 15

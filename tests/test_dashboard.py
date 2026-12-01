"""Exercise the Streamlit app through its interactive controls."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_imports():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard/app.py"))
    app.run(timeout=120)
    assert not app.exception
    assert len(app.tabs) == 5
    app.button[0].click().run(timeout=120)
    assert not app.exception and not app.error
    assert app.metric[0].label.startswith("Predicted Resource Allocation")
    assert 0 <= float(app.metric[0].value.rstrip("%")) <= 100
    app.button[1].click().run(timeout=120)
    assert app.metric[0].label.startswith("Predicted Resource Allocation")
    assert not app.exception
    assert any("Local Qiskit StatevectorSampler" in item.value for item in app.success)


if __name__ == "__main__":
    test_dashboard_imports()

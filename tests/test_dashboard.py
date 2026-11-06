"""Smoke test verifying Streamlit dashboard imports and execution without errors."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def test_dashboard_imports():
    import dashboard.app
    print("Dashboard module imported successfully with zero errors!")

if __name__ == "__main__":
    test_dashboard_imports()


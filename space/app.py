"""Hugging Face Space entry point. Data and the demo_qc package are bundled by build_space.py."""

from pathlib import Path

from demo_qc.app import build_app, bundles_from_space_dir

demo = build_app(bundles_from_space_dir(Path(__file__).parent / "data"))

if __name__ == "__main__":
    demo.launch()

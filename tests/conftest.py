"""Make src/ importable the way the notebooks do (sys.path.append("../src"))."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sys
from pathlib import Path

# Make the project folder and this tests folder importable, so tests work the same
# on any computer (some environments, like Colab, have another package called "tests").
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

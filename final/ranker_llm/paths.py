"""Import the pinned HW9 and final-project code from their separate trees."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
FINAL = ROOT.parent
VENDOR = ROOT / "vendor"
HW8 = VENDOR / "hw8/daria_babikova/hw2"
HW9 = VENDOR / "hw9_ranker"
TEACHER = HW9 / "vendor/far-trans-llm"
DARIA = FINAL / "vendor/hw9/daria/hw9_ranker"
BASE_HW8 = DARIA.parent / "hw8/daria_babikova/hw2/scripts"
WORK = ROOT / ".work"
POOL_DIR = ROOT / "pools"

sys.path[:0] = list(map(str, (FINAL / "scripts", HW8 / "scripts", HW9, TEACHER, DARIA, BASE_HW8)))

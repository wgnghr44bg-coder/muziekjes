"""Start de app en houdt hem draaiende (aangeroepen door start.bat).

- Haalt bij elke start de nieuwste versie van GitHub op.
- Stopt de app met code 3 (link vernieuwen), dan start hij meteen opnieuw.
"""
import subprocess
import sys
from pathlib import Path

MAP = Path(__file__).parent

herstart = False
while True:
    r = subprocess.run(["git", "-C", str(MAP), "pull", "--ff-only", "-q"], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  (Nieuwste versie ophalen lukte niet: {r.stderr.strip()})")
    code = subprocess.call([sys.executable, str(MAP / "app.py")] + (["--herstart"] if herstart else []))
    if code != 3:
        sys.exit(code)
    herstart = True

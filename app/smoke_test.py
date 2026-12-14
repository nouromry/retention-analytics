"""Run every page headless on the committed data: no exception, no "not available yet" message.

Needs only requirements-app.txt (CI runs it in a fresh environment). The full tests are in
tests/test_app.py.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent

failed = []
for page in [APP / "Home.py", *sorted((APP / "pages").glob("*.py"))]:
    at = AppTest.from_file(str(page), default_timeout=120).run()
    problems = [e.message for e in at.exception]
    problems += [i.value for i in at.info if "isn't available yet" in i.value]
    print(f"{'FAIL' if problems else 'ok':4} {page.name}", *problems, sep="\n     ")
    failed += problems
sys.exit(1 if failed else 0)

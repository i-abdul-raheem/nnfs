"""Launch the Streamlit app from the repository root."""
from pathlib import Path
import subprocess
import sys


def main():
    entry = Path.cwd() / 'src' / 'main.py'
    if not entry.is_file():
        raise SystemExit('Run nnfs from the NNFS repository root.')
    raise SystemExit(subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(entry), *sys.argv[1:]]))

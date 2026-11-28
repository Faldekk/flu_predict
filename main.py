"""Uruchom ten plik z katalogu projektu lub z edytora."""

from pathlib import Path
import sys

source_directory = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(source_directory))

from epidemiologia.cli import main

if __name__ == "__main__":
    main()

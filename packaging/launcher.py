"""Entry point for the PyInstaller build (keeps the package import path clean)."""

import sys

from metalvision.app import main

if __name__ == "__main__":
    sys.exit(main())

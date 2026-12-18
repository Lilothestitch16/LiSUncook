"""Entry point for double-click / PyInstaller builds."""
import multiprocessing
import sys

from lisuncook.__main__ import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())

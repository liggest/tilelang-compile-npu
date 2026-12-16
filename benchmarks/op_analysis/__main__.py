"""Rebuild operator reports from a benchmark directory without recompiling."""

import argparse
from pathlib import Path

from .report import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Run directory created with --op-analysis"
    )
    args = parser.parse_args()
    try:
        analyze(args.directory)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

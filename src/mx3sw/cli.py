"""Command-line access to the table analysis helpers."""

import argparse
from pathlib import Path

from .io import read_table
from .spectrum import peak_frequency


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mx3sw", description="Analyse MuMax3 tables.")
    commands = parser.add_subparsers(dest="command", required=True)
    peak = commands.add_parser("peak", help="print the peak frequency of a table column")
    peak.add_argument("table", type=Path, help="path to table.txt")
    peak.add_argument("--column", default="my", help="signal column (default: %(default)s)")
    peak.add_argument("--fmin", type=float, default=0.0, help="lowest frequency to search, in Hz (default: %(default)s)")
    peak.add_argument("--fmax", type=float, default=None, help="highest frequency to search, in Hz (default: no limit)")
    args = parser.parse_args(argv)

    try:
        table = read_table(args.table)
    except (OSError, ValueError) as exc:
        peak.error(str(exc))

    for column in ("t", args.column):
        if column not in table.columns:
            available = ", ".join(table.columns)
            peak.error(f"{args.table}: missing column {column!r} (available: {available})")

    try:
        frequency = peak_frequency(table[args.column], times=table["t"], fmin=args.fmin, fmax=args.fmax)
    except ValueError as exc:
        peak.error(f"{args.table}: {exc}")

    print(f"{frequency} Hz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the example from an IDE or pass a configuration file on the command line."""
import argparse
from pathlib import Path

from onar.plot import draw
from onar.retrieval import retrieve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "example/config.toml")
    parser.add_argument("--mode", choices=("vis", "nir", "joint"), help="Override the configured mode")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true", help="Evaluate the initial posterior without sampling")
    options.add_argument("--plot", type=Path, metavar="RESULT_DIR", help="Redraw saved results")
    args = parser.parse_args()
    if args.plot:
        draw(args.plot)
        return
    folder = retrieve(args.config, args.mode, args.check)
    if folder:
        draw(folder)
        print(f"Saved tables, chain and figures to {folder}")


if __name__ == "__main__":
    main()

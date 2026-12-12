import argparse
from pathlib import Path

from symplasm import artifacts


def main() -> None:
    parser = argparse.ArgumentParser(prog="smp")
    commands = parser.add_subparsers(required=True)
    model = commands.add_parser("model").add_subparsers(required=True, dest="action")
    prepare = model.add_parser(
        "prepare", help="Download the pinned source into a new directory"
    )
    prepare.add_argument("source", type=Path)
    export = model.add_parser("export", help="Partition a verified checkpoint")
    export.add_argument("source", type=Path)
    export.add_argument("modules", type=Path)
    verify = model.add_parser(
        "verify", help="Verify all module files and the inventory"
    )
    verify.add_argument("modules", type=Path)
    args = parser.parse_args()
    match args.action:
        case "prepare":
            artifacts.prepare(args.source)
        case "export":
            artifacts.export(args.source, args.modules)
        case "verify":
            artifacts.verify(args.modules)
        case _:
            raise ValueError(f"Unsupported command: {args.action}")
    print(f"{args.action}: OK")

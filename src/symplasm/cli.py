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
    worker = commands.add_parser("worker").add_subparsers(required=True, dest="action")
    serve = worker.add_parser("serve", help="Serve one verified module on loopback")
    serve.add_argument("module", type=Path)
    serve.add_argument("--role", choices=["a", "b"], required=True)
    serve.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    serve.add_argument("--port", type=int, required=True)
    chat = commands.add_parser(
        "chat", help="Read one prompt from stdin and generate greedily"
    )
    chat.set_defaults(action="chat")
    chat.add_argument("client", type=Path)
    chat.add_argument("--ports", type=int, nargs=2, required=True, metavar=("A", "B"))
    chat.add_argument("--max-tokens", type=int, required=True)
    reference = commands.add_parser(
        "reference", help="Record full-model outputs on CPU"
    )
    reference.set_defaults(action="reference")
    reference.add_argument("source", type=Path)
    reference.add_argument("client", type=Path)
    reference.add_argument("output", type=Path)
    evaluation = commands.add_parser(
        "eval", help="Compare the RPC path to a saved reference"
    )
    evaluation.set_defaults(action="eval")
    evaluation.add_argument("client", type=Path)
    evaluation.add_argument("reference", type=Path)
    evaluation.add_argument(
        "--ports", type=int, nargs=2, required=True, metavar=("A", "B")
    )
    evaluation.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    match args.action:
        case "prepare":
            artifacts.prepare(args.source)
        case "export":
            artifacts.export(args.source, args.modules)
        case "verify":
            artifacts.verify(args.modules)
        case "serve":
            from symplasm.engine import Stage
            from symplasm.rpc import serve as run_worker

            run_worker(Stage(args.module, args.role, args.device), args.port)
            return
        case "chat":
            from symplasm.chat import generate
            from symplasm.engine import Client

            print(
                generate(
                    Client(args.client), input(), tuple(args.ports), args.max_tokens
                )
            )
            return
        case "reference":
            from symplasm.engine import Client
            from symplasm.evaluation import build_reference

            build_reference(args.source, Client(args.client), args.output)
        case "eval":
            from symplasm.engine import Client
            from symplasm.evaluation import evaluate

            status = evaluate(
                Client(args.client), tuple(args.ports), args.reference, args.report
            )
            print(f"Numerics: {status}, PoC: BLOCKED ({args.report})")
            if status != "PASS":
                raise SystemExit(1)
            return
        case _:
            raise ValueError(f"Unsupported command: {args.action}")
    print(f"{args.action}: OK")

"""Module entry point: ``python -m rpet {train-rpet|train-pinn}``."""

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print(
            "Usage:\n"
            "  python -m rpet train-rpet [arguments]\n"
            "  python -m rpet train-pinn [arguments]\n"
            "\nRun either command with --help for all options."
        )
        return

    command = sys.argv.pop(1)
    if command == "train-rpet":
        from .train_rpet import main as command_main
    elif command == "train-pinn":
        from .train_pinn import main as command_main
    else:
        raise SystemExit(f"Unknown command: {command}")
    command_main()


if __name__ == "__main__":
    main()

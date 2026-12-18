"""Thin, inspectable dispatch to the unchanged experiment command-line programs.

No protocol defaults, prompts, budgets, acceptance tests, or statistics are set
here. Paths in forwarded arguments retain the implementation's original meaning.
Use absolute paths for external inputs and outputs.
"""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATIONS = {
    "core": ROOT / "shared" / "implementations" / "core",
    "extended": ROOT / "shared" / "implementations" / "extended",
    "historical": ROOT / "shared" / "analysis" / "historical",
}


def load_study(study_dir):
    path = Path(study_dir).resolve() / "study.json"
    study = json.loads(path.read_text(encoding="utf-8"))
    if study["implementation"] not in IMPLEMENTATIONS:
        raise ValueError("Unknown implementation: " + study["implementation"])
    if not study.get("phases"):
        raise ValueError("No executable phases declared in " + str(path))
    return study


def build_command(study, phase, python, forwarded, runner_help=False):
    implementation = IMPLEMENTATIONS[study["implementation"]]
    spec = study["phases"][phase]
    selected_python = python
    if not selected_python:
        local_python = implementation / ".venv" / "bin" / "python"
        selected_python = str(local_python) if local_python.is_file() else sys.executable
    # An explicit interpreter path is resolved before changing cwd. A bare
    # executable name is intentionally left to PATH.
    if os.sep in selected_python:
        selected_python = os.path.abspath(os.path.expanduser(selected_python))
    target = spec["target"]
    if spec["kind"] == "module":
        command = [selected_python, "-B", "-m", target]
    elif spec["kind"] == "script":
        script = (implementation / target).resolve()
        if implementation.resolve() not in script.parents or not script.is_file():
            raise ValueError("Missing or out-of-tree script: " + target)
        command = [selected_python, "-B", str(script)]
    else:
        raise ValueError("Unsupported command kind: " + spec["kind"])
    command += list(spec.get("args", []))
    if runner_help:
        command.append("--help")
    else:
        command += forwarded
        if spec.get("cgroup"):
            wrapper = {
                "core": "scripts/with_cgroup.sh",
                "extended": "scripts/with_native_cgroup.sh",
            }.get(study["implementation"])
            if not wrapper or not (implementation / wrapper).is_file():
                raise ValueError("Missing cgroup wrapper")
            command = ["bash", str(implementation / wrapper)] + command

    env = os.environ.copy()
    import_paths = [str(implementation / "src"), str(implementation)]
    # Do not inherit a PYTHONPATH that could select an older editable checkout.
    env["PYTHONPATH"] = os.pathsep.join(import_paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return command, implementation, env


def main(argv=None, study_dir=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if study_dir is None:
        parser = argparse.ArgumentParser(description="Inspect and run a published experiment.")
        parser.add_argument("study", help="Experiment folder name, or 'list'.")
        parsed, argv = parser.parse_known_args(argv)
        if parsed.study == "list":
            for path in sorted((ROOT / "experiments").glob("*/study.json")):
                study = load_study(path.parent)
                print(f"{study['id']}: {study['title']}")
                print("  phases: " + ", ".join(study["phases"]))
            return 0
        study_dir = ROOT / "experiments" / parsed.study
        if study_dir.resolve().parent != (ROOT / "experiments").resolve():
            parser.error("Use an experiment folder name, not a path.")

    study = load_study(study_dir)
    parser = argparse.ArgumentParser(
        description=study["title"],
        epilog="Put original runner arguments after --. Use absolute input/output paths.",
    )
    parser.add_argument("phase", choices=study["phases"])
    parser.add_argument("--python", help="Interpreter in this implementation's environment.")
    parser.add_argument("--dry-run", action="store_true", help="Print only; never execute.")
    parser.add_argument("--runner-help", action="store_true", help="Show original phase help only.")
    if "--" in argv:
        delimiter = argv.index("--")
        own_args, forwarded = argv[:delimiter], argv[delimiter + 1:]
    else:
        own_args, forwarded = argv, []
    args = parser.parse_args(own_args)
    if args.runner_help and forwarded:
        parser.error("--runner-help does not accept forwarded arguments.")
    command, cwd, env = build_command(study, args.phase, args.python, forwarded, args.runner_help)
    print("Study: " + study["id"] + " / " + args.phase, flush=True)
    print("Working directory: " + str(cwd), flush=True)
    print("Command: " + shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    return subprocess.call(command, cwd=cwd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())

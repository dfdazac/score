"""Run named analyses using the inputs and settings in artifacts.json."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path(__file__).with_name("artifacts.json")


def check_inputs(manifest, selected, verify=False):
    paths = sorted({path for name in selected
                    for path in manifest["analyses"][name]["inputs"]})
    errors = []
    for relative in paths:
        path = ROOT / relative
        record = manifest["files"][relative]
        if not path.is_file():
            errors.append(f"Missing: {relative}")
            continue
        if path.stat().st_size != record["bytes"]:
            errors.append(f"Size differs: {relative}")
            continue
        if verify:
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != record["sha256"]:
                errors.append(f"SHA-256 differs: {relative}")
    if errors:
        raise ValueError("\n".join(errors) + "\nRestore the Zenodo artifacts at their manifest paths.")
    print(f"Checked {len(paths)} inputs for {len(selected)} analyses"
          + (" (SHA-256 verified)." if verify else " (paths and sizes)."), flush=True)


def main(args=None):
    manifest = json.loads(MANIFEST.read_text())
    recipes = manifest["analyses"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="analysis names, or all (default)")
    parser.add_argument("--list", action="store_true", help="list names and expected outputs")
    parser.add_argument("--check-inputs", action="store_true", help="validate inputs without running analyses")
    parser.add_argument("--verify", action="store_true", help="also verify input SHA-256 checksums")
    parser.add_argument("--output-dir", type=Path, default=Path("output/analysis"))
    args = parser.parse_args(args)
    if args.list:
        for name, recipe in recipes.items():
            print(f"{name}: {', '.join(recipe.get('outputs', []))}")
        return
    requested = args.tasks or ["all"]
    unknown = set(requested) - set(recipes) - {"all"}
    if unknown:
        parser.error(f"Unknown analyses: {', '.join(sorted(unknown))}. Use --list.")
    selected = list(recipes) if "all" in requested else list(dict.fromkeys(requested))
    try:
        check_inputs(manifest, selected, args.verify)
    except ValueError as error:
        parser.exit(1, str(error) + "\n")
    if args.check_inputs:
        return
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MPLBACKEND": "Agg"}
    for name in selected:
        recipe = recipes[name]
        argv = [sys.executable, str(ROOT / recipe["script"]),
                *[arg.replace("{output_dir}", str(output)) for arg in recipe["args"]]]
        print(f"Running {name}", flush=True)
        if "stdout" in recipe:
            target = output / recipe["stdout"]
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w") as stream:
                subprocess.run(argv, cwd=ROOT, env=env, stdout=stream, check=True)
        else:
            subprocess.run(argv, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()

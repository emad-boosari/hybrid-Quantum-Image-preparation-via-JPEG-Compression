"""Reproduce the 165-image study and compare all numerical CSVs."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path

from benchmark import identify, run
from reports import report, resources

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent/"results"/"reference"
COUNTS = {"misc": 39, "aerials": 38, "textures": 64, "Kodak": 24}
TABLES = ("per_image", "nonzero_frequency", "summary", "minimum_r", "compiled", "model")


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def validate(root):
    manifest = read(HERE/"dataset_manifest.csv")
    names = [entry["file"] for entry in manifest]
    if len(set(names)) != 165 or Counter(Path(n).parent.name for n in names) != COUNTS:
        raise ValueError("Invalid dataset manifest")
    errors = []
    for entry in manifest:
        name = entry["file"]
        path = root/name
        if not path.is_file():
            errors.append(f"Missing {name}")
        elif identify(path, name) != entry:
            errors.append(f"Different SHA-256 for {name}")
    if errors:
        raise ValueError(f"{len(errors)} dataset errors\n"+"\n".join(errors[:12]))
    return names


def equal(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-8, rel_tol=0)
    except ValueError:
        return False


def compare(out):
    failures = []
    for name in TABLES:
        ref, actual = [read(folder/f"{name}.csv") for folder in (REFERENCE, out)]
        if len(ref) != len(actual) or not actual or ref[0].keys() != actual[0].keys():
            failures.append(f"{name}: row count or header mismatch")
            continue
        bad = 0
        for line, (a, b) in enumerate(zip(ref, actual), 2):
            for key, value in a.items():
                if not equal(value, b[key]):
                    if bad < 3:
                        failures.append(f"{name}:{line} {key} expected {value}, got {b[key]}")
                    bad += 1
        print(f"{name}: {len(actual)} rows, {bad} differences")
    if failures:
        raise ValueError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/reproduced"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-data", action="store_true", help="Only check the 165 source images")
    mode.add_argument("--compare-only", action="store_true", help="Check previously generated CSVs")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(REFERENCE.resolve()):
        parser.error("Choose an output folder outside results/reference")
    if not args.compare_only:
        names = validate(args.data)
        print("Verified 165 image hashes")
        if args.check_data:
            return
        rows, table = run(args.data, args.out, names)
        report(rows, table, args.out)
        resources(args.out)
    compare(args.out)


if __name__ == "__main__":
    main()

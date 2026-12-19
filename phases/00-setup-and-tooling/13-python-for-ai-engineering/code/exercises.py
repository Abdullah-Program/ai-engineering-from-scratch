from __future__ import annotations

import ast
import csv
import random
import statistics
import tempfile
from pathlib import Path

import numpy as np

from main import (
    LABEL_FIELD,
    best_time,
    dot,
    format_report,
    load_records,
    make_dataset,
    peak_bytes,
    row_to_record,
    run_demo,
    save_records,
)


def exercise_1():
    print("\n=== Exercise 1: run_demo(seed=7) vs run_demo(seed=8) ===")
    print("--- seed=7 ---")
    print(format_report(run_demo(seed=7)))
    print("\n--- seed=8 ---")
    print(format_report(run_demo(seed=8)))


def median(values: list[float]) -> float:
    if not values:
        raise ValueError("median() needs at least one value")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def exercise_2():
    print("\n=== Exercise 2: pure-Python median vs statistics.median ===")
    for sample in ([3, 1, 2], [4, 1, 3, 2], [10, 2, 38, 23, 38, 23, 21]):
        ours = median(sample)
        stdlib = statistics.median(sample)
        print(f"  {sample} -> ours={ours}, stdlib={stdlib}, match={ours == stdlib}")


def stream_records(path: str | Path, label_field: str = LABEL_FIELD):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return
        names = [key for key in reader.fieldnames if key != label_field]
        for row in reader:
            yield row_to_record(row, names, label_field)


def exercise_3():
    print("\n=== Exercise 3: Peak memory of load_records vs stream_records (200k rows) ===")
    records = make_dataset(200_000, seed=0)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = save_records(records, Path(tmp) / "big.csv")
        del records

        mem_list = peak_bytes(lambda: load_records(csv_path))
        mem_stream = peak_bytes(lambda: sum(1 for _ in stream_records(csv_path)))
        print(f"  load_records peak:   {mem_list:>12,} bytes")
        print(f"  stream_records peak: {mem_stream:>12,} bytes")


def matvec_py(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [dot(row, vector) for row in matrix]


def matvec_np(matrix: list[list[float]], vector: list[float]) -> np.ndarray:
    return np.array(matrix) @ np.array(vector)


def exercise_4():
    print("\n=== Exercise 4: matvec pure Python vs NumPy ===")
    rng = random.Random(0)
    print(f"  {'Size':>6}  {'Python (ms)':>12}  {'NumPy (ms)':>12}  {'Match':>7}")
    for size in (4, 64, 1024):
        matrix = [[rng.random() for _ in range(size)] for _ in range(size)]
        vector = [rng.random() for _ in range(size)]

        py_out = matvec_py(matrix, vector)
        np_out = matvec_np(matrix, vector)
        match = bool(np.allclose(py_out, np_out))

        t_py = best_time(matvec_py, matrix, vector) * 1000
        t_np = best_time(matvec_np, matrix, vector) * 1000
        print(f"  {size:>6}  {t_py:>12.3f}  {t_np:>12.3f}  {str(match):>7}")


def exercise_5():
    print("\n=== Exercise 5: AST construct scan across phases/*/*/code/*.py ===")
    phases_dir = Path(__file__).resolve().parents[3]
    py_files = sorted(phases_dir.glob("*/*/code/*.py"))
    counts = {"ListComp": 0, "Yield": 0, "With": 0}

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = list(ast.walk(tree))
        if any(isinstance(n, ast.ListComp) for n in nodes):
            counts["ListComp"] += 1
        if any(isinstance(n, ast.Yield) for n in nodes):
            counts["Yield"] += 1
        if any(isinstance(n, ast.With) for n in nodes):
            counts["With"] += 1

    print(f"  Scanned {len(py_files)} Python files:")
    for name, count in counts.items():
        print(f"    {name:<10}: {count}")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
    exercise_4()
    exercise_5()

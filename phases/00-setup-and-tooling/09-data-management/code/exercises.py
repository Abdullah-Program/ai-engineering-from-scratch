import time
from datasets import load_dataset
from data_utils import (
    load_and_inspect,
    convert_format,
    load_from_parquet,
    make_splits,
)


def exercise_1():
    print("\n=== Exercise 1: Load nyu-mll/glue (mrpc) & inspect first 5 examples ===")
    ds = load_and_inspect("nyu-mll/glue", "mrpc", split="train")
    print("\nFirst 5 examples:")
    for i in range(5):
        print(f"  [{i}] {ds[i]}")


def exercise_2():
    print("\n=== Exercise 2: Stream C4 for 10 seconds (2 runs) ===")
    for run in (1, 2):
        ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
        start = time.time()
        count = 0
        for _ in ds:
            count += 1
            if time.time() - start >= 10:
                break
        print(f"  Run {run}: streamed {count} examples in 10s")


def exercise_3():
    print("\n=== Exercise 3: Convert to Parquet vs CSV & reload ===")
    ds = load_dataset("nyu-mll/glue", "mrpc", split="train")
    paths = convert_format(ds, "/tmp/data_ex3", "mrpc")
    reloaded = load_from_parquet(str(paths["parquet"]))
    print(f"  Row count matches original ({len(ds)}): {len(ds) == len(reloaded)}")


def exercise_4():
    print("\n=== Exercise 4: Reproducible 70/15/15 split ===")
    ds = load_dataset("nyu-mll/glue", "mrpc", split="train")
    s1 = make_splits(ds, train_ratio=0.7, val_ratio=0.15, seed=42)
    s2 = make_splits(ds, train_ratio=0.7, val_ratio=0.15, seed=42)

    total_split = len(s1["train"]) + len(s1["val"]) + len(s1["test"])
    print(f"  Total matches original ({len(ds)}): {total_split == len(ds)}")
    print(f"  Same train[0]: {s1['train'][0] == s2['train'][0]}")
    print(f"  Same val[0]:   {s1['val'][0] == s2['val'][0]}")
    print(f"  Same test[0]:  {s1['test'][0] == s2['test'][0]}")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
    exercise_4()

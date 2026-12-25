"""Test P5 against exact answer strings on CPU or CUDA."""

import argparse
import json
import math
import random
import secrets
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from solve import TEXT, encode, load, predict, solve

CASES = Path(__file__).with_name("questions.json")
SMOKE = {
    "17/5=": "3.4",
    "17/5=r": "3.4",
    "17/5=...": "3.400",
    "3/8=": "0.375",
    "1/6=": "0.1(6)",
    "1/3=": "0.(3)",
    "0/7=": "0",
    "10/2=": "5",
    "12345-99999=": "-87654",
    "7/13=.....": "0.53846",
    "1/8=p": "0.125",
    "sqrt(2)=.....": "1.41421",
    "12^3=": "1728",
    "929047697696^3=": "801888590542489781342310534099009536",
    "999999+1=": "1000000",
    "123456*765432=": "94497172992",
    "123^2=": "15129",
}


def check_limits(model, device):
    for bad in ["1/0=", "1/00=", "+1=", "17/5=..r", "123*4+5="]:
        try:
            encode(bad, 144)
        except ValueError:
            continue
        raise AssertionError(f"Accepted invalid input {bad}")
    if solve(model, ["1/3="], device, steps=1)[0]["answer"] is not None:
        raise AssertionError("Expected a time limit after one step")


def fresh_cases(excluded, seed):
    """Generate new expressions and use integer arithmetic for the answer key."""
    rng = random.Random(seed)
    rows = []
    for digits in (6, 9, 12, 16, 20):
        while True:
            a, b = (rng.randrange(10 ** (digits - 1), 10 ** digits) for _ in range(2))
            quotient = a * 10**6 // b
            root = math.isqrt(a * 10**12)
            tests = [
                ("+", f"{a}+{b}=", str(a + b)),
                ("-", f"{a}-{b}=", str(a - b)),
                ("*", f"{a}*{b}=", str(a * b)),
                ("^2", f"{a}^2=", str(a**2)),
                ("^3", f"{a}^3=", str(a**3)),
                ("/", f"{a*b}/{b}=", str(a)),
                ("/dec", f"{a}/{b}=......", f"{quotient // 10**6}.{quotient % 10**6:06d}"),
                ("sqrt", f"sqrt({a*a})=", str(a)),
                ("sqrtdec", f"sqrt({a})=......", f"{root // 10**6}.{root % 10**6:06d}"),
            ]
            if all(q not in excluded for _, q, _ in tests):
                break
        excluded.update(q for _, q, _ in tests)
        rows.extend(("fresh", op, q, y, 0) for op, q, y in tests)
    return rows


def get_cases(suite, seed=None):
    if suite == "smoke":
        return [("smoke", "example", q, answer, 0) for q, answer in SMOKE.items()]
    rows = json.loads(CASES.read_text(encoding="utf-8"))
    counts = Counter("challenge" if r[0] == "challenge" else "regression" for r in rows)
    if counts != {"challenge": 60, "regression": 6895} or len({r[2] for r in rows}) != 6955:
        raise ValueError("Expected 6,955 distinct test expressions in questions.json")
    if suite == "all":
        return rows
    if suite == "fresh":
        if seed is None:
            seed = secrets.randbits(32)
        print(f"Seed: {seed}", flush=True)
        return fresh_cases({r[2] for r in rows} | set(SMOKE), seed)
    return [r for r in rows if (r[0] == "challenge") == (suite == "challenge")]


def evaluate(model, rows, device):
    groups = defaultdict(list)
    for group, op, question, expected, width in rows:
        groups[width].append((group, op, question, expected))
    results = []
    start = time.perf_counter()
    for width, cases in sorted(groups.items(), key=lambda pair: (pair[0] == 0, pair[0])):
        size = {0: 12, 64: 64, 144: 24}.get(width, 10)
        for i in range(0, len(cases), size):
            batch = cases[i:i + size]
            questions = [r[2] for r in batch]
            if width:
                # Replay the stored input format, including legacy division suffixes.
                inputs = [[TEXT.index(c) for c in q.rjust(width)] for q in questions]
                predictions = predict(model, inputs, device, 4096)
            else:
                predictions = solve(model, questions, device)
            for case, pred in zip(batch, predictions, strict=True):
                results.append([*case, pred["answer"]])
            if i + size >= len(cases) or (i // size + 1) % 10 == 0:
                print(f"{len(results)}/{len(rows)} checked in {time.perf_counter()-start:.1f}s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu (default), cuda or cuda:0")
    parser.add_argument(
        "--suite", choices=["smoke", "challenge", "regression", "all", "fresh"], default="smoke"
    )
    parser.add_argument("--seed", type=int, help="replay a fresh test run")
    parser.add_argument("--out", type=Path, help="write predictions to a new JSON file")
    args = parser.parse_args()
    torch.set_num_threads(3)
    try:
        if args.out and args.out.exists():
            parser.error(f"{args.out} already exists. Choose a new filename.")
        if args.seed is not None and args.suite != "fresh":
            parser.error("--seed requires --suite fresh")
        rows = get_cases(args.suite, args.seed)
        model = load(args.device)
        if torch.device(args.device).type == "cuda":
            torch.set_float32_matmul_precision("high")
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Running {args.suite} on {args.device}", flush=True)
    if args.suite == "smoke":
        check_limits(model, args.device)
    results = evaluate(model, rows, args.device)
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(results, file, indent=2)
    failures = [r for r in results if r[-1] != r[-2]]
    for group, count in sorted(Counter(r[0] for r in results).items()):
        missed = sum(r[0] == group for r in failures)
        print(f"{group}: {count - missed}/{count}")
    print(f"Exact matches: {len(results) - len(failures)}/{len(rows)}")
    if failures:
        for _, _, q, expected, actual in failures[:5]:
            print(f"{q} expected {expected!r}, got {actual!r}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

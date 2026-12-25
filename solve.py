"""Run P5 on one or more arithmetic expressions."""

import argparse
import re
from pathlib import Path

import torch

TEXT = " 0123456789+-*/^=sqrt().p"
OUT = " 0123456789-.()"
N = r"(?:0|[1-9][0-9]{0,99})"
D = r"[1-9][0-9]{0,99}"
P = r"(?:[1-9]|[1-9][0-9]|1[01][0-9]|120)"
VALID = re.compile(
    rf"(?:{N}[+*-]{N}=|{N}\^[23]=|{N}/{D}=(?:r|\.{{0,100}})|"
    rf"{N}/{P}=p|sqrt\({N}\)=\.{{0,100}})"
)
MODEL_PATH = Path(__file__).with_name("student.jit")


def load(device="cpu"):
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    return torch.jit.load(str(MODEL_PATH), map_location=device).eval()


def encode(question, width):
    if not VALID.fullmatch(question):
        raise ValueError(f"Unsupported syntax or out of range: {question}")
    if len(question) >= width:
        raise ValueError("Input too long for context")
    return [TEXT.index(c) for c in question.rjust(width)]


@torch.inference_mode()
def predict(model, inputs, device, steps):
    x = torch.tensor(inputs, device=device)
    with torch.jit.optimized_execution(False):
        outputs, counts, stops = model(x, steps)
    return [
        {
            "answer": "".join(OUT[i] for i in row if i) if stopped else None,
            "passes": count,
            "stopped": stopped,
        }
        for row, count, stopped in zip(
            outputs.tolist(), counts.tolist(), stops.tolist(), strict=True
        )
    ]


def solve(model, questions, device="cpu", steps=4096):
    if not questions or steps < 1:
        raise ValueError("Provide at least one expression and a positive step limit.")
    width = max(144, 3 * max(map(len, questions)) + 2)
    width = min(448, width + width % 2)
    inputs = [encode(q, width) for q in questions]
    return predict(model, inputs, device, steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expression", nargs="+", help='e.g. "17/5=" or "sqrt(2)=....."')
    parser.add_argument("--device", default="cpu", help="cpu (default), cuda or cuda:0")
    parser.add_argument("--steps", type=int, default=4096, help="iteration limit (default 4096)")
    parser.add_argument("--stats", action="store_true", help="show iteration counts and stop flags")
    args = parser.parse_args()
    torch.set_num_threads(3)
    try:
        model = load(args.device)
        results = solve(model, args.expression, args.device, args.steps)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    for expression, result in zip(args.expression, results, strict=True):
        answer = result["answer"] if result["stopped"] else "LIMIT"
        print(expression, result if args.stats else answer)


if __name__ == "__main__":
    main()

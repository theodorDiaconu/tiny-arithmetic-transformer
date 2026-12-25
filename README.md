<img src="p5.png" align="right" width="136" alt="P5, a tiny calculator robot with a neural network antenna">

# Tiny Arithmetic Transformer

**307 KB · CPU and CUDA · 6,955/6,955 exact matches**

What happens if you give a tiny transformer a hundred 9s and ask it to cube them?

**It gets all 300 digits right.**

Meet **P5**, a self-contained, 39,511-parameter recurrent transformer. At inference time, P5 does all the arithmetic inside the neural network, without an external calculator, arithmetic lookup tables, or a symbolic interpreter. It runs offline on your CPU or GPU.

[Run it](#try-it) · [Check the 300 digits](#the-100-digit-challenge) · [Try to break it](#try-to-break-it) · [See what the score means](#what-the-score-means)

## Try it

Use Python 3.12 and PyTorch. The reference runs used PyTorch 2.5.1. For a CPU installation, run

```sh
git clone https://github.com/theodorDiaconu/tiny-arithmetic-transformer.git
cd tiny-arithmetic-transformer
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python solve.py "999999+1=" "1/6=" "sqrt(2)=....." "929047697696^3="
```

```text
999999+1= 1000000
1/6= 0.1(6)
sqrt(2)=..... 1.41421
929047697696^3= 801888590542489781342310534099009536
```

For an NVIDIA GPU, replace the CPU installation command with the [PyTorch installation command for your CUDA setup](https://pytorch.org/get-started/locally/). Then run

```sh
python solve.py --device cuda "17/5=..." "3-998="
```

Use `cuda:1` to select the second GPU. Add `--stats` to see the iteration count and whether the model stopped. Inference needs only [solve.py](solve.py), [student.jit](student.jit) and PyTorch.

## The 100-digit challenge

Open Python in the repo directory and paste this snippet. P5 goes first. Python checks its answer afterward.

```python
import torch
from solve import load, solve

torch.set_num_threads(3)
n = "9" * 100
answer = solve(load(), [f"{n}^3="])[0]["answer"]
print(answer)
print(answer == str(int(n) ** 3))
```

Look for `True` beneath the 300 digits. Then try replacing `n` with a number of your own.

## What it can do

| Operation | Input | Output |
| --- | --- | --- |
| Addition with carries | `999999+1=` | `1000000` |
| Subtraction with a negative result | `3-998=` | `-995` |
| Multiplication | `123456*765432=` | `94497172992` |
| Integer division with no remainder | `10/2=` | `5` |
| Terminating decimal | `17/5=` | `3.4` |
| Repeating decimal | `1/6=` | `0.1(6)` |
| Fixed decimal places | `17/5=...` | `3.400` |
| Truncated division | `7/13=.....` | `0.53846` |
| Square | `123^2=` | `15129` |
| Cube | `12^3=` | `1728` |
| Exact square root | `sqrt(144)=` | `12` |
| Square root to a chosen precision | `sqrt(2)=.....` | `1.41421` |

### Input rules and limits

- Write one operation per expression with no spaces. Quote each expression in the shell. You can pass several at once.
- Use nonnegative integer operands of up to **100 digits** each. Omit leading zeros. Division by zero, decimal inputs, chained operations and arbitrary powers are unsupported.
- For division and square roots, each dot after `=` requests one decimal place, up to **100 places**. Results are truncated. Use dots for roots of non-square integers.
- In division results, parentheses mark the repeating digits. For compatibility, `17/5=r` also returns `3.4` and `1/8=p` returns `0.125`. The CLI accepts `=p` for divisors from 1 to 120. Prefer plain `=` for new inputs.
- The default budget is 4,096 iterations. Adjust it with `--steps`. If you see `LIMIT`, the model did not finish. Long repeating decimals can exhaust the available space or budget. Try requesting a fixed number of places.

## Run the tests

Start with the smoke test. It checks all seven operations, invalid inputs and the iteration limit. The full suite can take considerably longer.

| Test | CPU | NVIDIA GPU |
| --- | --- | --- |
| Smoke · 17 examples | `python verify.py --device cpu` | `python verify.py --device cuda` |
| Challenge · 60 cases | `python verify.py --suite challenge --device cpu` | `python verify.py --suite challenge --device cuda` |
| Regression · 6,895 cases | `python verify.py --suite regression --device cpu` | `python verify.py --suite regression --device cuda` |
| All 6,955 bundled cases | `python verify.py --suite all --device cpu` | `python verify.py --suite all --device cuda` |
| Fresh · 45 generated cases | `python verify.py --suite fresh --device cpu` | `python verify.py --suite fresh --device cuda` |

[verify.py](verify.py) compares every character, including signs, trailing zeros and parentheses. It exits with a nonzero status on a mismatch. Add `--out answers.json` to save the expected and predicted answers to a new file.

## Try to break it

Pick a seed nobody else has tried. P5 will get 45 new problems, and you can replay the same ones on both devices.

```sh
python verify.py --suite fresh --seed 42 --device cpu --out answers-cpu.json
python verify.py --suite fresh --seed 42 --device cuda --out answers-gpu.json
```

Replace `42` with your seed or omit `--seed` to get a random one printed at startup. The verifier excludes every expression in the bundled and smoke tests. It computes the answer key separately with Python integer arithmetic. Only the expressions go to P5.

Found a wrong digit? [Open an issue](https://github.com/theodorDiaconu/tiny-arithmetic-transformer/issues/new) with the expression, expected answer, actual output and device. Include the seed if you used the generator.

## What the score means

P5 matched **6,955 of 6,955** distinct expressions in [questions.json](questions.json) across two reference runs. The CUDA run covered 6,895 regression cases. The CPU run covered 60 challenges generated after P5 was exported, including two 100-digit inputs whose cubes each have 300 digits.

The training and compression scripts used synthetic internal states. They did not train on the complete expression–answer pairs in this suite. The regression cases were reused during development, so the score measures performance on a known test set. It does not guarantee correctness on every valid input.

The regression runner preserves the original input widths and legacy division syntax. The challenge and fresh tests use the same input formatting as the command line.

<img src="p5.png" align="right" width="128" alt="P5, a tiny calculator robot with a neural network antenna">

# Tiny Arithmetic Transformer

**39,511 parameters** · **307 KB** · [6,955/6,955 exact matches](#what-the-score-means)

Meet **P5**, a self-contained recurrent transformer that runs offline on your CPU or GPU.

At inference time, P5 does all the arithmetic inside the neural network, without an external calculator, arithmetic lookup tables, or a symbolic interpreter.

[Run P5](#try-it) · [Check the 300 digits](#the-100-digit-challenge) · [Run the tests](#run-the-tests) · [Try to break it](#try-to-break-it)

## What it can do

P5 adds, subtracts, multiplies, divides, squares, cubes and takes square roots. It accepts nonnegative integers of up to **100 digits** each.

**A hundred 9s, cubed.** P5 gets [all 300 digits right](#the-100-digit-challenge). It did the same for a randomly generated 100-digit number.

**One divided by 97.** P5 finds the entire **96-digit repeating cycle** and puts parentheses around it.

**The square root of 2, to 50 decimal places.** P5 gets every digit right.

```text
1.41421356237309504880168872420969807856967187537694
```

**A palindrome.** Square nine 1s and watch the digits climb to 9 and back.

```text
111111111² = 12345678987654321
```

<details>
<summary>See all 96 repeating digits and try the examples</summary>

```text
1/97 = 0.(010309278350515463917525773195876288659793814432
          989690721649484536082474226804123711340206185567)
```

The line break is for readability. For the square root, each dot after `=` requests one decimal place.

```sh
python solve.py "1/97="
python solve.py "sqrt(2)=.................................................."
python solve.py "111111111^2="
```

</details>

### What do the dots mean?

The dots tell P5 **how many digits you want after the decimal point**. Type one dot per digit. For example, `sqrt(2)=.....` asks for five digits after the decimal point, so P5 returns `1.41421`.

P4 and P5 both use this notation for square roots and division. You can ask for up to 100 decimal places. Both models truncate at the last requested digit.

| Input | Output | What you get |
| --- | --- | --- |
| `sqrt(144)=` | `12` | Exact integer root |
| `sqrt(2)=` | `1` | Integer part only |
| `sqrt(2)=..` | `1.41` | Two decimal places |
| `sqrt(2)=.....` | `1.41421` | Five decimal places |
| `1/6=` | `0.1(6)` | Parentheses mark the repeating digit |
| `1/6=...` | `0.166` | Three decimal places, truncated |

With **no dots**, square roots return the integer part. Division returns a terminating or repeating decimal.

<details>
<summary><strong>Examples for all seven operations</strong></summary>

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

</details>

<details>
<summary><strong>Input rules, repeating decimals and limits</strong></summary>

- Omit leading zeros. Division by zero, decimal inputs, chained operations and arbitrary powers are unsupported.
- For compatibility, `17/5=r` returns `3.4` and `1/8=p` returns `0.125`. The CLI accepts `=p` for divisors from 1 to 120. Prefer plain `=` for new inputs.
- The default budget is 4,096 iterations. Adjust it with `--steps`. If you see `LIMIT`, the model did not finish. Long repeating decimals can exhaust the available space or budget. Try requesting a fixed number of places.

</details>

## Try it

Use Python 3.12 and PyTorch. The reference runs used PyTorch 2.5.1.

```sh
git clone https://github.com/theodorDiaconu/tiny-arithmetic-transformer.git
cd tiny-arithmetic-transformer
```

### On CPU

Quote each expression and use one operation per expression, with no spaces. You can pass several at once.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python solve.py "111111111^2=" "1/7=" "929047697696^3="
```

The CLI echoes each expression on the left and prints P5’s answer on the right.

```text
111111111^2= 12345678987654321
1/7= 0.(142857)
929047697696^3= 801888590542489781342310534099009536
```

### On an NVIDIA GPU

Use the [PyTorch installer for your CUDA setup](https://pytorch.org/get-started/locally/) in place of the CPU install command.

```sh
python solve.py --device cuda "17/5=..." "3-998="
```

Use `cuda:1` for a second GPU. Add `--stats` to see the iteration count and whether the model stopped.

You only need [solve.py](solve.py), [student.jit](student.jit) and PyTorch to run P5.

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

## Run the tests

### Quick check

The smoke test covers all seven operations, invalid inputs and the iteration limit. Choose your device.

```sh
python verify.py --device cpu
python verify.py --device cuda
```

### Full suite

Run all **6,955 bundled cases** on either device. This takes longer than the 17-example smoke test.

```sh
python verify.py --suite all --device cpu
python verify.py --suite all --device cuda
```

[verify.py](verify.py) compares every character, including signs, trailing zeros and parentheses. It exits with a nonzero status on a mismatch.

<details>
<summary><strong>Run individual suites or save predictions</strong></summary>

Replace `cpu` with `cuda` to run any suite on an NVIDIA GPU.

| Suite | Cases | Command |
| --- | ---: | --- |
| Challenge | 60 | `python verify.py --suite challenge --device cpu` |
| Regression | 6,895 | `python verify.py --suite regression --device cpu` |
| Fresh | 45 | `python verify.py --suite fresh --device cpu` |

Add `--out answers.json` to save the expected and predicted answers to a new file.

</details>

## Try to break it

Pick a seed nobody else has tried. P5 will get **45 new problems**. You can replay the same ones on both devices.

```sh
python verify.py --suite fresh --seed 42 --device cpu --out answers-cpu.json
python verify.py --suite fresh --seed 42 --device cuda --out answers-gpu.json
```

Replace `42` with your seed or omit `--seed` to get a random one printed at startup.

The verifier excludes every expression in the bundled and smoke tests. It computes the answer key separately with Python integer arithmetic. Only the expressions go to P5.

**Found a wrong digit?** [Open an issue](https://github.com/theodorDiaconu/tiny-arithmetic-transformer/issues/new) with the expression, expected answer, actual output and device. Include the seed if you used the generator.

## What the score means

P5 matched **6,955 of 6,955** distinct expressions in [questions.json](questions.json) across two reference runs.

| Reference run | Device | Exact matches |
| --- | --- | ---: |
| Regression cases reused during development | CUDA | 6,895 / 6,895 |
| Challenges generated after P5 was exported | CPU | 60 / 60 |

The training and compression scripts used synthetic internal states. They did not train on the complete expression–answer pairs in this suite.

The score measures performance on these specific cases. It does not guarantee correctness on every valid input.

<details>
<summary>How the verifier formats the inputs</summary>

The regression runner preserves the original input widths and legacy division syntax. The challenge and fresh tests use the same input formatting as the command line.

</details>

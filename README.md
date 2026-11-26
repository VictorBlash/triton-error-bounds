# Triton error bounds

[![CPU checks](https://github.com/VictorBlash/triton-error-bounds/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/VictorBlash/triton-error-bounds/actions/workflows/ci.yml)

LayerNorm and softmax kernels, forward and backward, in [Triton](https://github.com/triton-lang/triton), with a correctness check that gives every output element its own error bound, and every performance claim measured and recorded.

LayerNorm, measured on a Tesla T4 (Google Colab), M = 4096 rows, fp16, against eager `F.layer_norm` and `torch.compile`:

| | vs eager PyTorch | vs torch.compile | Bandwidth |
|:---|:---|:---|:---|
| Forward | 1.3–1.45x at N ≥ 4096 | a wash: 0.93–1.05x up to N = 8192; 1.1–1.3x at 16384–32768 on torch 2.14.1 but 0.97–0.98x on torch 2.11.0 | about 230 GB/s, 72% of the T4's 320 GB/s peak |
| Backward | 1.3–2.0x from N = 1024 | 1.35–1.8x at N = 1024 and N ≥ 4096 (1.2x at 32768 on Triton 3.6.0); tie at 512 and 2048 | up to 200 GB/s |

The eager comparison flatters the forward: inductor's generated forward kernel matches or beats this one at common hidden sizes. The backward is where the custom kernel earns its place. Full tables, the register-spill investigation, a retracted measurement and the reasons behind every tuning constant are in [RESULTS.md](RESULTS.md).

The repo also has a softmax built on the same error model, with an online forward and a tiled backward for rows too wide for one block. Measured on a Tesla T4 (Kaggle, older torch and triton than the Colab runs), same M and dtype, three runs; two baseline columns moved between them (see Limits):

| | vs eager PyTorch | vs torch.compile | Bandwidth |
|:---|:---|:---|:---|
| Forward | 1.1–1.4x, except 0.96–0.99x at N = 16384 | a tie up to N = 8192 (0.96–1.07x across three runs); 1.1–1.2x at 16384, 1.3–1.4x at 32768 | about 230 GB/s up to N = 32768 |
| Backward | 1.9–2.1x up to N = 32768, 1.4x at 65536 | a tie: 0.97–1.01x, except 1.22x at N = 32768 | 220–240 GB/s up to N = 32768 |

Both tables were measured before the launchers gained the device switch described under Limits. It costs about 3 microseconds per call: about 7% at N = 512, under 1% from N = 4096.

Softmax is not a speed win over inductor. It is here because its error model has to budget for the GPU's approximate exp and division, and the GPU run is the only test of that budget: every element of every case stayed inside its bound. `probe_math.py` then measures the budgets directly: on the T4 the worst exp, division and 1 / sqrt results use 0.50, 0.41 and 0.31 of what the model allows. It also shows Triton's exp slightly outside the bound NVIDIA documents for `__expf`, so the budget rests on that measurement and not on the documentation.

Both autograd wrappers were then put inside a model. `train_check.py` trains a small transformer on the T4 three times from the same weights and batches: with PyTorch's LayerNorm and softmax, with PyTorch operations held to the kernels' fp16 contract, and with the Triton wrappers. Every parameter's gradient agrees within 0.1%, at initialization and partly trained; the Triton loss stays within 3e-4 of the reference at every one of 300 steps and all three runs end at the same loss and 100% held-out accuracy; and two deliberately wrong backwards are rejected by 20 to 450 times the limit.

## What is different here

LayerNorm kernels are a Triton tutorial. The verification is the point of this repo.

- **Per-element error bound instead of `atol`/`rtol`.** A fixed tolerance fits one magnitude: an `atol` large enough to accept correct results near zero hides faults smaller than itself, and without one, correct results near zero are rejected. Following "Beyond atol and rtol" (arXiv 2610.38983), the checks derive an acceptance region for every output element from a rounding-error model of the kernel's own arithmetic, and compare against an fp64 reference. One error model covers the forward and both backward paths.
- **Mutation tests, and what they do and do not show.** Deliberately broken kernels (a dropped bias, a dropped gradient term, a reduction that skips a row, an online softmax that never rescales its running sum) run on inputs chosen so that the damage is small, about 1e-3 or less. The bound rejects all six faulty outputs. The fixed-tolerance check these scripts also run, `torch.allclose` with atol = rtol = 1e-3, accepts all six. That is this repo's tolerance being too loose, not a limit of fixed tolerances: `probe_tolerances.py` measured the defaults of `torch.testing.assert_close` (rtol 1e-3, atol 1e-5 for fp16) against an fp64 reference rejecting all six too, while accepting every correct output. The bound pulls ahead when the same faults are planted on smaller values. At a tenth of the magnitude the default tolerance accepts one fault of five and at a hundredth three of five; the bound accepts none and one. Dropping `atol` instead rejects about a third of the correct outputs. The table and the bound's own blind spot are in RESULTS.md under "Fixed tolerances against the bound".
- **Determinism and batch invariance.** No atomics. Two launches are bitwise equal, and a row's output does not depend on which other rows share its batch. The checks assert both, for tensors laid out the same way in memory. Across layouts LayerNorm still gives the same bits and softmax does not: its bits depend on whether the input's row stride is divisible by 16 (see Limits).
- **Measured, not assumed.** The backward switches between two kernel layouts at N = 16384 because the fused kernel was measured spilling registers there. A third layout designed to fix a predicted spill at N = 32768 was measured slower and removed; its numbers stay in RESULTS.md. `probe_spills.py` reports registers, spills and time per kernel so the next change can be measured the same way.
- **Not built, on evidence.** A fused attention kernel was the obvious next step. A go/no-go probe measured a prototype at a tenth of PyTorch's speed on the T4, because Triton cannot use tensor cores below compute capability 8.0. The kernel was not built; the probe and its numbers are kept.

## Files

| File | Contents |
|:---|:---|
| `common.py` | Shared by every script: the rounding-error primitives and ulp budgets, tolerances, assertion and benchmark helpers |
| `layernorm_triton.py` | Forward kernel, launcher, the LayerNorm error bound, forward checks and benchmark |
| `layernorm_triton_bwd.py` | Backward kernels (fused and split paths), launchers, `torch.autograd.Function` wrapper |
| `layernorm_bwd_checks.py` | Backward checks, mutation tests, benchmark |
| `probe_spills.py` | Registers, spills, time and bandwidth per kernel, with a warp sweep |
| `softmax_triton.py` | Softmax forward (block and online) and backward (block and tiled) kernels, launchers, autograd wrapper |
| `softmax_checks.py` | Softmax error bound, checks, mutation tests, benchmark |
| `probe_math.py` | The GPU's fp32 exp, division and 1 / sqrt error in ulps, against the budgets the bounds assume |
| `probe_attention.py` | Go / no-go probe for a fused attention forward: a prototype against PyTorch's attention |
| `probe_tolerances.py` | Fixed tolerances against the per-element bound: which accept every correct output and reject every planted fault |
| `probe_layout.py` | Whether each kernel's output bits depend on the input's row stride, the thread layouts of the compiled variants, and what compiling the softmax kernels without that dependence costs |
| `emulation.py` | fp32 torch stand-ins for every kernel launch, so the probe and the mutation tests can be rehearsed on a CPU |
| `softmax_cpu_check.py` | The softmax error bound against an fp32 emulation of the kernels; runs without a GPU or Triton |
| `layout_cpu_check.py` | The strided-input and non-finite-input checks against the stand-ins and against deliberately broken launchers; runs without a GPU or Triton |
| `train_check.py` | Training-loop check: a small transformer trained through both autograd wrappers, against PyTorch's operations, with mutation tests |
| `device_checks.py` | Whether the launchers run each kernel on the GPU its tensors are on: every check case again on a second GPU, with a guard on Triton's launch hook and a mutation test. Needs two GPUs |
| `probe_stages.py` | Whether Triton's `num_stages` setting changes the kernels that loop: generated code and output bits at 1, 2 and 3 |
| `kaggle_run.py` | Runs the checks or benchmarks on a Kaggle T4 from the command line and returns the result |
| `requirements.txt` | The torch and triton versions of the last GPU run |
| `.github/workflows/ci.yml` | Runs the linter and the CPU scripts on every push. No GPU, so no kernel runs there |
| `RESULTS.md` | Measurements and decisions |

## Running

Needs a CUDA GPU with PyTorch and Triton, on Linux. `requirements.txt` pins the versions of the last GPU run: torch 2.11.0 and triton 3.6.0, the ones on the free Kaggle T4 that produced the softmax results. The LayerNorm results were produced on a free Colab T4 with torch 2.14.1 and triton 3.8.0. Upload every `.py` file: all the scripts import `common.py`.

```
python layernorm_triton.py --skip-bench       # forward checks, about a minute
python layernorm_bwd_checks.py --skip-bench   # backward checks on both paths
python softmax_checks.py --skip-bench         # softmax checks on every path
python layernorm_triton.py                    # checks plus forward benchmark
python layernorm_bwd_checks.py                # checks plus backward benchmark
python softmax_checks.py                      # checks plus both softmax benchmarks
python probe_spills.py --n 16384 32768        # registers and spills per kernel
python probe_math.py                          # exp, division and 1/sqrt error against the budgets
python probe_attention.py                     # is a fused attention kernel worth building on this GPU?
python probe_tolerances.py                    # which fixed tolerances do the job of the per-element bound?
python probe_tolerances.py --emulate          # the same script on the CPU, without Triton: tests the script
python probe_layout.py                        # do the output bits depend on the input's row stride?
python softmax_cpu_check.py                   # error-model check, no GPU needed
python layout_cpu_check.py                    # can the layout and non-finite checks fail? no GPU needed
python train_check.py                         # train a small model through both autograd wrappers
python train_check.py --emulate               # the same script on the CPU, without Triton: tests the script
python device_checks.py                       # is each kernel launched on the GPU its tensors are on? needs two GPUs
python probe_stages.py                        # does Triton's num_stages setting change the kernels that loop?
```

Without a local GPU, `kaggle_run.py` does the upload and the run. It needs the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) (`uv tool install kaggle --with six`, then `kaggle auth login`) and the kernel owner in `KERNEL_ID` at the top of the script set to your Kaggle username.

```
python kaggle_run.py run            # math probe, every check, the training loop and the second-GPU check, a few minutes
python kaggle_run.py run --bench    # checks plus every benchmark
```

It packs every module into one private Kaggle script, so a file cannot be left out of an upload, and it prints the git commit the run was built from. The exit status is 0 only if every command passed.

Every check prints an `ok` line; a failure raises with the check name and, for the bound, the worst element. The benchmarks include eager PyTorch and `torch.compile` columns; `--no-compile` leaves the compiled one out.

Every push also runs `ruff check`, the four CPU scripts (`softmax_cpu_check.py`, `probe_tolerances.py --emulate`, `train_check.py --emulate`, `layout_cpu_check.py`) and the self-tests of `device_checks.py` and `probe_stages.py` on GitHub Actions. The hosted runners have no GPU and the emulation replaces every kernel launch, so the badge at the top says the error model and the scripts hold together. It says nothing about the kernels; only a GPU run does.

Use in a model:

```python
from layernorm_triton_bwd import layer_norm_autograd

# x: fp16 or bf16 CUDA tensor of shape (..., N). weight and bias must have x's dtype,
# so fp32 parameters (the usual case under autocast) are cast at the call.
y = layer_norm_autograd(x, weight.to(x.dtype), bias.to(x.dtype))
```

## Limits

- Every number and every passed check is from a Tesla T4, compute capability 7.5. [Triton's README](https://github.com/triton-lang/triton/blob/main/README.md) lists NVIDIA GPUs of compute capability 8.0 or higher as supported hardware, so the T4 is below Triton's stated support. Nothing here has run on a supported GPU.
- The softmax kernels' output bits depend on how the input is laid out in memory. Triton compiles a separate variant of a kernel when a row stride is divisible by 16, with a different thread layout, and all four softmax kernels round a few elements differently in the two variants: the same values in a strided view and in a contiguous copy can come out one fp16 unit in the last place apart. `probe_layout.py` measured it; LayerNorm gives the same bits at every stride. Compiling the softmax kernels without that specialization removes the dependence and was measured up to 1.7 times slower (block backward at N = 32768), so it was not kept. The layout check in `softmax_checks.py` therefore requires the per-element bound of every strided view, and the same bits as a contiguous copy only where Triton compiles both launches the same way.
- That narrowed check passes on the T4, as does everything else `kaggle_run.py run` runs (commit a9e8c74, 2026-11-26). It covers fp16 views at two widths, 5000 and 4992; no bf16 view has been checked. Details are in RESULTS.md under "Strided and non-finite inputs".
- fp16 and bf16 inputs only, with fp32 statistics. No fp32 input path.
- `x`, `weight` and `bias` must share one dtype; the LayerNorm launchers raise a `TypeError` otherwise. Under autocast a model's parameters stay fp32, so they are cast at the call, as in the snippet above and in `train_check.py`. The kernels then read the weight and bias rounded to that dtype, and the gradients reach the fp32 parameters through the cast.
- All of a call's tensors have to be on one CUDA device; it need not be torch's current one. Triton picks the GPU for a launch from `torch.cuda.current_device()`, not from the tensors it is given (`JITFunction.run` in Triton 3.6.0), so the launchers make their tensors' GPU current around each launch and refuse tensors on two devices. `device_checks.py` checked that on two T4s, with a guard that stops a launch on the wrong GPU before it reaches the hardware (commit a9e8c74, 2026-11-26). It was not run on two different GPU models, and what a launch on the wrong GPU would do was never observed.
- The device switch adds about 3 microseconds to every launcher call (2.72 measured on Kaggle's CPU), and every benchmark table was measured before it existed. That is about 7% of the fastest cells, the forwards at N = 512 (0.0396 ms for softmax, 0.0418 ms for LayerNorm), and under 1% of the LayerNorm forward from N = 4096 up. So at N = 512 and 1024 the comparisons with `torch.compile` are that much less favourable than the tables say. The tables have not been measured again.
- `num_stages` is left at Triton's default. On the T4 it changes nothing: Triton 3.6.0 gives it to no compiler pass below compute capability 8.0, and `probe_stages.py` found the same generated code and the same output bits at 1, 2 and 3 for every kernel that loops. On a newer GPU it may matter; run the probe there.
- LayerNorm rows must fit one block: N ≤ 32768 for fp16 and bf16. Softmax has no such limit, but above it uses the slower two-pass paths.
- Tuning constants (the layout switch at N = 16384, the 8-warp cap on the dx kernel, the softmax block limit and tile width) are T4 measurements. Rerun the probe and benchmarks before trusting them on another GPU.
- The Colab and Kaggle numbers come from different torch and triton versions. RESULTS.md has LayerNorm on both; the two disagree on whether the forward beats `torch.compile` at N ≥ 16384.
- Timings are means over `do_bench`'s timed runs; the benchmarks print the median beside them. For the Triton kernels the two agree within 0.5%. Two baseline columns move between runs on the Kaggle T4 (eager LayerNorm forward at N ≤ 1024, inductor's softmax forward at N ≥ 4096), so comparisons against them are ranges. No table was measured on torch 2.15.0 with triton 3.9.0.
- The backward numbers at N = 32768 assume Triton 3.8.0 or later. On 3.6.0 and 3.7.1 Triton generates code that spills more registers there, and the backward is 9 to 12% slower at that width only. Measured on one GPU with only Triton changed; see RESULTS.md.
- The approximate-math budgets were measured on one GPU model and one Triton version. Run `probe_math.py` before trusting the bounds on another.
- The training-loop check is one small model: LayerNorm at width 256, softmax at width 64, fp16, 300 steps, one seed, contiguous tensors. It shows the wrappers are drop-in there. It does not time them, and it does not cover bf16 or the wide rows the benchmarks use.
- The LayerNorm bound assumes no fp32 overflow or underflow. Both bounds assume approximate sqrt, division and exp stay within stated ulp budgets; the constants are in `common.py`.

## License

MIT. See [LICENSE](LICENSE).

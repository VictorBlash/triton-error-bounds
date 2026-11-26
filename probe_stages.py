#!/usr/bin/env python3
"""Does Triton's num_stages setting matter for the kernels here that loop?

num_stages is an option of Triton's loop passes. No kernel in this repo sets it, so every
kernel is compiled with Triton's default, 3. In Triton 3.6.0 the NVIDIA backend hands
num_stages only to passes it runs for compute capability 8.0 and above
(third_party/nvidia/backend/compiler.py); below that, as on a Tesla T4, no pass is given
it. So on a T4 the expectation is that it changes nothing. This probe checks that, and
measures the difference on a GPU where it does change something. It changes nothing in
the repo: the kernels keep the default.

It covers the launch paths whose kernels loop: the fused LayerNorm backward (over rows),
the split LayerNorm backward (its dw/db kernel loops over rows), the online softmax forward
and the tiled softmax backward (both walk column tiles). For each path and width it runs
the launcher with every kernel on the path given num_stages 1, 2 and 3, and prints:

  - whether Triton generated the same PTX as at 3, for every kernel on the path,
  - whether the outputs have the same bits as at 3,
  - only where the PTX differs or could not be read: mean ms at that value over mean ms
    at 3 (below 1: faster than the default). Identical PTX is the same program, so
    timing it again would measure noise.

A timed ratio is one do_bench measurement per side. The probe counts it as a difference
only beyond 3%, the threshold this repo used when it timed the stride specialization
(RESULTS.md, "Strided and non-finite inputs").

--self-test checks, with no GPU, that the wrapper this probe puts around a kernel passes
num_stages into every launch and is taken off again. CI runs that.

Usage: python probe_stages.py
       python probe_stages.py --self-test
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import types
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

import torch

from common import require_cuda, time_fn

STAGES = (1, 2, 3)
DEFAULT_STAGES = 3  # CUDAOptions.num_stages in Triton 3.6.0
M = 4096  # the row count of every benchmark table in RESULTS.md
THRESHOLD = 0.03

Outputs = tuple[torch.Tensor, ...]
Kernels = Sequence[tuple[object, str]]  # (module that launches the kernel, the kernel's name in it)
Runner = Callable[[], Outputs]


class Staged:
    """Stands in for a jitted kernel and adds num_stages to every launch made through it.

    The compiled handle each launch returns is kept in `handles` under the kernel's name.
    """

    def __init__(self, name: str, kernel: object, num_stages: int, handles: dict[str, object]) -> None:
        self._name = name
        self._kernel = kernel
        self._num_stages = num_stages
        self._handles = handles

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., object]:
        launch = self._kernel[grid]  # type: ignore[index]

        def run(*args: object, **kwargs: object) -> object:
            handle = launch(*args, num_stages=self._num_stages, **kwargs)
            self._handles[self._name] = handle
            return handle

        return run


@contextlib.contextmanager
def staged(kernels: Kernels, num_stages: int) -> Iterator[dict[str, object]]:
    """Launch the named kernels with `num_stages` for the duration of the block.

    Yields:
        {kernel name: the compiled handle of its latest launch}, filled as launches happen.
    """
    handles: dict[str, object] = {}
    originals = [(module, name, getattr(module, name)) for module, name in kernels]
    for module, name, kernel in originals:
        setattr(module, name, Staged(name, kernel, num_stages, handles))
    try:
        yield handles
    finally:
        for module, name, kernel in originals:
            setattr(module, name, kernel)


def ptx_of(handle: object) -> str | None:
    """The PTX Triton generated for a compiled kernel, or None if this Triton does not expose it."""
    try:
        return str(handle.asm["ptx"])  # type: ignore[attr-defined]
    except (AttributeError, KeyError):  # the one step that depends on Triton's internals
        return None


class LoopPath(NamedTuple):
    """A launch path whose kernels loop."""

    name: str
    kernels: Kernels
    widths: tuple[int, ...]
    runner: Callable[[int, str], Runner]  # (width, device) -> a call that runs the launcher


class Compiled(NamedTuple):
    """One path at one width and one num_stages, after one launch."""

    outputs: Outputs
    ptx: dict[str, str | None]  # by kernel name


def compile_at(path: LoopPath, run: Runner, stages: int, n: int) -> Compiled:
    """Launch one path once with `stages`, which compiles its kernels, and keep the outputs and the PTX.

    Raises:
        AssertionError: a kernel of the path was not launched through the wrapper, so its
            num_stages was not set and the comparison would compare nothing.
    """
    with staged(path.kernels, stages) as handles:
        outputs = run()
        missing = [name for _, name in path.kernels if name not in handles]
        assert not missing, f"{path.name} at N = {n} did not launch {missing}"
        return Compiled(outputs, {name: ptx_of(handle) for name, handle in handles.items()})


def same_ptx(got: Compiled, default: Compiled) -> bool | None:
    """Whether every kernel's PTX matches the default's. None if a PTX could not be read."""
    pairs = [(got.ptx[name], default.ptx[name]) for name in default.ptx]
    if any(a is None or b is None for a, b in pairs):
        return None
    return all(a == b for a, b in pairs)


def same_bits(got: Compiled, default: Compiled) -> bool:
    """Whether every output is bit-identical to the default's."""
    return all(torch.equal(a, b) for a, b in zip(got.outputs, default.outputs, strict=True))


def timed_ratio(path: LoopPath, run: Runner, stages: int) -> float:
    """Mean time with `stages` over mean time with the default, one do_bench measurement each."""
    with staged(path.kernels, stages):
        other = time_fn(run)
    with staged(path.kernels, DEFAULT_STAGES):
        default = time_fn(run)
    return other.mean / default.mean


def gpu_paths() -> list[LoopPath]:
    """The paths to probe. Imports the kernel modules, so call it only where Triton is installed."""
    import layernorm_triton as ln
    import layernorm_triton_bwd as lb
    import softmax_checks as sm
    import softmax_triton as st

    def layer_norm_bwd(path: str) -> Callable[[int, str], Runner]:
        def runner(n: int, device: str) -> Runner:
            x, w, b = ln.make_inputs((M, n), torch.float16, device)
            dy = torch.randn_like(x)
            _, mean, rstd = ln.layer_norm_triton_fwd(x, w, b)
            return lambda: lb.layer_norm_triton_bwd(dy, x, w, mean, rstd, path=path)

        return runner

    def softmax_fwd_online(n: int, device: str) -> Runner:
        x = sm.make_inputs((M, n), torch.float16, device)
        return lambda: (st.softmax_triton(x, path="online"),)

    def softmax_bwd_tiled(n: int, device: str) -> Runner:
        x = sm.make_inputs((M, n), torch.float16, device)
        y = st.softmax_triton(x)
        dy = torch.randn_like(x)
        return lambda: (st.softmax_triton_bwd(dy, y, path="tiled"),)

    fused = ((lb, "_layer_norm_bwd_fused_kernel"),)
    split = ((lb, "_layer_norm_bwd_dx_kernel"), (lb, "_layer_norm_bwd_dwdb_kernel"))
    online = ((st, "_softmax_fwd_online_kernel"),)
    tiled = ((st, "_softmax_bwd_tiled_kernel"),)
    return [
        LoopPath("LayerNorm backward, fused", fused, (1024, 4096, 8192), layer_norm_bwd("fused")),
        LoopPath("LayerNorm backward, split", split, (16384, 32768), layer_norm_bwd("split")),
        LoopPath("softmax forward, online", online, (16384, 32768, 65536), softmax_fwd_online),
        LoopPath("softmax backward, tiled", tiled, (16384, 32768, 65536), softmax_bwd_tiled),
    ]


def word(flag: bool | None) -> str:
    """Table cell for a comparison: same, DIFFERS, or ? where it could not be made."""
    return "?" if flag is None else ("same" if flag else "DIFFERS")


def probe(device: str) -> None:
    """Compare every path at every width across STAGES and print the table and its summary."""
    capability = torch.cuda.get_device_capability(device)
    print(f"{torch.cuda.get_device_name(device)}, compute capability {capability[0]}.{capability[1]}")
    print(f"fp16 inputs, {M} rows. Each column compares num_stages 1 or 2 with {DEFAULT_STAGES}, Triton's default.")
    print("time: mean ms over the default's, measured only where the PTX is not known to be the same.\n")
    others = [stages for stages in STAGES if stages != DEFAULT_STAGES]
    header = [f"{'path':<26} {'N':>6}"]
    header += [f"{f'PTX at {s}':>9} {f'bits at {s}':>10} {f'time at {s}':>10}" for s in others]
    print(" ".join(header))

    comparisons = code_differs = bits_differ = 0
    ratios: list[tuple[float, str]] = []
    for path in gpu_paths():
        for n in path.widths:
            run = path.runner(n, device)
            default = compile_at(path, run, DEFAULT_STAGES, n)
            row = [f"{path.name:<26} {n:>6}"]
            for stages in others:
                got = compile_at(path, run, stages, n)
                ptx, bits = same_ptx(got, default), same_bits(got, default)
                comparisons += 1
                code_differs += ptx is not True
                bits_differ += not bits
                time_cell = "-"
                if ptx is not True:
                    ratio = timed_ratio(path, run, stages)
                    ratios.append((ratio, f"{path.name} at N = {n}, num_stages = {stages}"))
                    time_cell = f"{ratio:.3f}"
                row.append(f"{word(ptx):>9} {word(bits):>10} {time_cell:>10}")
            print(" ".join(row))

    print(f"\n{comparisons} comparisons with the default.")
    print(f"PTX not known to be the same as the default's: {code_differs}. Outputs with different bits: {bits_differ}.")
    if not ratios:
        print("Nothing was timed: every comparison ran the same program as the default.")
        return
    faster = sorted(r for r in ratios if r[0] < 1 - THRESHOLD)
    slower = sorted(r for r in ratios if r[0] > 1 + THRESHOLD)
    print(f"Timed: {len(ratios)}. Smallest ratio {min(ratios)[0]:.3f} ({min(ratios)[1]}).")
    print(f"More than {THRESHOLD:.0%} faster than the default: {len(faster)}. Slower by as much: {len(slower)}.")
    for ratio, what in faster:
        print(f"  faster: {ratio:.3f}  {what}")


def self_test() -> None:
    """The wrapper passes num_stages into every launch and is taken off again. Needs no GPU.

    Raises:
        AssertionError: it does not.
    """

    class FakeKernel:
        def __init__(self) -> None:
            self.launches: list[tuple[object, ...]] = []

        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., str]:
            def launch(*args: object, **kwargs: object) -> str:
                self.launches.append((grid, args, kwargs))
                return "handle"

            return launch

    fake = FakeKernel()
    module = types.SimpleNamespace(kernel=fake)
    with staged(((module, "kernel"),), 2) as handles:
        assert module.kernel is not fake, "staged() did not wrap the kernel"
        module.kernel[(4,)](1, 2, BLOCK_SIZE=8)
    assert fake.launches == [((4,), (1, 2), {"BLOCK_SIZE": 8, "num_stages": 2})], f"launched as {fake.launches}"
    assert handles == {"kernel": "handle"}, f"handles kept as {handles}"
    assert module.kernel is fake, "staged() did not put the kernel back"

    a = Compiled((torch.ones(2),), {"k": "code"})
    assert same_ptx(a, a) is True and same_bits(a, a)
    assert same_ptx(Compiled(a.outputs, {"k": "other"}), a) is False
    assert same_ptx(Compiled(a.outputs, {"k": None}), a) is None
    assert not same_bits(Compiled((torch.zeros(2),), a.ptx), a)
    print("ok  self-test: the wrapper adds num_stages to a launch, keeps its handle, and is taken off again")


def main() -> int:
    parser = argparse.ArgumentParser(description="Does Triton's num_stages setting matter for the kernels that loop?")
    parser.add_argument("--self-test", action="store_true", help="only the part that needs no GPU")
    args = parser.parse_args()

    self_test()
    if args.self_test:
        return 0
    device = require_cuda()
    if device is None:
        return 1
    probe(device)
    return 0


if __name__ == "__main__":
    sys.exit(main())

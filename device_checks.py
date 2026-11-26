#!/usr/bin/env python3
"""Do the launchers run each kernel on the GPU its tensors are on?

Triton takes the GPU for a launch from torch.cuda.current_device(), not from the tensors it
is given (JITFunction.run in Triton 3.6.0). So a launcher has to make its tensors' device
current around every launch, and has to refuse tensors that sit on two devices. Every
other check in this repo has all tensors on the current device, where a launcher that
does neither still passes.

With two GPUs this script keeps cuda:0 current and builds every tensor on cuda:1. A guard
on Triton's launch hook notes the current device at each launch and stops a launch on any
other device before it reaches the GPU. Then:

1. Every case of the three check scripts runs again with its tensors on cuda:1, forward
   and backward on every path, and so do their strided-view checks and the non-finite
   check. Every kernel must launch on cuda:1, each of those checks must hold, and cuda:0
   must be current afterwards. The scripts' mutation tests are left out: they test the
   error bound, and some launch a faulty kernel directly, with no launcher around it.
2. Each launcher must refuse tensors on two devices with a ValueError that says so,
   before any launch.
3. Mutation test: with the device switch taken out of the launchers, step 1 must stop at
   its first launch. A check that cannot fail is not a check.
4. It times the switch on the CPU side: what a launch pays for it.

What this does not show. The guard stops a launch on the wrong GPU, so this script never
observes what the hardware does with one. Step 3 stops at the first forward launch. The
cases also run the autograd wrappers, but PyTorch may already make a tensor's device
current while it runs a backward, so their backward is not a separate test of the switch;
the direct calls to the backward launchers are.

--self-test runs what needs no GPU: the same-device rule on stand-in tensors, the guard
with a made-up current device on a stand-in for Triton's hook list, and the way step 3
takes the switch out. CI runs that. It tests this script, not the launchers.

Usage: python device_checks.py [--require-two-gpus]
       python device_checks.py --self-test
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import sys
import time
import types
from collections.abc import Callable, Iterator
from typing import Protocol

import torch

from common import launching_on, one_cuda_device

HOME, AWAY = 0, 1  # cuda:HOME stays torch's current device; every tensor is built on cuda:AWAY
NO_DEVICE = -1  # a guard expecting this stops every launch
SWITCH = "launching_on"  # the name each kernel module calls to make its tensors' device current
SWITCH_MODULES = ("layernorm_triton", "layernorm_triton_bwd", "softmax_triton")
SWITCH_TIMING_ROUNDS = 20000
DEVICE_ERROR = "must be on one CUDA device"  # what one_cuda_device says about tensors on two devices


class WrongDeviceLaunch(RuntimeError):
    """A kernel was about to launch on a device other than the one the guard expects."""


class LaunchGuard:
    """Counts kernel launches and stops any that would run on a device other than `expected`.

    Triton calls its launch_enter_hook before a launch reaches the GPU, and an exception
    from the hook cancels the launch: the launcher Triton 3.6.0 generates returns before
    it reads a pointer. `current` is how the guard learns the current device, so the
    self-test can drive it without a GPU.
    """

    def __init__(self, expected: int, current: Callable[[], int]) -> None:
        self.expected = expected
        self.launches = 0
        self._current = current

    def __call__(self, metadata: object = None) -> None:
        device = self._current()
        if device != self.expected:
            raise WrongDeviceLaunch(f"a kernel was about to launch on cuda:{device}, expected cuda:{self.expected}")
        self.launches += 1


class HookList(Protocol):
    """What this script uses of Triton's launch_enter_hook (a HookChain in Triton 3.6.0)."""

    def add(self, func: Callable[..., None]) -> None: ...

    def remove(self, func: Callable[..., None]) -> None: ...


@contextlib.contextmanager
def guarding(
    expected: int, hooks: HookList | None = None, current: Callable[[], int] = torch.cuda.current_device
) -> Iterator[LaunchGuard]:
    """Attach a LaunchGuard to a launch hook list for the duration of the block.

    Args:
        expected: the device index every launch must happen on.
        hooks: the hook list. Triton's own if not given; the self-test gives a stand-in.
        current: how to read the current device. torch's if not given.
    """
    if hooks is None:
        from triton import knobs  # here, not at the top: --self-test also runs where Triton is not installed

        hooks = knobs.runtime.launch_enter_hook
    guard = LaunchGuard(expected, current)
    hooks.add(guard)
    try:
        yield guard
    finally:
        hooks.remove(guard)


@contextlib.contextmanager
def without_switch() -> Iterator[None]:
    """Take the device switch out of every launcher: inside the block they launch on whatever device is current.

    Raises:
        AssertionError: a kernel module does not use the switch, so taking it out would change nothing there.
    """
    modules = [importlib.import_module(name) for name in SWITCH_MODULES]
    for module in modules:
        assert getattr(module, SWITCH, None) is launching_on, f"{module.__name__} does not use {SWITCH}"
    for module in modules:
        setattr(module, SWITCH, contextlib.nullcontext)
    try:
        yield
    finally:
        for module in modules:
            setattr(module, SWITCH, launching_on)


def run_cases(device: str) -> tuple[int, int]:
    """Run the three check scripts' cases, strided-view checks and non-finite check with the tensors on `device`.

    Their mutation tests are not run: some launch a faulty kernel directly, with no launcher around it.

    Returns:
        (cases run, other checks run).

    Raises:
        AssertionError: a check failed. The message names the check.
        WrongDeviceLaunch: a guard stopped a launch.
    """
    import layernorm_bwd_checks as ln_bwd
    import layernorm_triton as ln
    import softmax_checks as sm
    from softmax_triton import default_fwd_path

    ran = 0
    for shape, dtype, offset, _ in ln.CASES:
        x, w, b = ln.make_inputs(shape, dtype, device, offset)
        ln.check_kernel(x, w, b)
        ln_bwd.check_backward(x, w, b)
        ran += 1
    for shape, dtype, kind, _ in sm.CASES:
        x = sm.make_inputs(shape, dtype, device, kind=kind)
        ys, _ = sm.check_forward(x)
        sm.check_backward(x, ys[default_fwd_path(shape[-1])])
        ran += 1
    others = (ln.check_strided_inputs, ln.check_non_finite_rows, ln_bwd.check_strided_inputs, sm.check_strided_inputs)
    for check in others:
        check(device)
    return ran, len(others)


def check_refusals(home: str, away: str) -> int:
    """Each launcher must refuse tensors on two devices with a ValueError, before any launch.

    Returns:
        The number of refusals checked.

    Raises:
        AssertionError: a launcher took tensors on two devices as far as a launch, or
            refused them for some other reason than their devices.
    """
    import layernorm_triton as ln
    from layernorm_triton_bwd import layer_norm_triton_bwd
    from softmax_triton import softmax_triton, softmax_triton_bwd

    with guarding(AWAY):
        x, w, b = ln.make_inputs((8, 64), torch.float16, away)
        _, mean, rstd = ln.layer_norm_triton_fwd(x, w, b)
        y = softmax_triton(x)
    dy = torch.randn_like(x)

    mixed: dict[str, Callable[[], object]] = {
        "LayerNorm forward, weight elsewhere": lambda: ln.layer_norm_triton_fwd(x, w.to(home), b),
        "LayerNorm forward, bias elsewhere": lambda: ln.layer_norm_triton_fwd(x, w, b.to(home)),
        "LayerNorm backward, dy elsewhere": lambda: layer_norm_triton_bwd(dy.to(home), x, w, mean, rstd),
        "LayerNorm backward, weight elsewhere": lambda: layer_norm_triton_bwd(dy, x, w.to(home), mean, rstd),
        "LayerNorm backward, mean elsewhere": lambda: layer_norm_triton_bwd(dy, x, w, mean.to(home), rstd),
        "LayerNorm backward, rstd elsewhere": lambda: layer_norm_triton_bwd(dy, x, w, mean, rstd.to(home)),
        "softmax backward, dy elsewhere": lambda: softmax_triton_bwd(dy.to(home), y),
    }
    # A launcher that fails to refuse would go on to launch with a pointer from the other
    # GPU. This guard expects no device at all, so it stops that launch too.
    with guarding(NO_DEVICE):
        for what, call in mixed.items():
            try:
                call()
            except ValueError as error:
                assert DEVICE_ERROR in str(error), f"refused for another reason: {what}: {error}"
                print(f"ok  refused: {what}\n      {error}")
            except WrongDeviceLaunch:
                raise AssertionError(f"not refused, the launcher went on to launch: {what}") from None
            else:
                raise AssertionError(f"not refused: {what}")
    return len(mixed)


def switch_cost_us(device: str) -> float:
    """Microseconds one launch pays for the device switch when its tensors are on `device`."""
    target = torch.device(device)
    start = time.perf_counter()
    for _ in range(SWITCH_TIMING_ROUNDS):
        with launching_on(target):
            pass
    return (time.perf_counter() - start) / SWITCH_TIMING_ROUNDS * 1e6


def gpu_checks() -> None:
    """Steps 1 to 4. Needs two CUDA GPUs.

    Raises:
        AssertionError: a step failed. The message says which and why.
    """
    home, away = f"cuda:{HOME}", f"cuda:{AWAY}"
    torch.cuda.set_device(HOME)

    with guarding(AWAY) as guard:
        cases, others = run_cases(away)
    assert guard.launches > 0, "the launch hook saw no launch, so it cannot vouch for where the kernels ran"
    assert torch.cuda.current_device() == HOME, "the launchers left another device current"
    print(
        f"ok  {cases} cases, the strided-view checks and the non-finite check ({others} checks) with every tensor "
        f"on {away} and {home} current: {guard.launches} kernel launches, all on {away}; {home} is current afterwards"
    )

    refused = check_refusals(home, away)
    assert torch.cuda.current_device() == HOME, "a refused call left another device current"
    print(f"ok  {refused} calls with tensors on two devices were refused before any launch")

    # Step 1 has just shown the hook sees every launch, so it will stop the ones below.
    with without_switch(), guarding(AWAY) as guard:
        try:
            run_cases(away)
        except WrongDeviceLaunch as error:
            stopped = str(error)
        else:
            raise AssertionError(
                "launchers without the device switch passed every case: this script cannot tell them from the real ones"
            )
    assert guard.launches == 0, f"{guard.launches} launches went through before the launchers without the switch failed"
    assert torch.cuda.current_device() == HOME
    print(f"ok  mutation test: launchers without the device switch are stopped at their first launch\n      {stopped}")

    same, other = switch_cost_us(home), switch_cost_us(away)
    print(
        f"the switch costs {same:.2f} microseconds per launch with the tensors on the current device, "
        f"{other:.2f} with them on another ({SWITCH_TIMING_ROUNDS} rounds each, CPU side only)"
    )


def _message(call: Callable[[], object]) -> str:
    """The message of the ValueError `call` raises, or "" if it raises none."""
    try:
        call()
    except ValueError as error:
        return str(error)
    return ""


def self_test() -> None:
    """The same-device rule, the guard and the switch removal, with no GPU.

    Raises:
        AssertionError: one of them does not behave as the GPU steps assume.
    """

    def on(device: str) -> types.SimpleNamespace:
        """A stand-in tensor: one_cuda_device reads nothing but .device."""
        return types.SimpleNamespace(device=torch.device(device))

    assert one_cuda_device(x=on("cuda:1"), w=on("cuda:1")) == torch.device("cuda:1")
    wrong = [
        {"x": on("cuda:1"), "w": on("cuda:0")},
        {"x": on("cuda:0"), "w": on("cuda:0"), "b": on("cuda:1")},
        {"x": on("cuda:0"), "w": on("cpu")},
        {"x": on("cpu")},
    ]
    for tensors in wrong:
        where = {name: str(t.device) for name, t in tensors.items()}
        try:
            one_cuda_device(**tensors)
        except ValueError:
            continue
        raise AssertionError(f"one_cuda_device accepted {where}")

    class FakeHooks:
        """Triton's HookChain as this script uses it: add, remove, and a call with the launch metadata."""

        def __init__(self) -> None:
            self.calls: list[Callable[..., None]] = []

        def add(self, func: Callable[..., None]) -> None:
            self.calls.append(func)

        def remove(self, func: Callable[..., None]) -> None:
            self.calls.remove(func)

        def __call__(self, metadata: object) -> None:
            for call in self.calls:
                call(metadata)

    hooks, current = FakeHooks(), [AWAY]
    with guarding(AWAY, hooks, lambda: current[0]) as guard:
        hooks(None)
        hooks(None)
        current[0] = HOME
        try:
            hooks(None)
        except WrongDeviceLaunch:
            pass
        else:
            raise AssertionError("the guard let through a launch on the wrong device")
    assert guard.launches == 2, f"the guard counted {guard.launches} launches, 2 were let through"
    assert not hooks.calls, "guarding() left its guard on the hook list"
    assert DEVICE_ERROR in _message(lambda: one_cuda_device(x=on("cuda:1"), w=on("cuda:0")))

    import softmax_cpu_check  # noqa: F401  registers a stand-in for triton where it is not installed

    # Imported by name after the line above, which has to run first.
    modules = [importlib.import_module(name) for name in SWITCH_MODULES]
    with without_switch():
        for module in modules:
            assert getattr(module, SWITCH) is contextlib.nullcontext, f"the switch is still in {module.__name__}"
    for module in modules:
        assert getattr(module, SWITCH) is launching_on, f"the switch was not put back in {module.__name__}"
    print(
        f"ok  self-test: tensors on two devices or off CUDA are refused ({len(wrong)} layouts), the guard stops "
        f"a launch on the wrong device, and the switch can be taken out of {len(SWITCH_MODULES)} modules and put back"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Do the launchers run each kernel on the GPU its tensors are on?")
    parser.add_argument("--self-test", action="store_true", help="only the parts that need no GPU")
    parser.add_argument("--require-two-gpus", action="store_true", help="fail, not skip, with fewer than two GPUs")
    args = parser.parse_args()

    self_test()
    if args.self_test:
        return 0

    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if gpus < 2:
        print(f"SKIPPED: the device checks need two CUDA GPUs and this machine has {gpus}. Nothing was checked.")
        return 1 if args.require_two_gpus else 0
    gpu_checks()
    print("\nOK: 0 failures")
    return 0


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import csv
import json

import pytest
import torch

from d2srm.derivative_backend.outputs import DerivativeBundle
from d2srm.pde.custom_pde import (
    CustomPDESpec,
    build_custom_problem,
    load_problem_spec,
    save_problem_spec,
)
from scripts.custom_pde.plot_diagnostics import plot_diagnostics
from scripts.custom_pde.plot_solution_slice import plot_solution_slice
from scripts.custom_pde.solve import main as solve_main


def test_custom_pde_spec_round_trip_and_fingerprint(tmp_path):
    spec = CustomPDESpec(
        d=3,
        T=0.75,
        x0=(0.0, 0.25, -0.5),
        trace_abs_coefficient=0.15,
        phase_offset=-0.2,
    )
    path = save_problem_spec(spec, tmp_path / "problem_spec.json")
    assert load_problem_spec(path) == spec

    pde, oracle = build_custom_problem(
        spec,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    changed, _ = build_custom_problem(
        CustomPDESpec(
            d=3,
            T=0.75,
            x0=(0.0, 0.25, -0.5),
            trace_abs_coefficient=0.2,
            phase_offset=-0.2,
        ),
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert oracle.problem_fingerprint == pde.fingerprint()
    assert changed.fingerprint() != pde.fingerprint()

    raw = spec.to_dict()
    raw["unexpected"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        CustomPDESpec.from_mapping(raw)


def test_custom_pde_exact_solution_satisfies_the_equation_and_terminal_contract():
    spec = CustomPDESpec()
    pde, oracle = build_custom_problem(
        spec,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    x = torch.randn(5, spec.d, dtype=torch.float64, requires_grad=True)
    t = torch.linspace(0.0, spec.T, 5, dtype=torch.float64)
    value = oracle.exact_u(t, x)
    hessian = oracle.exact_hessian_u(t, x)
    trace = torch.diagonal(hessian, dim1=-2, dim2=-1).sum(dim=-1)
    nonlinearity = pde.nonlinearity(
        t,
        x,
        value,
        DerivativeBundle(
            y=value,
            grad_x=None,
            d1_delta=None,
            d2_delta=None,
            diag_hessian=None,
            trace=trace,
        ),
    )
    dt = torch.cos(pde._phase(t, x, detach=False))
    torch.testing.assert_close(
        dt + 0.5 * trace + nonlinearity,
        torch.zeros_like(value),
    )

    terminal = pde.terminal(x)
    gradient = torch.autograd.grad(terminal.sum(), x)[0]
    torch.testing.assert_close(terminal, oracle.exact_u(spec.T, x))
    torch.testing.assert_close(gradient, pde.terminal_grad(x))


def test_custom_pde_solve_and_plot_scripts(tmp_path):
    run_dir = tmp_path / "run"
    assert (
        solve_main(
            [
                "--output",
                str(run_dir),
                "--grid-steps",
                "2",
                "--train-steps",
                "1",
                "--global-batch-size",
                "2",
                "--device-batch-size",
                "1",
                "--validation-paths",
                "2",
                "--validation-device-batch-size",
                "1",
                "--validation-frequency",
                "1",
                "--checkpoint-frequency",
                "1",
                "--hidden-layers",
                "1",
                "--width",
                "4",
            ]
        )
        == 0
    )
    for name in (
        "final_checkpoint.pt",
        "final_metrics.json",
        "history.jsonl",
        "problem.json",
        "problem_spec.json",
    ):
        assert (run_dir / name).is_file()

    diagnostics = plot_diagnostics(run_dir, formats=("png",))
    assert diagnostics["problem_id"] == "custom_pde"
    assert diagnostics["train_record_count"] == 1
    assert "val/RelRMSE_u" in diagnostics["relative_error_fields"]
    for name in diagnostics["generated_files"]:
        assert (run_dir / "figures" / name).is_file()

    slice_manifest = plot_solution_slice(
        run_dir,
        points=11,
        formats=("png",),
    )
    assert slice_manifest["problem_fingerprint"] == diagnostics["problem_fingerprint"]
    assert slice_manifest["slice"]["times"] == [0.0, 0.5, 1.0]
    csv_path = run_dir / "figures" / "solution_slice.csv"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 33
    assert json.loads(
        (run_dir / "figures" / "solution_slice_manifest.json").read_text()
    )["input_sha256"]["checkpoint"]

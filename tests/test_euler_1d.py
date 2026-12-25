import numpy as np
import pytest

from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D
from slp_solver.exact_riemann import exact_riemann_euler


def compute_total_energy_1d(
    rho: np.ndarray, e: np.ndarray, u: np.ndarray, dx: float
) -> float:
    """
    Compute discrete total energy matching LPS_Explicit_E_NEW::presolv():
      E_tot = sum_cell(dx * rho * (e + 0.25 * (u_L^2 + u_R^2)))
    """
    ecin_cell = 0.25 * (u[:-1] ** 2 + u[1:] ** 2)
    return float(np.sum(rho * (e + ecin_cell) * dx))


# =============================================================================
# 1. FUNDAMENTAL CONSERVATION & EQUILIBRIUM TESTS
# =============================================================================


def test_discrete_conservation_periodic():
    """
    Verify exact conservation of total mass (machine precision) and bounded
    total energy conservation across a periodic shock-tube cycle.
    """
    nx = 200
    mesh = StaggeredMesh1D(nx=nx, xmin=0.0, xmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.4, bc_type="periodic")

    rho = np.where((mesh.x_cell > 0.25) & (mesh.x_cell < 0.75), 1.0, 0.125)
    p = np.where((mesh.x_cell > 0.25) & (mesh.x_cell < 0.75), 1.0, 0.1)
    u = np.zeros(nx + 1)
    e = eos.internal_energy(rho, p)

    mass_init = float(np.sum(rho * mesh.dx))
    etot_init = compute_total_energy_1d(rho, e, u, mesh.dx)

    rho, e, u, n_steps = solver.run(rho, e, u, t_end=0.1)
    assert n_steps > 0

    mass_final = float(np.sum(rho * mesh.dx))
    etot_final = compute_total_energy_1d(rho, e, u, mesh.dx)

    # Exact discrete mass conservation
    assert np.isclose(mass_final, mass_init, rtol=1e-13, atol=1e-13)
    # Discrete total energy preserved within < 0.7% across entropy/energy switching
    assert np.isclose(etot_final, etot_init, rtol=1e-2)


def test_isolated_contact_discontinuity_equilibrium():
    """
    Verify exact preservation of uniform (p, u) across a moving contact
    discontinuity over one full periodic cycle (t = 1.0).
    """
    nx = 200
    mesh = StaggeredMesh1D(nx=nx, xmin=0.0, xmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.45, bc_type="periodic")

    rho = np.where((mesh.x_cell > 0.25) & (mesh.x_cell < 0.75), 1.0, 0.125)
    p = np.ones(nx)
    u = np.ones(nx + 1)
    e = eos.internal_energy(rho, p)

    rho, e, u, _ = solver.run(rho, e, u, t_end=1.0)
    p_num = eos.pressure(rho, e)

    assert np.max(np.abs(p_num - 1.0)) < 1e-13
    assert np.max(np.abs(u - 1.0)) < 1e-13
    assert np.all(rho > 0.0)


def test_stationary_uniform_flow():
    """Verify exact stationarity of a uniform fluid at rest."""
    nx = 100
    mesh = StaggeredMesh1D(nx=nx, xmin=0.0, xmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.45, bc_type="neumann")

    rho = np.full(nx, 1.2)
    p = np.full(nx, 2.5)
    u = np.zeros(nx + 1)
    e = eos.internal_energy(rho, p)

    rho, e, u, _ = solver.run(rho, e, u, t_end=0.2)
    p_num = eos.pressure(rho, e)

    assert np.max(np.abs(rho - 1.2)) < 1e-14
    assert np.max(np.abs(p_num - 2.5)) < 1e-14
    assert np.max(np.abs(u)) < 1e-14


# =============================================================================
# 2. 1D RIEMANN BENCHMARK SUITE (SOD, LAX, AND TORO 1-7)
# =============================================================================

RIEMANN_CASES = [
    pytest.param(
        "Sod",
        (0.0, 1.0),
        0.5,
        0.2,
        0.45,
        (1.0, 0.0, 1.0),
        (0.125, 0.0, 0.1),
        0.025,
        0.025,
        id="sod",
    ),
    pytest.param(
        "Lax",
        (-0.5, 0.5),
        0.0,
        0.14,
        0.45,
        (0.445, 0.698, 3.528),
        (0.5, 0.0, 0.571),
        0.055,
        0.035,
        id="lax",
    ),
    pytest.param(
        "Toro1",
        (0.0, 1.0),
        0.3,
        0.2,
        0.45,
        (1.0, 0.75, 1.0),
        (0.125, 0.0, 0.1),
        0.030,
        0.025,
        id="toro1_modified_sod",
    ),
    pytest.param(
        "Toro2",
        (0.0, 1.0),
        0.5,
        0.15,
        0.1,
        (1.0, -2.0, 0.4),
        (1.0, 2.0, 0.4),
        0.06,
        0.065,
        id="toro2_123_double_rarefaction",
    ),
    pytest.param(
        "Toro3",
        (0.0, 1.0),
        0.5,
        0.012,
        0.1,
        (1.0, 0.0, 1000.0),
        (1.0, 0.0, 0.01),
        0.160,
        0.045,
        id="toro3_blast_wave",
    ),
    pytest.param(
        "Toro4",
        (0.0, 1.0),
        0.4,
        0.035,
        0.1,
        (5.99924, 19.5975, 460.894),
        (5.99242, -6.19633, 46.095),
        0.270,
        0.260,
        id="toro4_two_strong_shocks",
    ),
    pytest.param(
        "Toro5",
        (0.0, 1.0),
        0.8,
        0.012,
        0.1,
        (1.0, -19.5975, 1000.0),
        (1.0, -19.59745, 0.01),
        0.310,
        0.050,
        id="toro5_stationary_contact_shock",
    ),
    pytest.param(
        "Toro6",
        (0.0, 1.0),
        0.5,
        2.0,
        0.45,
        (1.4, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        1e-13,
        1e-13,
        id="toro6_stationary_contact",
    ),
    pytest.param(
        "Toro7",
        (0.0, 1.0),
        0.5,
        2.0,
        0.45,
        (1.4, 0.1, 1.0),
        (1.0, 0.1, 1.0),
        0.030,
        1e-13,
        id="toro7_slow_contact",
    ),
]


@pytest.mark.parametrize(
    "name,domain,x0,tmax,cfl,wl,wr,tol_rho,tol_p",
    RIEMANN_CASES,
)
def test_1d_riemann_benchmarks(
    name: str,
    domain: tuple[float, float],
    x0: float,
    tmax: float,
    cfl: float,
    wl: tuple[float, float, float],
    wr: tuple[float, float, float],
    tol_rho: float,
    tol_p: float,
):
    """
    Validate positivity, absence of NaNs, and L1 accuracy against the exact
    Riemann solver across all 9 1D Euler benchmark problems.
    """
    nx = 500
    gamma = 1.4
    xmin, xmax = domain
    rho_l, u_l, p_l = wl
    rho_r, u_r, p_r = wr

    mesh = StaggeredMesh1D(nx=nx, xmin=xmin, xmax=xmax)
    eos = IdealGasEOS(gamma=gamma)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=cfl, bc_type="neumann")

    rho = np.where(mesh.x_cell < x0, rho_l, rho_r)
    p = np.where(mesh.x_cell < x0, p_l, p_r)
    u = np.where(mesh.x_face < x0, u_l, u_r)
    e = eos.internal_energy(rho, p)

    rho, e, u, n_steps = solver.run(rho, e, u, t_end=tmax)
    p_num = eos.pressure(rho, e)

    # Positivity and finiteness checks
    assert n_steps > 0
    assert np.all(np.isfinite(rho))
    assert np.all(np.isfinite(e))
    assert np.all(np.isfinite(u))
    assert np.all(rho > 0.0), f"{name}: negative density encountered"
    assert np.all(e > 0.0), f"{name}: negative internal energy encountered"
    assert np.all(p_num > 0.0), f"{name}: negative pressure encountered"

    # Compare against exact analytical Riemann solution
    rho_ex, _, p_ex = exact_riemann_euler(
        mesh.x_cell, tmax, x0, rho_l, u_l, p_l, rho_r, u_r, p_r, gamma=gamma
    )

    rel_l1_rho = float(np.mean(np.abs(rho - rho_ex)) / np.mean(np.abs(rho_ex)))
    rel_l1_p = float(np.mean(np.abs(p_num - p_ex)) / np.mean(np.abs(p_ex)))

    assert rel_l1_rho < tol_rho, f"{name}: rho L1 error {rel_l1_rho:.3e} >= {tol_rho:.3e}"
    assert rel_l1_p < tol_p, f"{name}: p L1 error {rel_l1_p:.3e} >= {tol_p:.3e}"

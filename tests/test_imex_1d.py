import numpy as np
from slp_solver import (
    StaggeredMesh1D,
    IdealGasEOS,
    StaggeredEulerSolver1D,
    StaggeredEulerIMEXSolver1D,
)

def test_imex_1d_low_mach_cfl_independence_and_conservation():
    """
    At Mach = 1e-3 (c ~ 1000, u = 1.0), the IMEX 1D solver must remain stable
    with a material CFL time step (~1000x larger than the acoustic CFL) while
    preserving total mass and total energy to machine precision.
    """
    nx = 200
    mach = 1e-3
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh1D(nx=nx, xmin=0.0, xmax=1.0)

    p0 = 1.0 / (gamma * mach * mach)
    rho = np.where((mesh.x_cell > 0.25) & (mesh.x_cell < 0.75), 2.0, 1.0)
    p = np.full(nx, p0)
    u = np.ones(nx + 1)
    e = eos.internal_energy(rho, p)

    sol_exp = StaggeredEulerSolver1D(mesh, eos, cfl=0.45, bc_type="periodic")
    sol_imex = StaggeredEulerIMEXSolver1D(mesh, eos, cfl=0.45, bc_type="periodic")

    dt_exp = sol_exp.compute_dt(rho, e, u)
    dt_imex = sol_imex.compute_dt(rho, e, u)
    assert dt_imex / dt_exp > 500.0  # Acoustic CFL ~ 1000x smaller

    mass_init = float(np.sum(rho * mesh.dx))
    ecin_init = 0.25 * (u[:-1] ** 2 + u[1:] ** 2)
    etot_init = float(np.sum(rho * (e + ecin_init) * mesh.dx))

    rho, e, u, n_steps = sol_imex.run(rho, e, u, t_end=0.2)
    assert n_steps <= 100  # Explicit would require > 80,000 steps!

    mass_final = float(np.sum(rho * mesh.dx))
    ecin_final = 0.25 * (u[:-1] ** 2 + u[1:] ** 2)
    etot_final = float(np.sum(rho * (e + ecin_final) * mesh.dx))

    assert abs(mass_final - mass_init) < 1e-13
    assert abs(etot_final - etot_init) / etot_init < 1e-13
    assert np.max(np.abs(u - 1.0)) < 1e-9
    assert np.max(np.abs(eos.pressure(rho, e) - p0)) / p0 < 1e-9

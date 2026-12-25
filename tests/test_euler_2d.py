import numpy as np
import pytest

from slp_solver import (
    StaggeredMesh1D,
    StaggeredMesh2D,
    IdealGasEOS,
    StaggeredEulerSolver1D,
    StaggeredEulerSolver2D,
)

def test_2d_stationary_uniform_flow():
    """Verify exact stationarity of a 2D uniform fluid at rest."""
    nx, ny = 32, 24
    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=0.45, bc_type="neumann")

    rho = np.full((ny, nx), 1.5)
    p = np.full((ny, nx), 2.0)
    ux = np.zeros((ny, nx + 1))
    uy = np.zeros((ny + 1, nx))
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, _ = solver.run(rho, e, ux, uy, t_end=0.1)
    p_num = eos.pressure(rho, e)

    assert np.max(np.abs(rho - 1.5)) < 1e-14
    assert np.max(np.abs(p_num - 2.0)) < 1e-14
    assert np.max(np.abs(ux)) < 1e-14
    assert np.max(np.abs(uy)) < 1e-14

def test_2d_isolated_contact_discontinuity():
    """Verify exact preservation of uniform (p, u) across a 2D moving contact."""
    nx, ny = 40, 20
    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=0.45, bc_type="periodic")

    rho = np.where((mesh.X_cell > 0.25) & (mesh.X_cell < 0.75), 1.0, 0.25)
    p = np.ones((ny, nx))
    ux = np.full((ny, nx + 1), 1.0)
    uy = np.full((ny + 1, nx), -0.5)
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, _ = solver.run(rho, e, ux, uy, t_end=0.25)
    p_num = eos.pressure(rho, e)

    assert np.max(np.abs(p_num - 1.0)) < 1e-13
    assert np.max(np.abs(ux - 1.0)) < 1e-13
    assert np.max(np.abs(uy + 0.5)) < 1e-13

def test_2d_reduces_to_1d_sod_along_x_and_y():
    """
    Verify dimensional consistency: a 2D Sod shock tube aligned along X or Y
    integrated with the same time step dt matches the 1D Sod solver to machine precision.
    """
    n = 80
    dt = 2.0e-4
    n_steps = 50
    eos = IdealGasEOS(gamma=1.4)

    # 1D Reference
    mesh1d = StaggeredMesh1D(nx=n, xmin=0.0, xmax=1.0)
    sol1d = StaggeredEulerSolver1D(mesh1d, eos, cfl=0.4, bc_type="neumann")
    rho_1d = np.where(mesh1d.x_cell < 0.5, 1.0, 0.125)
    p_1d = np.where(mesh1d.x_cell < 0.5, 1.0, 0.1)
    u_1d = np.zeros(n + 1)
    e_1d = eos.internal_energy(rho_1d, p_1d)
    for _ in range(n_steps):
        sol1d.step(rho_1d, e_1d, u_1d, dt=dt)

    # 2D along X
    mesh2d_x = StaggeredMesh2D(nx=n, ny=6, xmin=0.0, xmax=1.0, ymin=0.0, ymax=0.1)
    sol2d_x = StaggeredEulerSolver2D(mesh2d_x, eos, cfl=0.4, bc_type="neumann")
    rho_2dx = np.where(mesh2d_x.X_cell < 0.5, 1.0, 0.125)
    p_2dx = np.where(mesh2d_x.X_cell < 0.5, 1.0, 0.1)
    ux_2dx = np.zeros((6, n + 1))
    uy_2dx = np.zeros((7, n))
    e_2dx = eos.internal_energy(rho_2dx, p_2dx)
    for _ in range(n_steps):
        sol2d_x.step(rho_2dx, e_2dx, ux_2dx, uy_2dx, dt=dt)

    assert np.max(np.abs(rho_2dx[0, :] - rho_1d)) < 1e-14
    assert np.max(np.abs(e_2dx[0, :] - e_1d)) < 1e-14
    assert np.max(np.abs(ux_2dx[0, :] - u_1d)) < 1e-14
    assert np.max(np.abs(uy_2dx)) < 1e-15

    # 2D along Y
    mesh2d_y = StaggeredMesh2D(nx=6, ny=n, xmin=0.0, xmax=0.1, ymin=0.0, ymax=1.0)
    sol2d_y = StaggeredEulerSolver2D(mesh2d_y, eos, cfl=0.4, bc_type="neumann")
    rho_2dy = np.where(mesh2d_y.Y_cell < 0.5, 1.0, 0.125)
    p_2dy = np.where(mesh2d_y.Y_cell < 0.5, 1.0, 0.1)
    ux_2dy = np.zeros((n, 7))
    uy_2dy = np.zeros((n + 1, 6))
    e_2dy = eos.internal_energy(rho_2dy, p_2dy)
    for _ in range(n_steps):
        sol2d_y.step(rho_2dy, e_2dy, ux_2dy, uy_2dy, dt=dt)

    assert np.max(np.abs(rho_2dy[:, 0] - rho_1d)) < 1e-14
    assert np.max(np.abs(e_2dy[:, 0] - e_1d)) < 1e-14
    assert np.max(np.abs(uy_2dy[:, 0] - u_1d)) < 1e-14
    assert np.max(np.abs(ux_2dy)) < 1e-15


def test_2d_riemann_case12_positivity_and_symmetry():
    """
    Verify positivity, finiteness, and diagonal symmetry on 2D Riemann Case 12.
    """
    nx, ny = 60, 60
    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=0.2, bc_type="neumann")

    left_c = mesh.X_cell < 0.5
    bottom_c = mesh.Y_cell < 0.5
    rho = np.where(left_c, np.where(bottom_c, 0.8, 1.0), np.where(bottom_c, 1.0, 0.5313))
    p = np.where(left_c, np.where(bottom_c, 1.0, 1.0), np.where(bottom_c, 1.0, 0.4))
    e = eos.internal_energy(rho, p)

    ux = np.where((mesh.X_fx < 0.5) & (mesh.Y_fx >= 0.5), 0.7276, 0.0)
    uy = np.where((mesh.X_fy >= 0.5) & (mesh.Y_fy < 0.5), 0.7276, 0.0)

    mass_init = float(np.sum(rho * mesh.dy[:, None] * mesh.dx[None, :]))
    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=0.1)

    assert n_steps > 0
    assert np.all(np.isfinite(rho)) and np.all(rho > 0.0)
    assert np.all(np.isfinite(e)) and np.all(e > 0.0)
    # Case 12 is symmetric with respect to the diagonal y = x
    assert np.max(np.abs(rho - rho.T)) < 1e-12

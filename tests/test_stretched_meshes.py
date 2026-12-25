import numpy as np
from slp_solver import (
    StaggeredMesh1D,
    StaggeredMesh2D,
    IdealGasEOS,
    StaggeredEulerSolver1D,
    StaggeredEulerSolver2D,
)

def test_1d_stretched_uniform_and_sod():
    mesh = StaggeredMesh1D.from_stretched(nx=300, xmin=0.0, xmax=1.0, beta=3.5, center=0.5)
    assert np.max(mesh.dx) / np.min(mesh.dx) > 2.5

    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.45, bc_type="neumann")

    rho_u = np.full(mesh.nx, 1.5)
    p_u = np.full(mesh.nx, 2.0)
    u_u = np.zeros(mesh.nx + 1)
    e_u = eos.internal_energy(rho_u, p_u)
    rho_u, e_u, u_u, _ = solver.run(rho_u, e_u, u_u, t_end=0.1)
    assert np.max(np.abs(rho_u - 1.5)) < 1e-14
    assert np.max(np.abs(eos.pressure(rho_u, e_u) - 2.0)) < 1e-14
    assert np.max(np.abs(u_u)) < 1e-14

    rho = np.where(mesh.x_cell < 0.5, 1.0, 0.125)
    p = np.where(mesh.x_cell < 0.5, 1.0, 0.1)
    u = np.zeros(mesh.nx + 1)
    e = eos.internal_energy(rho, p)
    mass_init = float(np.sum(rho * mesh.dx))

    rho, e, u, n_steps = solver.run(rho, e, u, t_end=0.2)
    mass_final = float(np.sum(rho * mesh.dx))
    assert n_steps > 0
    assert np.all(rho > 0.0) and np.all(e > 0.0)
    assert abs(mass_final - mass_init) < 1e-13

def test_2d_stretched_uniform_and_contact():
    m1x = StaggeredMesh1D.from_stretched(nx=40, xmin=0.0, xmax=1.0, beta=2.0, center=0.5)
    m1y = StaggeredMesh1D.from_stretched(nx=35, xmin=0.0, xmax=1.0, beta=1.8, center=0.4)
    mesh = StaggeredMesh2D(x_face=m1x.x_face, y_face=m1y.x_face)

    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=0.45, bc_type="neumann")

    in_box = (mesh.X_cell > 0.3) & (mesh.X_cell < 0.7) & (mesh.Y_cell > 0.3) & (mesh.Y_cell < 0.7)
    rho = np.where(in_box, 2.5, 0.5)
    p = np.ones((mesh.ny, mesh.nx))
    ux = np.zeros((mesh.ny, mesh.nx + 1))
    uy = np.zeros((mesh.ny + 1, mesh.nx))
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=0.1)
    p_num = eos.pressure(rho, e)

    assert n_steps > 0
    assert np.max(np.abs(p_num - 1.0)) < 1e-14
    assert np.max(np.abs(ux)) < 1e-14
    assert np.max(np.abs(uy)) < 1e-14

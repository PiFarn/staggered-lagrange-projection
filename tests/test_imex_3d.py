import numpy as np
from slp_solver import (
    StaggeredMesh3D,
    IdealGasEOS,
    StaggeredEulerSolver3D,
    StaggeredEulerIMEXSolver3D,
)

def test_imex_3d_taylor_green_low_mach_cfl_independence():
    n = 16
    L = 2.0 * np.pi
    mach = 1e-3
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh3D(nx=n, ny=n, nz=n, xmin=0.0, xmax=L, ymin=0.0, ymax=L, zmin=0.0, zmax=L)

    Zf_x, Yf_x, Xf_x = np.meshgrid(mesh.z_cell, mesh.y_cell, mesh.x_face, indexing="ij")
    Zf_y, Yf_y, Xf_y = np.meshgrid(mesh.z_cell, mesh.y_face, mesh.x_cell, indexing="ij")

    ux = np.sin(Xf_x) * np.cos(Yf_x) * np.cos(Zf_x)
    uy = -np.cos(Xf_y) * np.sin(Yf_y) * np.cos(Zf_y)
    uz = np.zeros((n + 1, n, n))

    p0 = 1.0 / (gamma * mach * mach)
    p = p0 + (1.0 / 16.0) * (np.cos(2.0 * mesh.X_cell) + np.cos(2.0 * mesh.Y_cell)) * (
        np.cos(2.0 * mesh.Z_cell) + 2.0
    )
    rho = np.ones((n, n, n))
    e = eos.internal_energy(rho, p)

    sol_exp = StaggeredEulerSolver3D(mesh, eos, cfl=0.45, bc_type="periodic")
    sol_imex = StaggeredEulerIMEXSolver3D(mesh, eos, cfl=0.45, bc_type="periodic")

    dt_exp = sol_exp.compute_dt(rho, e, ux, uy, uz)
    dt_imex = sol_imex.compute_dt(rho, e, ux, uy, uz)
    assert dt_imex / dt_exp > 300.0

    vol = mesh.dz[:, None, None] * mesh.dy[None, :, None] * mesh.dx[None, None, :]
    mass_init = float(np.sum(rho * vol))

    rho, e, ux, uy, uz, n_steps = sol_imex.run(rho, e, ux, uy, uz, t_end=0.5)
    assert n_steps <= 15
    assert np.all(rho > 0.0) and np.all(e > 0.0)
    assert abs(float(np.sum(rho * vol)) - mass_init) < 1e-13

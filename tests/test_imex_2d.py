import numpy as np
from slp_solver import (
    StaggeredMesh2D,
    IdealGasEOS,
    StaggeredEulerSolver2D,
    StaggeredEulerIMEXSolver2D,
)

def test_imex_2d_gresho_vortex_mach_1e_3():
    nx = ny = 48
    mach = 1e-3
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)

    p0 = 1.0 / (gamma * mach * mach)
    def u_theta(r):
        return np.where(r < 0.2, 5.0 * r, np.where(r < 0.4, 2.0 - 5.0 * r, 0.0))

    dx_fx, dy_fx = mesh.X_fx - 0.5, mesh.Y_fx - 0.5
    r_fx = np.hypot(dx_fx, dy_fx)
    ux = np.where(r_fx > 1e-14, -u_theta(r_fx) * dy_fx / np.maximum(r_fx, 1e-14), 0.0)

    dx_fy, dy_fy = mesh.X_fy - 0.5, mesh.Y_fy - 0.5
    r_fy = np.hypot(dx_fy, dy_fy)
    uy = np.where(r_fy > 1e-14, u_theta(r_fy) * dx_fy / np.maximum(r_fy, 1e-14), 0.0)

    r_c = np.hypot(mesh.X_cell - 0.5, mesh.Y_cell - 0.5)
    p = np.where(
        r_c < 0.2,
        p0 + 12.5 * r_c ** 2,
        np.where(
            r_c < 0.4,
            p0 + 12.5 * r_c ** 2 + 4.0 * (1.0 - 5.0 * r_c + np.log(5.0 * r_c)),
            p0 + 4.0 * np.log(2.0) - 2.0,
        ),
    )
    rho = np.ones((ny, nx))
    e = eos.internal_energy(rho, p)

    sol_exp = StaggeredEulerSolver2D(mesh, eos, cfl=0.45, bc_type="periodic")
    sol_imex = StaggeredEulerIMEXSolver2D(mesh, eos, cfl=0.45, bc_type="periodic")

    dt_exp = sol_exp.compute_dt(rho, e, ux, uy)
    dt_imex = sol_imex.compute_dt(rho, e, ux, uy)
    assert dt_imex / dt_exp > 300.0

    vol = mesh.dy[:, None] * mesh.dx[None, :]
    mass_init = float(np.sum(rho * vol))

    rho, e, ux, uy, n_steps = sol_imex.run(rho, e, ux, uy, t_end=0.25)
    assert n_steps <= 40
    assert np.all(rho > 0.0) and np.all(e > 0.0)
    assert abs(float(np.sum(rho * vol)) - mass_init) < 1e-13

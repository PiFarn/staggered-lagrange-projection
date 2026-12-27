import numpy as np
from slp_solver import StaggeredMesh2D, IdealGasEOS, StaggeredEulerIMEXSolver2D


def _total_staggered_energy_2d(mesh, rho, e, ux, uy):
    """Exact discrete total energy from Eq. (77): internal + dual kinetic energy."""
    vol = mesh.dy[:, None] * mesh.dx[None, :]
    e_int_tot = float(np.sum(vol * rho * e))

    # Dual x-faces (periodic: indices 0..nx-1)
    dxf = 0.5 * (np.roll(mesh.dx, 1) + mesh.dx)
    rho_fx = (0.5 * np.roll(mesh.dx, 1)[None, :] * np.roll(rho, 1, axis=1) + 0.5 * mesh.dx[None, :] * rho) / dxf[None, :]
    vol_fx = mesh.dy[:, None] * dxf[None, :]
    e_kin_x = float(np.sum(vol_fx * rho_fx * 0.5 * (ux[:, :-1] ** 2)))

    # Dual y-faces (periodic: indices 0..ny-1)
    dyf = 0.5 * (np.roll(mesh.dy, 1) + mesh.dy)
    rho_fy = (0.5 * np.roll(mesh.dy, 1)[:, None] * np.roll(rho, 1, axis=0) + 0.5 * mesh.dy[:, None] * rho) / dyf[:, None]
    vol_fy = dyf[:, None] * mesh.dx[None, :]
    e_kin_y = float(np.sum(vol_fy * rho_fy * 0.5 * (uy[:-1, :] ** 2)))

    return e_int_tot + e_kin_x + e_kin_y


def test_imex_2d_exact_total_energy_conservation():
    """Verify Theorem 5.2 (Eq. 77): exact conservation of total energy on stretched meshes."""
    nx, ny = 32, 32
    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
    x_faces = np.linspace(0.0, 1.0, nx + 1) + 0.02 * np.sin(2.0 * np.pi * np.linspace(0.0, 1.0, nx + 1))
    y_faces = np.linspace(0.0, 1.0, ny + 1) + 0.02 * np.sin(2.0 * np.pi * np.linspace(0.0, 1.0, ny + 1))
    mesh.dx = np.diff(x_faces)
    mesh.dy = np.diff(y_faces)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerIMEXSolver2D(mesh, eos, cfl=0.45, bc_type="periodic")

    r2 = (mesh.X_cell - 0.5) ** 2 + (mesh.Y_cell - 0.5) ** 2
    rho = np.where(r2 < 0.04, 2.0, 0.25)
    p = np.where(r2 < 0.04, 10.0, 0.1)
    ux = 0.3 * np.sin(2.0 * np.pi * mesh.Y_fx)
    uy = -0.2 * np.cos(2.0 * np.pi * mesh.X_fy)
    e = eos.internal_energy(rho, p)

    etot_init = _total_staggered_energy_2d(mesh, rho, e, ux, uy)
    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=0.08)
    etot_final = _total_staggered_energy_2d(mesh, rho, e, ux, uy)

    assert n_steps > 0
    assert np.all(rho > 0.0) and np.all(e > 0.0)
    assert abs(etot_final - etot_init) / etot_init < 1e-12


def test_imex_2d_constant_pressure_velocity_preservation():
    """Verify Section 8 (Eqs. 104-111): exact preservation of uniform (p, u) across density jumps."""
    nx, ny = 32, 32
    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    solver = StaggeredEulerIMEXSolver2D(mesh, eos, cfl=0.45, bc_type="periodic")

    p_bar = 2.5
    u_bar, v_bar = 1.2, -0.8
    r2 = (mesh.X_cell - 0.5) ** 2 + (mesh.Y_cell - 0.5) ** 2
    rho = np.where(r2 < 0.06, 10.0, 0.1)
    p = np.full((ny, nx), p_bar)
    e = eos.internal_energy(rho, p)
    ux = np.full((ny, nx + 1), u_bar)
    uy = np.full((ny + 1, nx), v_bar)

    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=0.2)
    p_final = eos.pressure(rho, e)

    assert n_steps > 0
    assert np.max(np.abs(p_final - p_bar)) < 1e-12
    assert np.max(np.abs(ux - u_bar)) < 1e-12
    assert np.max(np.abs(uy - v_bar)) < 1e-12

def test_imex_cr_2d_low_mach_vortex_and_conservation():
    """Verify IMEX CR-2D solver on triangular mesh: large dt speedup, positivity, and conservation."""
    from slp_solver import TriangularMesh2D, StaggeredEulerSolverCR2D, StaggeredEulerIMEXSolverCR2D

    mesh = TriangularMesh2D.from_rectangle(nx=16, ny=16, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0, jitter=0.2)
    gamma = 1.4
    mach = 1e-3
    eos = IdealGasEOS(gamma=gamma)
    p0 = 1.0 / (gamma * mach * mach)

    xe, ye = mesh.edge_mid[:, 0] - 0.5, mesh.edge_mid[:, 1] - 0.5
    r_e = np.hypot(xe, ye)
    u_th = np.where(r_e < 0.2, 5.0 * r_e, np.where(r_e < 0.4, 2.0 - 5.0 * r_e, 0.0))
    ux = np.where(r_e > 1e-14, -u_th * ye / np.maximum(r_e, 1e-14), 0.0)
    uy = np.where(r_e > 1e-14, u_th * xe / np.maximum(r_e, 1e-14), 0.0)

    r_c = np.hypot(mesh.cell_center[:, 0] - 0.5, mesh.cell_center[:, 1] - 0.5)
    p = np.where(
        r_c < 0.2,
        p0 + 12.5 * r_c ** 2,
        np.where(
            r_c < 0.4,
            p0 + 12.5 * r_c ** 2 + 4.0 * (1.0 - 5.0 * r_c + np.log(5.0 * r_c)),
            p0 + 4.0 * np.log(2.0) - 2.0,
        ),
    )
    rho = np.ones(mesh.n_cells)
    e = eos.internal_energy(rho, p)

    sol_exp = StaggeredEulerSolverCR2D(mesh, eos, cfl=0.45)
    sol_imex = StaggeredEulerIMEXSolverCR2D(mesh, eos, cfl=0.45)

    assert sol_imex.compute_dt(rho, e, ux, uy) / sol_exp.compute_dt(rho, e, ux, uy) > 100.0
    mass_init = float(np.sum(rho * mesh.cell_area))
    rho, e, ux, uy, n_steps = sol_imex.run(rho, e, ux, uy, t_end=0.1)

    assert n_steps <= 25
    assert np.all(rho > 0.0) and np.all(e > 0.0)
    assert abs(float(np.sum(rho * mesh.cell_area)) - mass_init) < 1e-12

def test_imex_cr_3d_low_mach_and_conservation():
    """Verify IMEX CR-3D solver on unstructured tetrahedral mesh: CFL independence and conservation."""
    from slp_solver import TetrahedralMesh3D, StaggeredEulerSolverCR3D, StaggeredEulerIMEXSolverCR3D

    mesh = TetrahedralMesh3D.from_box(nx=6, ny=6, nz=6, jitter=0.15)
    gamma = 1.4
    mach = 1e-3
    eos = IdealGasEOS(gamma=gamma)
    p0 = 1.0 / (gamma * mach * mach)

    xf, yf, zf = mesh.face_centers[:, 0], mesh.face_centers[:, 1], mesh.face_centers[:, 2]
    ux = np.sin(np.pi * xf) * np.cos(np.pi * yf) * np.cos(np.pi * zf)
    uy = -np.cos(np.pi * xf) * np.sin(np.pi * yf) * np.cos(np.pi * zf)
    uz = np.zeros(mesh.n_faces)

    xc, yc, zc = mesh.cell_centers[:, 0], mesh.cell_centers[:, 1], mesh.cell_centers[:, 2]
    rho = np.ones(mesh.n_cells)
    p = p0 + 0.1 * (np.cos(2.0 * np.pi * xc) + np.cos(2.0 * np.pi * yc))
    e = eos.internal_energy(rho, p)

    sol_exp = StaggeredEulerSolverCR3D(mesh, eos, cfl=0.4)
    sol_imex = StaggeredEulerIMEXSolverCR3D(mesh, eos, cfl=0.4)

    assert sol_imex.compute_dt(rho, e, ux, uy, uz) / sol_exp.compute_dt(rho, e, ux, uy, uz) > 100.0
    mass_init = float(np.sum(rho * mesh.cell_volume))
    rho, e, ux, uy, uz, n_steps = sol_imex.run(rho, e, ux, uy, uz, t_end=0.05)

    assert n_steps <= 15
    assert np.all(rho > 0.0) and np.all(e > 0.0)
    assert abs(float(np.sum(rho * mesh.cell_volume)) - mass_init) < 1e-12

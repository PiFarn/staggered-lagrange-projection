import numpy as np
from slp_solver import IdealGasEOS, TriangularMesh2D, StaggeredEulerSolverCR2D


def test_cr2d_stationary_uniform_flow_irregular_mesh():
    """
    Verify exact preservation of a stationary uniform state on an unstructured
    Delaunay triangular mesh with strong random vertex jitter (jitter=0.35).
    """
    mesh = TriangularMesh2D.from_rectangle(nx=20, ny=20, jitter=0.35, seed=123)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolverCR2D(mesh, eos, cfl=0.45)

    rho = np.full(mesh.n_cells, 1.25)
    p = np.full(mesh.n_cells, 1.0)
    ux = np.zeros(mesh.n_edges)
    uy = np.zeros(mesh.n_edges)
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=0.1)
    p_num = eos.pressure(rho, e)

    assert n_steps > 0
    assert np.max(np.abs(rho - 1.25)) < 1e-14
    assert np.max(np.abs(p_num - 1.0)) < 1e-14
    assert np.max(np.abs(ux)) < 1e-14
    assert np.max(np.abs(uy)) < 1e-14


def test_cr2d_isolated_moving_contact_irregular_mesh():
    """
    Verify exact preservation of uniform pressure and velocity across an
    oblique moving contact discontinuity on a distorted triangular mesh.
    """
    mesh = TriangularMesh2D.from_rectangle(nx=24, ny=24, jitter=0.30, seed=7)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolverCR2D(mesh, eos, cfl=0.4)

    xc, yc = mesh.cell_center[:, 0], mesh.cell_center[:, 1]
    rho = np.where((xc > 0.25) & (xc < 0.65) & (yc > 0.25) & (yc < 0.65), 2.0, 0.5)
    p = np.ones(mesh.n_cells)
    ux = np.full(mesh.n_edges, 0.4)
    uy = np.full(mesh.n_edges, -0.3)
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=0.05)
    p_num = eos.pressure(rho, e)

    assert n_steps > 0
    assert np.max(np.abs(p_num - 1.0)) < 1e-13
    assert np.max(np.abs(ux - 0.4)) < 1e-13
    assert np.max(np.abs(uy + 0.3)) < 1e-13


def test_cr2d_cylindrical_blast_positivity():
    """
    Verify positivity and finiteness of a strong cylindrical blast wave
    on an unstructured triangular mesh.
    """
    mesh = TriangularMesh2D.from_rectangle(
        nx=30, ny=30, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, jitter=0.25, seed=99
    )
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolverCR2D(mesh, eos, cfl=0.35)

    r = np.linalg.norm(mesh.cell_center, axis=1)
    rho = np.ones(mesh.n_cells)
    p = np.where(r < 0.2, 10.0, 0.1)
    ux = np.zeros(mesh.n_edges)
    uy = np.zeros(mesh.n_edges)
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=0.12)
    p_num = eos.pressure(rho, e)

    assert n_steps > 0
    assert np.all(np.isfinite(rho)) and np.all(rho > 0.0)
    assert np.all(np.isfinite(e)) and np.all(e > 0.0)
    assert np.all(np.isfinite(p_num)) and np.all(p_num > 0.0)

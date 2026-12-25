import numpy as np
from slp_solver import TetrahedralMesh3D, IdealGasEOS, StaggeredEulerSolverCR3D

def test_cr3d_uniform_and_spherical_blast():
    mesh = TetrahedralMesh3D.from_box(nx=6, ny=6, nz=6, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0, jitter=0.15)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolverCR3D(mesh, eos, cfl=0.35)

    # 1. Exact uniform flow preservation on distorted 3D tetrahedral mesh
    rho_u = np.full(mesh.n_cells, 1.4)
    p_u = np.full(mesh.n_cells, 2.5)
    ux_u = np.zeros(mesh.n_faces)
    uy_u = np.zeros(mesh.n_faces)
    uz_u = np.zeros(mesh.n_faces)
    e_u = eos.internal_energy(rho_u, p_u)
    rho_u, e_u, ux_u, uy_u, uz_u, _ = solver.run(rho_u, e_u, ux_u, uy_u, uz_u, t_end=0.05)
    assert np.max(np.abs(rho_u - 1.4)) < 1e-13
    assert np.max(np.abs(eos.pressure(rho_u, e_u) - 2.5)) < 1e-13

    # 2. 3D spherical blast positivity and strict mass conservation
    r = np.linalg.norm(mesh.cell_centers, axis=1)
    rho = np.ones(mesh.n_cells)
    p = np.where(r < 0.35, 10.0, 0.1)
    ux = np.zeros(mesh.n_faces)
    uy = np.zeros(mesh.n_faces)
    uz = np.zeros(mesh.n_faces)
    e = eos.internal_energy(rho, p)

    mass_init = float(np.sum(rho * mesh.cell_volume))
    rho, e, ux, uy, uz, n_steps = solver.run(rho, e, ux, uy, uz, t_end=0.05)
    mass_final = float(np.sum(rho * mesh.cell_volume))

    assert n_steps > 0
    assert np.all(rho > 0.0) and np.all(e > 0.0)
    assert abs(mass_final - mass_init) < 1e-13

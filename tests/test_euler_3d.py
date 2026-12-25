import numpy as np
from slp_solver import (
    StaggeredMesh1D,
    StaggeredMesh3D,
    IdealGasEOS,
    StaggeredEulerSolver1D,
    StaggeredEulerSolver3D,
)

def test_3d_stretched_uniform_and_contact():
    """
    Verify exact preservation of uniform flow and isolated 3D contact equilibrium
    on a non-uniform stretched 3D Cartesian mesh.
    """
    mx = StaggeredMesh1D.from_stretched(nx=16, xmin=0.0, xmax=1.0, beta=2.0, center=0.5)
    my = StaggeredMesh1D.from_stretched(nx=14, xmin=0.0, xmax=1.0, beta=1.8, center=0.4)
    mz = StaggeredMesh1D.from_stretched(nx=12, xmin=0.0, xmax=1.0, beta=1.5, center=0.6)
    mesh = StaggeredMesh3D(x_face=mx.x_face, y_face=my.x_face, z_face=mz.x_face)

    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver3D(mesh, eos, cfl=0.45, bc_type="neumann")

    in_box = (
        (mesh.X_cell > 0.3) & (mesh.X_cell < 0.7)
        & (mesh.Y_cell > 0.3) & (mesh.Y_cell < 0.7)
        & (mesh.Z_cell > 0.3) & (mesh.Z_cell < 0.7)
    )
    rho = np.where(in_box, 2.5, 0.5)
    p = np.ones((mesh.nz, mesh.ny, mesh.nx))
    ux = np.zeros((mesh.nz, mesh.ny, mesh.nx + 1))
    uy = np.zeros((mesh.nz, mesh.ny + 1, mesh.nx))
    uz = np.zeros((mesh.nz + 1, mesh.ny, mesh.nx))
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, uz, n_steps = solver.run(rho, e, ux, uy, uz, t_end=0.05)
    p_num = eos.pressure(rho, e)

    assert n_steps > 0
    assert np.max(np.abs(p_num - 1.0)) < 1e-14
    assert np.max(np.abs(ux)) < 1e-14
    assert np.max(np.abs(uy)) < 1e-14
    assert np.max(np.abs(uz)) < 1e-14

def test_3d_reduces_to_1d_sod_along_xyz():
    """
    Verify dimensional consistency: a 3D Sod shock tube aligned along X, Y, or Z
    integrated with the same dt matches the 1D Sod solver to machine precision.
    """
    n = 50
    dt = 3.0e-4
    n_steps = 30
    eos = IdealGasEOS(gamma=1.4)

    # 1D Reference
    m1d = StaggeredMesh1D(nx=n, xmin=0.0, xmax=1.0)
    s1d = StaggeredEulerSolver1D(m1d, eos, cfl=0.4, bc_type="neumann")
    rho_1d = np.where(m1d.x_cell < 0.5, 1.0, 0.125)
    p_1d = np.where(m1d.x_cell < 0.5, 1.0, 0.1)
    u_1d = np.zeros(n + 1)
    e_1d = eos.internal_energy(rho_1d, p_1d)
    for _ in range(n_steps):
        s1d.step(rho_1d, e_1d, u_1d, dt=dt)

    # 3D along X
    mx = StaggeredMesh3D(nx=n, ny=4, nz=4)
    sx = StaggeredEulerSolver3D(mx, eos, cfl=0.4, bc_type="neumann")
    rx = np.where(mx.X_cell < 0.5, 1.0, 0.125)
    px = np.where(mx.X_cell < 0.5, 1.0, 0.1)
    ux = np.zeros((4, 4, n + 1))
    uy = np.zeros((4, 5, n))
    uz = np.zeros((5, 4, n))
    ex = eos.internal_energy(rx, px)
    for _ in range(n_steps):
        sx.step(rx, ex, ux, uy, uz, dt=dt)
    assert np.max(np.abs(rx[0, 0, :] - rho_1d)) < 1e-14

    # 3D along Y
    my = StaggeredMesh3D(nx=4, ny=n, nz=4)
    sy = StaggeredEulerSolver3D(my, eos, cfl=0.4, bc_type="neumann")
    ry = np.where(my.Y_cell < 0.5, 1.0, 0.125)
    py = np.where(my.Y_cell < 0.5, 1.0, 0.1)
    ux = np.zeros((4, n, 5))
    uy = np.zeros((4, n + 1, 4))
    uz = np.zeros((5, n, 4))
    ey = eos.internal_energy(ry, py)
    for _ in range(n_steps):
        sy.step(ry, ey, ux, uy, uz, dt=dt)
    assert np.max(np.abs(ry[0, :, 0] - rho_1d)) < 1e-14

    # 3D along Z
    mz = StaggeredMesh3D(nx=4, ny=4, nz=n)
    sz = StaggeredEulerSolver3D(mz, eos, cfl=0.4, bc_type="neumann")
    rz = np.where(mz.Z_cell < 0.5, 1.0, 0.125)
    pz = np.where(mz.Z_cell < 0.5, 1.0, 0.1)
    ux = np.zeros((n, 4, 5))
    uy = np.zeros((n, 5, 4))
    uz = np.zeros((n + 1, 4, 4))
    ez = eos.internal_energy(rz, pz)
    for _ in range(n_steps):
        sz.step(rz, ez, ux, uy, uz, dt=dt)
    assert np.max(np.abs(rz[:, 0, 0] - rho_1d)) < 1e-14

def test_3d_spherical_blast_symmetry_and_conservation():
    """
    Verify positivity, mass conservation, and 3D octahedral symmetry on a spherical blast.
    """
    n = 24
    mesh = StaggeredMesh3D(nx=n, ny=n, nz=n, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver3D(mesh, eos, cfl=0.35, bc_type="neumann")

    r = np.sqrt(mesh.X_cell ** 2 + mesh.Y_cell ** 2 + mesh.Z_cell ** 2)
    rho = np.ones((n, n, n))
    p = np.where(r < 0.25, 15.0, 0.1)
    ux = np.zeros((n, n, n + 1))
    uy = np.zeros((n, n + 1, n))
    uz = np.zeros((n + 1, n, n))
    e = eos.internal_energy(rho, p)

    vol = mesh.dz[:, None, None] * mesh.dy[None, :, None] * mesh.dx[None, None, :]
    mass_init = float(np.sum(rho * vol))

    rho, e, ux, uy, uz, n_steps = solver.run(rho, e, ux, uy, uz, t_end=0.06)
    mass_final = float(np.sum(rho * vol))

    assert n_steps > 0
    assert np.all(rho > 0.0) and np.all(e > 0.0)
    assert abs(mass_final - mass_init) < 1e-13
    assert np.max(np.abs(rho - rho[::-1, :, :])) < 1e-13
    assert np.max(np.abs(rho - rho[:, ::-1, :])) < 1e-13
    assert np.max(np.abs(rho - rho[:, :, ::-1])) < 1e-13

import os
import numpy as np
import pyvista as pv
from slp_solver import (
    StaggeredMesh3D,
    TetrahedralMesh3D,
    IdealGasEOS,
    StaggeredEulerSolver3D,
    StaggeredEulerSolverCR3D,
)

pv.OFF_SCREEN = True


def render_sedov_cartesian(out_path: str):
    n = 64
    mesh = StaggeredMesh3D(nx=n, ny=n, nz=n, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver3D(mesh, eos, cfl=0.35, bc_type="neumann")

    R = np.sqrt(mesh.X_cell ** 2 + mesh.Y_cell ** 2 + mesh.Z_cell ** 2)
    rho = np.ones((n, n, n))
    p = np.where(R < 0.15, 40.0, 1e-2)
    ux = np.zeros((n, n, n + 1))
    uy = np.zeros((n, n + 1, n))
    uz = np.zeros((n + 1, n, n))
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, uz, _ = solver.run(rho, e, ux, uy, uz, t_end=0.12)

    grid = pv.ImageData(dimensions=(n + 1, n + 1, n + 1), spacing=(2.0 / n,) * 3, origin=(-1.0, -1.0, -1.0))
    grid.cell_data["Density"] = rho.transpose(2, 1, 0).ravel(order="F")
    grid_pt = grid.cell_data_to_point_data()

    # Clip front-right octant (x > 0, y < 0, z > 0) cleanly via VTK
    clipped = grid_pt.clip_box(bounds=(0.0, 1.05, -1.05, 0.0, 0.0, 1.05), invert=True)
    iso_val = 1.0 + 0.45 * (float(np.max(rho)) - 1.0)
    shell = clipped.contour(isosurfaces=[iso_val], scalars="Density")

    pl = pv.Plotter(window_size=(1400, 1100))
    pl.set_background("white")
    pl.add_mesh(clipped.extract_surface(algorithm=None), scalars="Density", cmap="inferno", clim=[0.08, 2.1],
                smooth_shading=True, scalar_bar_args={"title": "Density (ρ)", "color": "black"})
    pl.add_mesh(shell, color="#fff3b0", opacity=0.45, smooth_shading=True)
    pl.add_mesh(grid.outline(), color="black", line_width=1.5)
    pl.show_bounds(color="black", font_size=12, xtitle="X", ytitle="Y", ztitle="Z")
    pl.camera_position = [(2.8, -2.8, 2.3), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    pl.screenshot(out_path)
    pl.close()
    print(f"Saved VTK render: {out_path}")


def render_taylor_green_3d(out_path: str):
    n = 64
    L = 2.0 * np.pi
    gamma = 1.4
    mach = 0.25
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh3D(nx=n, ny=n, nz=n, xmin=0.0, xmax=L, ymin=0.0, ymax=L, zmin=0.0, zmax=L)
    solver = StaggeredEulerSolver3D(mesh, eos, cfl=0.45, bc_type="periodic")

    Zf_x, Yf_x, Xf_x = np.meshgrid(mesh.z_cell, mesh.y_cell, mesh.x_face, indexing="ij")
    Zf_y, Yf_y, Xf_y = np.meshgrid(mesh.z_cell, mesh.y_face, mesh.x_cell, indexing="ij")
    ux = np.sin(Xf_x) * np.cos(Yf_x) * np.cos(Zf_x)
    uy = -np.cos(Xf_y) * np.sin(Yf_y) * np.cos(Zf_y)
    uz = np.zeros((n + 1, n, n))

    p0 = 1.0 / (gamma * mach ** 2)
    p = p0 + (1.0 / 16.0) * (np.cos(2.0 * mesh.X_cell) + np.cos(2.0 * mesh.Y_cell)) * (np.cos(2.0 * mesh.Z_cell) + 2.0)
    rho = np.ones((n, n, n))
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, uz, _ = solver.run(rho, e, ux, uy, uz, t_end=3.0)

    uc = 0.5 * (ux[:, :, :-1] + ux[:, :, 1:])
    vc = 0.5 * (uy[:, :-1, :] + uy[:, 1:, :])
    wc = 0.5 * (uz[:-1, :, :] + uz[1:, :, :])
    dx = L / n
    wx = np.gradient(wc, dx, axis=1) - np.gradient(vc, dx, axis=0)
    wy = np.gradient(uc, dx, axis=0) - np.gradient(wc, dx, axis=2)
    wz = np.gradient(vc, dx, axis=2) - np.gradient(uc, dx, axis=1)
    omega = np.sqrt(wx ** 2 + wy ** 2 + wz ** 2)

    grid = pv.ImageData(dimensions=(n + 1, n + 1, n + 1), spacing=(dx,) * 3, origin=(0.0, 0.0, 0.0))
    grid.cell_data["Vorticity"] = omega.transpose(2, 1, 0).ravel(order="F")
    grid_pt = grid.cell_data_to_point_data()

    vmax = float(np.percentile(omega, 99.5))
    iso_outer = grid_pt.contour(isosurfaces=[0.48 * vmax], scalars="Vorticity")
    iso_inner = grid_pt.contour(isosurfaces=[0.72 * vmax], scalars="Vorticity")

    pl = pv.Plotter(window_size=(1400, 1100))
    pl.set_background("white")
    pl.add_mesh(iso_outer, color="#e05a47", opacity=0.32, smooth_shading=True)
    pl.add_mesh(iso_inner, scalars="Vorticity", cmap="magma", clim=[0.0, vmax],
                smooth_shading=True, scalar_bar_args={"title": "Vorticity |ω|", "color": "black"})
    pl.add_mesh(grid.outline(), color="black", line_width=1.5)
    pl.show_bounds(color="black", font_size=12, xtitle="X", ytitle="Y", ztitle="Z")
    pl.camera_position = [(12.5, -10.5, 9.8), (np.pi, np.pi, np.pi), (0.0, 0.0, 1.0)]
    pl.screenshot(out_path)
    pl.close()
    print(f"Saved VTK render: {out_path}")


def render_sedov_cr_3d(out_path: str):
    n = 16
    mesh = TetrahedralMesh3D.from_box(nx=n, ny=n, nz=n, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0, jitter=0.18, seed=42)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolverCR3D(mesh, eos, cfl=0.35)

    r_cells = np.linalg.norm(mesh.cell_centers, axis=1)
    rho = np.ones(mesh.n_cells)
    p = np.where(r_cells < 0.22, 30.0, 0.1)
    ux = np.zeros(mesh.n_faces)
    uy = np.zeros(mesh.n_faces)
    uz = np.zeros(mesh.n_faces)
    e = eos.internal_energy(rho, p)

    rho, e, ux, uy, uz, _ = solver.run(rho, e, ux, uy, uz, t_end=0.10)

    # Build native VTK UnstructuredGrid of tetrahedra (cell_type = 10)
    nc = mesh.n_cells
    cells_vtk = np.hstack([np.full((nc, 1), 4, dtype=np.int64), mesh.tets.astype(np.int64)]).ravel()
    celltypes = np.full(nc, pv.CellType.TETRA, dtype=np.uint8)
    ugrid = pv.UnstructuredGrid(cells_vtk, celltypes, mesh.nodes)
    ugrid.cell_data["Density"] = rho

    clipped = ugrid.clip_box(bounds=(0.0, 1.05, -1.05, 0.0, 0.0, 1.05), invert=True)

    pl = pv.Plotter(window_size=(1400, 1100))
    pl.set_background("white")
    pl.add_mesh(clipped, scalars="Density", cmap="viridis", clim=[0.12, 2.1],
                show_edges=True, edge_color="black", line_width=0.4,
                scalar_bar_args={"title": "Density (ρ)", "color": "black"})
    pl.add_mesh(ugrid.outline(), color="black", line_width=1.5)
    pl.show_bounds(color="black", font_size=12, xtitle="X", ytitle="Y", ztitle="Z")
    pl.camera_position = [(2.8, -2.8, 2.3), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    pl.screenshot(out_path)
    pl.close()
    print(f"Saved VTK render: {out_path}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    render_sedov_cartesian("results/sedov_3d_volumetric_64x64x64.png")
    render_taylor_green_3d("results/tgv_3d_volumetric_64x64x64.png")
    render_sedov_cr_3d("results/sedov_cr_3d_volumetric.png")

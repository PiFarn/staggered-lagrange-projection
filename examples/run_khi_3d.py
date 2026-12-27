import os
import time
import numpy as np
import pyvista as pv
from slp_solver import StaggeredMesh3D, IdealGasEOS, StaggeredEulerSolver3D, StaggeredEulerIMEXSolver3D

pv.OFF_SCREEN = True

def main():
    nx, ny, nz = 64, 64, 64
    tmax = 2.2
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh3D(nx=nx, ny=ny, nz=nz, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0, zmin=0.0, zmax=1.0)
    solver = StaggeredEulerIMEXSolver3D(mesh, eos, cfl=0.45, bc_type="periodic")

    in_band = (mesh.Y_cell > 0.25) & (mesh.Y_cell < 0.75)
    rho = np.where(in_band, 2.0, 1.0)
    p = np.full((nz, ny, nx), 2.5)
    e = eos.internal_energy(rho, p)

    Zf_x, Yf_x, Xf_x = np.meshgrid(mesh.z_cell, mesh.y_cell, mesh.x_face, indexing="ij")
    Zf_y, Yf_y, Xf_y = np.meshgrid(mesh.z_cell, mesh.y_face, mesh.x_cell, indexing="ij")
    Zf_z, Yf_z, Xf_z = np.meshgrid(mesh.z_face, mesh.y_cell, mesh.x_cell, indexing="ij")

    ux = np.where((Yf_x > 0.25) & (Yf_x < 0.75), 0.5, -0.5)
    env_y = np.exp(-((Yf_y - 0.25) ** 2) / 0.003) + np.exp(-((Yf_y - 0.75) ** 2) / 0.003)
    uy = 0.14 * np.sin(4.0 * np.pi * Xf_y) * (1.0 + 0.35 * np.cos(2.0 * np.pi * Zf_y)) * env_y
    env_z = np.exp(-((Yf_z - 0.25) ** 2) / 0.003) + np.exp(-((Yf_z - 0.75) ** 2) / 0.003)
    uz = 0.06 * np.cos(4.0 * np.pi * Xf_z) * np.sin(2.0 * np.pi * Zf_z) * env_z

    print(f"Running 3D Kelvin-Helmholtz Instability ({nx}x{ny}x{nz}, t={tmax})...")
    t0 = time.perf_counter()
    rho, e, ux, uy, uz, steps = solver.run(rho, e, ux, uy, uz, t_end=tmax)
    elapsed = time.perf_counter() - t0
    print(f"Finished in {steps} steps ({elapsed:.2f} s)")

    # Compute vorticity magnitude for coloring the rolled-up shear interface
    uc = 0.5 * (ux[:, :, :-1] + ux[:, :, 1:])
    vc = 0.5 * (uy[:, :-1, :] + uy[:, 1:, :])
    wc = 0.5 * (uz[:-1, :, :] + uz[1:, :, :])
    dx = 1.0 / nx
    wx = np.gradient(wc, dx, axis=1) - np.gradient(vc, dx, axis=0)
    wy = np.gradient(uc, dx, axis=0) - np.gradient(wc, dx, axis=2)
    wz = np.gradient(vc, dx, axis=2) - np.gradient(uc, dx, axis=1)
    omega = np.sqrt(wx ** 2 + wy ** 2 + wz ** 2)

    grid = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1), spacing=(dx,) * 3, origin=(0.0, 0.0, 0.0))
    grid.cell_data["Density"] = rho.transpose(2, 1, 0).ravel(order="F")
    grid.cell_data["Vorticity"] = omega.transpose(2, 1, 0).ravel(order="F")
    grid_pt = grid.cell_data_to_point_data()

    iso_mix = grid_pt.contour(isosurfaces=[1.5], scalars="Density")
    vmax_w = float(np.percentile(omega, 99.0))

    pl = pv.Plotter(window_size=(1400, 1100))
    pl.set_background("white")
    pl.add_mesh(
        iso_mix, scalars="Vorticity", cmap="plasma", clim=[0.0, vmax_w],
        smooth_shading=True, scalar_bar_args={"title": "Vorticity |ω|", "color": "black"}
    )
    pl.add_mesh(grid.outline(), color="black", line_width=1.5)
    pl.show_bounds(color="black", font_size=12, xlabel="X", ylabel="Y", zlabel="Z")
    pl.camera_position = [(1.75, -1.75, 1.35), (0.5, 0.5, 0.5), (0.0, 0.0, 1.0)]
    os.makedirs("results", exist_ok=True)
    out = "results/khi_3d_64x64x64.png"
    pl.screenshot(out)
    pl.close()
    print(f"Saved improved VTK render: {out}")

if __name__ == "__main__":
    main()

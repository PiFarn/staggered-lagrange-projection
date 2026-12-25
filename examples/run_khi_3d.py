import os
import time
import numpy as np
import pyvista as pv
from slp_solver import StaggeredMesh3D, IdealGasEOS, StaggeredEulerSolver3D

pv.OFF_SCREEN = True

def main():
    nx, ny, nz = 64, 64, 64
    tmax = 1.2
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh3D(nx=nx, ny=ny, nz=nz, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0, zmin=0.0, zmax=1.0)
    solver = StaggeredEulerSolver3D(mesh, eos, cfl=0.45, bc_type="periodic")

    in_band = (mesh.Y_cell > 0.25) & (mesh.Y_cell < 0.75)
    rho = np.where(in_band, 2.0, 1.0)
    p = np.full((nz, ny, nx), 2.5)
    e = eos.internal_energy(rho, p)

    Zf_x, Yf_x, Xf_x = np.meshgrid(mesh.z_cell, mesh.y_cell, mesh.x_face, indexing="ij")
    Zf_y, Yf_y, Xf_y = np.meshgrid(mesh.z_cell, mesh.y_face, mesh.x_cell, indexing="ij")
    Zf_z, Yf_z, Xf_z = np.meshgrid(mesh.z_face, mesh.y_cell, mesh.x_cell, indexing="ij")

    ux = np.where((Yf_x > 0.25) & (Yf_x < 0.75), 0.5, -0.5)
    env_y = np.exp(-((Yf_y - 0.25) ** 2) / 0.002) + np.exp(-((Yf_y - 0.75) ** 2) / 0.002)
    uy = 0.08 * np.sin(4.0 * np.pi * Xf_y) * np.cos(2.0 * np.pi * Zf_y) * env_y
    uz = 0.05 * np.cos(2.0 * np.pi * Xf_z) * np.sin(4.0 * np.pi * Zf_z) * (
        np.exp(-((Yf_z - 0.25) ** 2) / 0.002) + np.exp(-((Yf_z - 0.75) ** 2) / 0.002)
    )

    print(f"Running 3D Kelvin-Helmholtz Instability ({nx}x{ny}x{nz}, t={tmax})...")
    t0 = time.perf_counter()
    rho, e, ux, uy, uz, steps = solver.run(rho, e, ux, uy, uz, t_end=tmax)
    elapsed = time.perf_counter() - t0
    print(f"Finished in {steps} steps ({elapsed:.2f} s)")

    grid = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1), spacing=(1.0 / nx,) * 3, origin=(0.0, 0.0, 0.0))
    grid.cell_data["Density"] = rho.transpose(2, 1, 0).ravel(order="F")
    grid_pt = grid.cell_data_to_point_data()

    iso_mix = grid_pt.contour(isosurfaces=[1.5], scalars="Density")

    pl = pv.Plotter(window_size=(1400, 1100))
    pl.set_background("white")
    pl.add_mesh(grid_pt.extract_surface(), scalars="Density", cmap="viridis", clim=[1.0, 2.0],
                opacity=0.22, smooth_shading=True, show_scalar_bar=False)
    pl.add_mesh(iso_mix, color="#21918c", opacity=0.88, smooth_shading=True)
    pl.add_scalar_bar(title="Density (ρ)", color="black")
    pl.add_mesh(grid.outline(), color="black", line_width=1.5)
    pl.show_bounds(color="black", font_size=12, xlabel="X", ylabel="Y", zlabel="Z")
    pl.camera_position = [(1.85, -1.65, 1.45), (0.5, 0.5, 0.5), (0.0, 0.0, 1.0)]
    os.makedirs("results", exist_ok=True)
    out = "results/khi_3d_64x64x64.png"
    pl.screenshot(out)
    pl.close()
    print(f"Saved VTK render: {out}")

if __name__ == "__main__":
    main()

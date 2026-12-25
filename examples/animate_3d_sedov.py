import os
import numpy as np
import pyvista as pv
from PIL import Image
from slp_solver import StaggeredMesh3D, IdealGasEOS, StaggeredEulerSolver3D

pv.OFF_SCREEN = True

def main():
    n = 48
    tmax = 0.12
    n_frames = 36
    mesh = StaggeredMesh3D(nx=n, ny=n, nz=n, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver3D(mesh, eos, cfl=0.35, bc_type="neumann")

    R = np.sqrt(mesh.X_cell ** 2 + mesh.Y_cell ** 2 + mesh.Z_cell ** 2)
    rho = np.ones((n, n, n))
    p = np.where(R < 0.16, 40.0, 1e-2)
    ux = np.zeros((n, n, n + 1))
    uy = np.zeros((n, n + 1, n))
    uz = np.zeros((n + 1, n, n))
    e = eos.internal_energy(rho, p)

    grid = pv.ImageData(dimensions=(n + 1, n + 1, n + 1), spacing=(2.0 / n,) * 3, origin=(-1.0, -1.0, -1.0))
    times = np.linspace(0.0, tmax, n_frames + 1)
    frames = []

    print(f"Generating improved 3D VTK Sedov animation ({n}^3 cells, {n_frames} frames)...")
    for k in range(n_frames + 1):
        if k > 0:
            rho, e, ux, uy, uz, _ = solver.run(rho, e, ux, uy, uz, t_end=times[k] - times[k - 1])

        grid.cell_data["Density"] = rho.transpose(2, 1, 0).ravel(order="F")
        grid_pt = grid.cell_data_to_point_data()

        # 1. Three orthogonal mid-planes clipped to back octants
        sl_z = grid_pt.slice(normal="z", origin=(0.0, 0.0, 0.0)).clip_box((0.0, 1.1, -1.1, 0.0, -1.1, 1.1), invert=True)
        sl_y = grid_pt.slice(normal="y", origin=(0.0, 0.0, 0.0)).clip_box((0.0, 1.1, -1.1, 1.1, 0.0, 1.1), invert=True)
        sl_x = grid_pt.slice(normal="x", origin=(0.0, 0.0, 0.0)).clip_box((-1.1, 1.1, -1.1, 0.0, 0.0, 1.1), invert=True)

        # 2. Translucent 3D shock shell isosurface (octant-clipped)
        clipped_vol = grid_pt.clip_box(bounds=(0.0, 1.05, -1.05, 0.0, 0.0, 1.05), invert=True)
        max_r = float(np.max(rho))

        pl = pv.Plotter(window_size=(900, 720))
        pl.set_background("white")
        for sl in (sl_z, sl_y, sl_x):
            pl.add_mesh(sl, scalars="Density", cmap="inferno", clim=[0.08, 2.2],
                        smooth_shading=True, show_scalar_bar=False)

        if max_r > 1.35:
            iso_val = 1.0 + 0.42 * (max_r - 1.0)
            shell = clipped_vol.contour(isosurfaces=[iso_val], scalars="Density")
            if shell.n_points > 0:
                pl.add_mesh(shell, color="#fcffa4", opacity=0.35, smooth_shading=True)

        pl.add_scalar_bar(title="Density (rho)", color="black")
        pl.add_mesh(grid.outline(), color="black", line_width=1.4)
        pl.add_text(f"3D Sedov Spherical Blast (48³) — t = {times[k]:.3f}", position="upper_left", font_size=11, color="black")
        pl.camera_position = [(3.6, -3.6, 2.8), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
        img = pl.screenshot(return_img=True)
        pl.close()
        frames.append(Image.fromarray(img))

    os.makedirs("results", exist_ok=True)
    out_gif = "results/anim_sedov_3d_vtk.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=65, loop=0)
    print(f"Saved improved 3D VTK GIF animation: {out_gif}")

if __name__ == "__main__":
    main()

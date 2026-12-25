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

    print(f"Generating 3D VTK Sedov animation ({n}^3 cells, {n_frames} frames)...")
    for k in range(n_frames + 1):
        if k > 0:
            rho, e, ux, uy, uz, _ = solver.run(rho, e, ux, uy, uz, t_end=times[k] - times[k - 1])

        grid.cell_data["Density"] = rho.transpose(2, 1, 0).ravel(order="F")
        grid_pt = grid.cell_data_to_point_data()
        clipped = grid_pt.clip_box(bounds=(0.0, 1.05, -1.05, 0.0, 0.0, 1.05), invert=True)

        pl = pv.Plotter(window_size=(800, 650))
        pl.set_background("white")
        pl.add_mesh(
            clipped.extract_surface(), scalars="Density", cmap="inferno", clim=[0.08, 2.2],
            smooth_shading=True, scalar_bar_args={"title": "Density (ρ)", "color": "black"}
        )
        pl.add_mesh(grid.outline(), color="black", line_width=1.2)
        pl.add_text(f"3D Sedov Blast (48³) — t = {times[k]:.3f}", position="upper_left", font_size=11, color="black")
        pl.camera_position = [(2.7, -2.7, 2.2), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
        img = pl.screenshot(return_img=True)
        pl.close()
        frames.append(Image.fromarray(img))

    os.makedirs("results", exist_ok=True)
    out_gif = "results/anim_sedov_3d_vtk.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=65, loop=0)
    print(f"Saved 3D VTK GIF animation: {out_gif}")

if __name__ == "__main__":
    main()

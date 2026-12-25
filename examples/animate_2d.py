import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os, sys
import matplotlib.tri as mtri
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_riemann_2d import RIEMANN_2D_CASES

from slp_solver import (
    StaggeredMesh2D,
    IdealGasEOS,
    StaggeredEulerSolver2D,
    TriangularMesh2D,
    StaggeredEulerSolverCR2D,
)

def build_simulation(case: str, nx: int, ny: int, cfl: float, num: int = 12):
    eos = IdealGasEOS(gamma=1.4)

    if case == "khi":
        mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
        solver = StaggeredEulerSolver2D(mesh, eos, cfl=cfl, bc_type="periodic")
        in_band = (mesh.Y_cell > 0.25) & (mesh.Y_cell < 0.75)
        rho = np.where(in_band, 2.0, 1.0)
        p = np.full((ny, nx), 2.5)
        ux = np.where((mesh.Y_fx > 0.25) & (mesh.Y_fx < 0.75), 0.5, -0.5)
        sigma = 0.05
        uy = 0.05 * np.sin(4.0 * np.pi * mesh.X_fy) * (
            np.exp(-((mesh.Y_fy - 0.25) ** 2) / (2 * sigma ** 2))
            + np.exp(-((mesh.Y_fy - 0.75) ** 2) / (2 * sigma ** 2))
        )
        e = eos.internal_energy(rho, p)
        return "cartesian", mesh, solver, (rho, e, ux, uy), 1.5, (0.8, 2.2), "viridis", "Kelvin-Helmholtz Instability"

    if case == "implosion":
        mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=-0.3, xmax=0.3, ymin=-0.3, ymax=0.3)
        solver = StaggeredEulerSolver2D(mesh, eos, cfl=cfl, bc_type="neumann")
        inner = (mesh.X_cell + mesh.Y_cell) < -0.15
        rho = np.where(inner, 0.125, 1.0)
        p = np.where(inner, 0.14, 1.0)
        ux = np.zeros((ny, nx + 1))
        uy = np.zeros((ny + 1, nx))
        e = eos.internal_energy(rho, p)
        return "cartesian", mesh, solver, (rho, e, ux, uy), 0.25, (0.12, 1.2), "plasma", "2D Implosion (Liska-Wendroff)"

    if case == "riemann12":
        mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
        solver = StaggeredEulerSolver2D(mesh, eos, cfl=cfl, bc_type="neumann")
        X, Y = mesh.X_cell, mesh.Y_cell
        rho = np.where((X >= 0.5) & (Y >= 0.5), 0.5313,
              np.where((X < 0.5) & (Y >= 0.5), 1.0,
              np.where((X < 0.5) & (Y < 0.5), 0.8, 1.0)))
        p = np.where((X >= 0.5) & (Y >= 0.5), 0.4,
            np.where((X < 0.5) & (Y >= 0.5), 1.0,
            np.where((X < 0.5) & (Y < 0.5), 1.0, 1.0)))
        ux = np.where((mesh.X_fx >= 0.5) & (mesh.Y_fx < 0.5), 0.7276, 0.0)
        uy = np.where((mesh.X_fy < 0.5) & (mesh.Y_fy >= 0.5), 0.7276, 0.0)
        e = eos.internal_energy(rho, p)
        return "cartesian", mesh, solver, (rho, e, ux, uy), 0.25, (0.5, 1.75), "jet", "Riemann 2D Case 12"

    if case == "shock_bubble_cr":
        mesh = TriangularMesh2D.from_rectangle(
            nx=nx, ny=max(ny // 2, 20), xmin=0.0, xmax=2.0, ymin=0.0, ymax=1.0, jitter=0.25, seed=11
        )
        solver = StaggeredEulerSolverCR2D(mesh, eos, cfl=cfl)
        xc, yc = mesh.cell_center[:, 0], mesh.cell_center[:, 1]
        in_bubble = ((xc - 0.5) ** 2 + (yc - 0.5) ** 2) < 0.2 ** 2
        post_shock = xc < 0.2
        rho = np.where(post_shock, 1.3764, np.where(in_bubble, 0.182, 1.0))
        p = np.where(post_shock, 1.5698, 1.0)
        ux = np.where(mesh.edge_mid[:, 0] < 0.2, 0.3947, 0.0)
        uy = np.zeros(mesh.n_edges)
        e = eos.internal_energy(rho, p)
        return "cr", mesh, solver, (rho, e, ux, uy), 0.40, (0.15, 1.65), "viridis", "Shock-Bubble Interaction (CR Mesh)"

    if case == "sedov_cr":
        mesh = TriangularMesh2D.from_rectangle(
            nx=nx, ny=ny, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, jitter=0.30, seed=42
        )
        solver = StaggeredEulerSolverCR2D(mesh, eos, cfl=min(cfl, 0.35))
        r = np.linalg.norm(mesh.cell_center, axis=1)
        rho = np.ones(mesh.n_cells)
        p = np.where(r < 0.12, 25.0, 1e-2)
        ux = np.zeros(mesh.n_edges)
        uy = np.zeros(mesh.n_edges)
        e = eos.internal_energy(rho, p)
        return "cr", mesh, solver, (rho, e, ux, uy), 0.15, (0.05, 3.2), "viridis", "Sedov Cylindrical Blast (CR Mesh)"

    if case == "riemann2d":
        if num not in RIEMANN_2D_CASES:
            raise ValueError(f"Unknown Riemann 2D case: {num}. Choose between 1 and 19.")
        cfg = RIEMANN_2D_CASES[num]
        mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
        solver = StaggeredEulerSolver2D(mesh, eos, cfl=cfl, bc_type="neumann")
        Xc, Yc = mesh.X_cell, mesh.Y_cell
        rho_lu, (u_lu, v_lu), p_lu = cfg["LU"]
        rho_ru, (u_ru, v_ru), p_ru = cfg["RU"]
        rho_ld, (u_ld, v_ld), p_ld = cfg["LD"]
        rho_rd, (u_rd, v_rd), p_rd = cfg["RD"]
        rho = np.where((Xc < 0.5) & (Yc >= 0.5), rho_lu,
              np.where((Xc >= 0.5) & (Yc >= 0.5), rho_ru,
              np.where((Xc < 0.5) & (Yc < 0.5), rho_ld, rho_rd)))
        p = np.where((Xc < 0.5) & (Yc >= 0.5), p_lu,
            np.where((Xc >= 0.5) & (Yc >= 0.5), p_ru,
            np.where((Xc < 0.5) & (Yc < 0.5), p_ld, p_rd)))
        ux = np.where((mesh.X_fx < 0.5) & (mesh.Y_fx >= 0.5), u_lu,
             np.where((mesh.X_fx >= 0.5) & (mesh.Y_fx >= 0.5), u_ru,
             np.where((mesh.X_fx < 0.5) & (mesh.Y_fx < 0.5), u_ld, u_rd)))
        uy = np.where((mesh.X_fy < 0.5) & (mesh.Y_fy >= 0.5), v_lu,
             np.where((mesh.X_fy >= 0.5) & (mesh.Y_fy >= 0.5), v_ru,
             np.where((mesh.X_fy < 0.5) & (mesh.Y_fy < 0.5), v_ld, v_rd)))
        e = eos.internal_energy(rho, p)
        r_vals = [rho_lu, rho_ru, rho_ld, rho_rd]
        clim = (0.85 * min(r_vals), 1.35 * max(r_vals))
        return "cartesian", mesh, solver, (rho, e, ux, uy), cfg["tmax"], clim, "jet", cfg["name"]

    if case == "gresho":
        mach = 0.05
        mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
        solver = StaggeredEulerSolver2D(mesh, eos, cfl=cfl, bc_type="periodic")
        p0 = 1.0 / (eos.gamma * mach * mach)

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
        return "gresho", mesh, solver, (rho, e, ux, uy), 1.0, (0.0, 1.05), "viridis", f"Gresho Vortex (M={mach})"

    raise ValueError(f"Unknown case: {case}")

def main():
    parser = argparse.ArgumentParser(description="Generate 2D animated simulations (GIF / MP4).")
    parser.add_argument(
        "--case",
        choices=["khi", "implosion", "riemann12", "riemann2d", "gresho", "shock_bubble_cr", "sedov_cr"],
        default="khi",
        help="Simulation test case (default: khi)",
    )
    parser.add_argument("-n", "--num", type=int, default=12, help="Riemann 2D case number 1-19 (default: 12)")
    parser.add_argument("--nx", type=int, default=160, help="Grid cells along X (default: 160)")
    parser.add_argument("--ny", type=int, default=160, help="Grid cells along Y (default: 160)")
    parser.add_argument("--cfl", type=float, default=0.45, help="CFL number (default: 0.45)")
    parser.add_argument("--frames", type=int, default=60, help="Number of animation frames (default: 60)")
    parser.add_argument("--fps", type=int, default=15, help="Frames per second (default: 15)")
    parser.add_argument("--format", choices=["gif", "mp4"], default="gif", help="Output video format (default: gif)")
    args = parser.parse_args()

    kind, mesh, solver, state, tmax, clim, cmap, title = build_simulation(
        args.case, args.nx, args.ny, args.cfl, args.num
    )
    rho, e, ux, uy = state
    times = np.linspace(0.0, tmax, args.frames + 1)

    print("=" * 65)
    print(f"Animating {title} | {args.frames} frames up to t={tmax} -> .{args.format}")

    t0 = time.perf_counter()
    def get_field(r_arr, ux_arr, uy_arr):
        if kind == "gresho":
            uc = 0.5 * (ux_arr[:, :-1] + ux_arr[:, 1:])
            vc = 0.5 * (uy_arr[:-1, :] + uy_arr[1:, :])
            return np.hypot(uc, vc)
        return r_arr.copy()

    snapshots = [get_field(rho, ux, uy)]
    for k in range(1, args.frames + 1):
        dt_chunk = times[k] - times[k - 1]
        rho, e, ux, uy, _ = solver.run(rho, e, ux, uy, t_end=dt_chunk)
        snapshots.append(get_field(rho, ux, uy))
    print(f"Simulation computed in {time.perf_counter() - t0:.2f} s. Rendering animation...")

    fig, ax = plt.subplots(figsize=(7.5 if kind == "cartesian" else 10, 6))
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    if kind in ("cartesian", "gresho"):
        artist = ax.pcolormesh(
            mesh.x_face, mesh.y_face, snapshots[0], cmap=cmap, shading="auto", vmin=clim[0], vmax=clim[1]
        )
        def update(frame_idx):
            artist.set_array(snapshots[frame_idx].ravel())
            ax.set_title(f"{title} — $\\rho$ (t = {times[frame_idx]:.3f})")
            return (artist,)
    else:
        triang = mtri.Triangulation(mesh.points[:, 0], mesh.points[:, 1], mesh.triangles)
        artist = ax.tripcolor(
            triang, facecolors=snapshots[0], cmap=cmap, shading="flat", vmin=clim[0], vmax=clim[1]
        )
        def update(frame_idx):
            artist.set_array(snapshots[frame_idx])
            ax.set_title(f"{title} — $\\rho$ (t = {times[frame_idx]:.3f})")
            return (artist,)

    fig.colorbar(artist, ax=ax, label="Velocity $|\\mathbf{u}|$" if kind == "gresho" else "Density ($\\rho$)")
    plt.tight_layout()

    anim = animation.FuncAnimation(fig, update, frames=len(snapshots), interval=1000 // args.fps, blit=False)
    tag = f"case{args.num}" if args.case == "riemann2d" else args.case
    out_file = f"anim_{tag}_{args.nx}x{args.ny}.{args.format}"

    if args.format == "gif":
        anim.save(out_file, writer=animation.PillowWriter(fps=args.fps))
    else:
        anim.save(out_file, writer=animation.FFMpegWriter(fps=args.fps, bitrate=2400))

    plt.close(fig)
    print(f"Saved animation to {out_file}")

if __name__ == "__main__":
    main()

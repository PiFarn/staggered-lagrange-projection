import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from slp_solver import StaggeredMesh2D, IdealGasEOS, StaggeredEulerSolver2D, StaggeredEulerIMEXSolver2D

def main():
    parser = argparse.ArgumentParser(description="2D Kelvin-Helmholtz Instability (Periodic).")
    parser.add_argument("--nx", type=int, default=256)
    parser.add_argument("--ny", type=int, default=256)
    parser.add_argument("--cfl", type=float, default=0.45)
    parser.add_argument("--tmax", type=float, default=1.5)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--imex", action="store_true")
    args = parser.parse_args()

    mesh = StaggeredMesh2D(nx=args.nx, ny=args.ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    SolverCls = StaggeredEulerIMEXSolver2D if args.imex else StaggeredEulerSolver2D
    solver = SolverCls(mesh, eos, cfl=args.cfl, bc_type="periodic")

    X, Y = mesh.X_cell, mesh.Y_cell
    in_band = (Y > 0.25) & (Y < 0.75)
    rho = np.where(in_band, 2.0, 1.0)
    p = np.full((args.ny, args.nx), 2.5)

    ux = np.where((mesh.Y_fx > 0.25) & (mesh.Y_fx < 0.75), 0.5, -0.5)
    sigma = 0.05
    uy = 0.05 * np.sin(4.0 * np.pi * mesh.X_fy) * (
        np.exp(-((mesh.Y_fy - 0.25) ** 2) / (2 * sigma ** 2))
        + np.exp(-((mesh.Y_fy - 0.75) ** 2) / (2 * sigma ** 2))
    )
    e = eos.internal_energy(rho, p)

    print(f"Running 2D Kelvin-Helmholtz Instability | {args.nx}x{args.ny}, tmax={args.tmax}")
    t0 = time.perf_counter()
    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=args.tmax)
    print(f"Finished in {n_steps} steps ({time.perf_counter() - t0:.2f} s)")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.pcolormesh(mesh.x_face, mesh.y_face, rho, cmap="viridis", shading="auto")
    ax.set_title(f"Kelvin-Helmholtz Instability ($\\rho$ at t={args.tmax}, {args.nx}x{args.ny})")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    out = f"khi_2d_{args.nx}x{args.ny}_t{args.tmax}.png"
    plt.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()

import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from slp_solver import StaggeredMesh2D, IdealGasEOS, StaggeredEulerSolver2D

def main():
    parser = argparse.ArgumentParser(description="2D Liska-Wendroff Implosion Benchmark.")
    parser.add_argument("--nx", type=int, default=200)
    parser.add_argument("--ny", type=int, default=200)
    parser.add_argument("--cfl", type=float, default=0.45)
    parser.add_argument("--tmax", type=float, default=0.25)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    mesh = StaggeredMesh2D(nx=args.nx, ny=args.ny, xmin=-0.3, xmax=0.3, ymin=-0.3, ymax=0.3)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=args.cfl, bc_type="neumann")

    inner = (mesh.X_cell + mesh.Y_cell) < -0.15
    rho = np.where(inner, 0.125, 1.0)
    p = np.where(inner, 0.14, 1.0)
    ux = np.zeros((args.ny, args.nx + 1))
    uy = np.zeros((args.ny + 1, args.nx))
    e = eos.internal_energy(rho, p)

    print(f"Running 2D Implosion | {args.nx}x{args.ny}, tmax={args.tmax}")
    t0 = time.perf_counter()
    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=args.tmax)
    print(f"Finished in {n_steps} steps ({time.perf_counter() - t0:.2f} s)")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.pcolormesh(mesh.x_face, mesh.y_face, rho, cmap="plasma", shading="auto")
    ax.contour(mesh.X_cell, mesh.Y_cell, rho, levels=20, colors="white", linewidths=0.4)
    ax.set_title(f"2D Implosion ($\\rho$ at t={args.tmax}, {args.nx}x{args.ny})")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    out = f"implosion_2d_{args.nx}x{args.ny}_t{args.tmax}.png"
    plt.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()

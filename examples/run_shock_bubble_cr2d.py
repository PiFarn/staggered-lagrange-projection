import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from slp_solver import IdealGasEOS, TriangularMesh2D, StaggeredEulerSolverCR2D

def main():
    parser = argparse.ArgumentParser(description="2D Shock-Bubble Interaction on CR Triangular Mesh.")
    parser.add_argument("--nx", type=int, default=90)
    parser.add_argument("--ny", type=int, default=45)
    parser.add_argument("--jitter", type=float, default=0.25)
    parser.add_argument("--cfl", type=float, default=0.4)
    parser.add_argument("--tmax", type=float, default=0.35)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    mesh = TriangularMesh2D.from_rectangle(
        nx=args.nx, ny=args.ny, xmin=0.0, xmax=2.0, ymin=0.0, ymax=1.0, jitter=args.jitter, seed=11
    )
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolverCR2D(mesh, eos, cfl=args.cfl)

    xc, yc = mesh.cell_center[:, 0], mesh.cell_center[:, 1]
    in_bubble = ((xc - 0.5) ** 2 + (yc - 0.5) ** 2) < 0.2 ** 2
    post_shock = xc < 0.2

    rho = np.where(post_shock, 1.3764, np.where(in_bubble, 0.182, 1.0))
    p = np.where(post_shock, 1.5698, 1.0)
    ux = np.where(mesh.edge_mid[:, 0] < 0.2, 0.3947, 0.0)
    uy = np.zeros(mesh.n_edges)
    e = eos.internal_energy(rho, p)

    print(f"Running 2D Shock-Bubble (CR) | {mesh.n_cells} triangles, tmax={args.tmax}")
    t0 = time.perf_counter()
    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=args.tmax)
    print(f"Finished in {n_steps} steps ({time.perf_counter() - t0:.2f} s)")

    triang = mtri.Triangulation(mesh.points[:, 0], mesh.points[:, 1], mesh.triangles)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.tripcolor(triang, facecolors=rho, cmap="viridis", shading="flat")
    ax.set_title(f"2D Shock-Bubble Interaction on CR Triangles ($\\rho$ at t={args.tmax})")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    out = f"shock_bubble_cr2d_{mesh.n_cells}tri.png"
    plt.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()

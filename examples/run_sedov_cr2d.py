import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from slp_solver import IdealGasEOS, TriangularMesh2D, StaggeredEulerSolverCR2D


def main():
    parser = argparse.ArgumentParser(description="2D Sedov Cylindrical Blast Wave on Unstructured CR Triangles.")
    parser.add_argument("--nx", type=int, default=60, help="Base grid subdivisions along X (default: 60)")
    parser.add_argument("--ny", type=int, default=60, help="Base grid subdivisions along Y (default: 60)")
    parser.add_argument("--jitter", type=float, default=0.30, help="Random vertex perturbation (default: 0.30)")
    parser.add_argument("--cfl", type=float, default=0.35, help="CFL number (default: 0.35)")
    parser.add_argument("--tmax", type=float, default=0.15, help="Final simulation time (default: 0.15)")
    parser.add_argument("--no-show", action="store_true", help="Save plot without opening interactive window")
    args = parser.parse_args()

    mesh = TriangularMesh2D.from_rectangle(
        nx=args.nx,
        ny=args.ny,
        xmin=-1.0,
        xmax=1.0,
        ymin=-1.0,
        ymax=1.0,
        jitter=args.jitter,
        seed=42,
    )
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolverCR2D(mesh, eos, cfl=args.cfl)

    print("=" * 65)
    print(f"Sedov Blast 2D (Crouzeix-Raviart) | {mesh.n_cells} triangles, jitter={args.jitter}, CFL={args.cfl}")

    r = np.linalg.norm(mesh.cell_center, axis=1)
    rho = np.ones(mesh.n_cells)
    p = np.where(r < 0.12, 25.0, 1e-2)
    ux = np.zeros(mesh.n_edges)
    uy = np.zeros(mesh.n_edges)
    e = eos.internal_energy(rho, p)

    t0 = time.perf_counter()
    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=args.tmax)
    elapsed = time.perf_counter() - t0
    p_num = eos.pressure(rho, e)

    print(f"Finished in {n_steps} steps ({elapsed:.3f} s)")

    triang = mtri.Triangulation(mesh.points[:, 0], mesh.points[:, 1], mesh.triangles)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(f"2D Cylindrical Blast on Unstructured CR Mesh ({mesh.n_cells} triangles, t={args.tmax})", fontsize=12)

    im0 = axes[0].tripcolor(triang, facecolors=rho, cmap="viridis", shading="flat")
    axes[0].set_title("Density ($\\rho$)")
    axes[0].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].tripcolor(triang, facecolors=p_num, cmap="magma", shading="flat")
    axes[1].set_title("Pressure ($p$)")
    axes[1].set_aspect("equal")
    fig.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    out_file = f"sedov_cr2d_{mesh.n_cells}tri.png"
    plt.savefig(out_file, dpi=150)
    print(f"Saved plot to {out_file}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

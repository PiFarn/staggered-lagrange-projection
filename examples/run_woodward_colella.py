import os
import time
import numpy as np
import matplotlib.pyplot as plt
from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D

def main():
    nx = 600
    tmax = 0.038
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh1D(nx=nx, xmin=0.0, xmax=1.0)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.4, bc_type="neumann")

    rho = np.ones(nx)
    p = np.where(mesh.x_cell < 0.1, 1000.0, np.where(mesh.x_cell > 0.9, 100.0, 0.01))
    u = np.zeros(nx + 1)
    e = eos.internal_energy(rho, p)

    t0 = time.perf_counter()
    rho, e, u, n_steps = solver.run(rho, e, u, t_end=tmax)
    elapsed = time.perf_counter() - t0
    p_num = eos.pressure(rho, e)
    uc = 0.5 * (u[:-1] + u[1:])

    print(f"Woodward-Colella 1D Blast Waves (nx={nx}, t={tmax}): {n_steps} steps in {elapsed:.3f} s")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle(f"1D Woodward-Colella Interacting Blast Waves (nx={nx}, t={tmax})", fontsize=13)

    axes[0].plot(mesh.x_cell, rho, "b-", lw=1.3)
    axes[0].set_title("Density ($\\rho$)")
    axes[0].set_xlabel("x")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(mesh.x_cell, uc, "g-", lw=1.3)
    axes[1].set_title("Velocity ($u$)")
    axes[1].set_xlabel("x")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(mesh.x_cell, p_num, "r-", lw=1.3)
    axes[2].set_title("Pressure ($p$)")
    axes[2].set_xlabel("x")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    out = "results/woodward_colella_1d.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

if __name__ == "__main__":
    main()

import numpy as np
import matplotlib.pyplot as plt
from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D
from slp_solver.exact_riemann import exact_riemann_euler


def main():
    # Setup domain, EOS, and solver
    mesh = StaggeredMesh1D(nx=400, xmin=0.0, xmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.45, bc_type="neumann")

    # Sod shock tube initial conditions (x0 = 0.5)
    x0 = 0.5
    rho_l, u_l, p_l = 1.0, 0.0, 1.0
    rho_r, u_r, p_r = 0.125, 0.0, 0.1

    rho = np.where(mesh.x_cell < x0, rho_l, rho_r)
    p = np.where(mesh.x_cell < x0, p_l, p_r)
    u = np.zeros(mesh.nx + 1)
    e = eos.internal_energy(rho, p)

    # Run time integration via C++ accelerated kernel
    t_end = 0.2
    rho, e, u, n_steps = solver.run(rho, e, u, t_end=t_end)
    print(f"Sod simulation completed in {n_steps} steps.")

    p_num = eos.pressure(rho, e)
    u_num = 0.5 * (u[:-1] + u[1:])

    # Compute exact Riemann solution for comparison
    rho_ex, u_ex, p_ex = exact_riemann_euler(
        mesh.x_cell, t_end, x0, rho_l, u_l, p_l, rho_r, u_r, p_r, gamma=eos.gamma
    )

    # Plot results
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("1D Sod Shock Tube - Staggered Lagrange-Projection (C++ Core)", fontsize=13)

    axes[0].plot(mesh.x_cell, rho_ex, "k--", lw=1.5, label="Exact")
    axes[0].plot(mesh.x_cell, rho, "b-", lw=1.5, label="SLP Scheme")
    axes[0].set_title("Density ($\\rho$)")
    axes[0].set_xlabel("x")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(mesh.x_cell, u_ex, "k--", lw=1.5, label="Exact")
    axes[1].plot(mesh.x_cell, u_num, "r-", lw=1.5, label="SLP Scheme")
    axes[1].set_title("Velocity ($u$)")
    axes[1].set_xlabel("x")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(mesh.x_cell, p_ex, "k--", lw=1.5, label="Exact")
    axes[2].plot(mesh.x_cell, p_num, "g-", lw=1.5, label="SLP Scheme")
    axes[2].set_title("Pressure ($p$)")
    axes[2].set_xlabel("x")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("sod_benchmark.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()



if __name__ == "__main__":
    main()

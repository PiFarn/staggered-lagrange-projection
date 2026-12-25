import numpy as np
import matplotlib.pyplot as plt
from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D
from slp_solver.exact_riemann import exact_riemann_euler


def main():
    """
    Lax shock tube benchmark test case.
    """
    mesh = StaggeredMesh1D(nx=400, xmin=-0.5, xmax=0.5)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.45, bc_type="neumann")

    x0 = 0.0
    rho_l, u_l, p_l = 0.445, 0.698, 3.528
    rho_r, u_r, p_r = 0.5, 0.0, 0.571

    rho = np.where(mesh.x_cell < x0, rho_l, rho_r)
    p = np.where(mesh.x_cell < x0, p_l, p_r)
    u = np.where(mesh.x_face < x0, u_l, u_r)
    e = eos.internal_energy(rho, p)

    t_end = 0.14
    rho, e, u, n_steps = solver.run(rho, e, u, t_end=t_end)
    print(f"Lax simulation completed in {n_steps} steps.")

    p_num = eos.pressure(rho, e)
    u_num = 0.5 * (u[:-1] + u[1:])

    rho_ex, u_ex, p_ex = exact_riemann_euler(
        mesh.x_cell, t_end, x0, rho_l, u_l, p_l, rho_r, u_r, p_r, gamma=eos.gamma
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("1D Lax Shock Tube - Staggered Lagrange-Projection (C++ Core)", fontsize=13)

    axes[0].plot(mesh.x_cell, rho_ex, "k--", label="Exact")
    axes[0].plot(mesh.x_cell, rho, "b-", label="SLP Scheme")
    axes[0].set_title("Density ($\\rho$)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(mesh.x_cell, u_ex, "k--", label="Exact")
    axes[1].plot(mesh.x_cell, u_num, "r-", label="SLP Scheme")
    axes[1].set_title("Velocity ($u$)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(mesh.x_cell, p_ex, "k--", label="Exact")
    axes[2].plot(mesh.x_cell, p_num, "g-", label="SLP Scheme")
    axes[2].set_title("Pressure ($p$)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("lax_benchmark.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()

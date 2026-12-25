import numpy as np
import matplotlib.pyplot as plt
from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D


def main():
    """
    Isolated contact discontinuity test case:
    Verifies exact preservation of uniform pressure and velocity profiles.
    """
    mesh = StaggeredMesh1D(nx=200, xmin=0.0, xmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.45, bc_type="periodic")

    # Initial profile: jump in density, constant u = 1.0 and p = 1.0
    rho = np.where((mesh.x_cell > 0.25) & (mesh.x_cell < 0.75), 1.0, 0.125)
    p = np.ones(mesh.nx)
    u = np.ones(mesh.nx + 1)
    e = eos.internal_energy(rho, p)

    t_end = 1.0  # One full period across the domain
    rho, e, u, n_steps = solver.run(rho, e, u, t_end=t_end)

    p_num = eos.pressure(rho, e)
    max_p_err = np.max(np.abs(p_num - 1.0))
    max_u_err = np.max(np.abs(u - 1.0))

    print(f"Contact simulation completed in {n_steps} steps.")
    print(f"Max Pressure Error: {max_p_err:.3e}")
    print(f"Max Velocity Error: {max_u_err:.3e}")

    assert max_p_err < 1e-13, "Pressure equilibrium violated!"
    assert max_u_err < 1e-13, "Velocity equilibrium violated!"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Isolated Contact Discontinuity (t = 1.0, 1 Period)", fontsize=13)

    rho_init = np.where((mesh.x_cell > 0.25) & (mesh.x_cell < 0.75), 1.0, 0.125)
    axes[0].plot(mesh.x_cell, rho_init, "k--", label="Exact / Initial")
    axes[0].plot(mesh.x_cell, rho, "b-", label="SLP Scheme")
    axes[0].set_title("Density ($\\rho$)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(mesh.x_face, u, "r-")
    axes[1].set_ylim(0.99, 1.01)
    axes[1].set_title(f"Velocity (err = {max_u_err:.1e})")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(mesh.x_cell, p_num, "g-")
    axes[2].set_ylim(0.99, 1.01)
    axes[2].set_title(f"Pressure (err = {max_p_err:.1e})")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("contact_benchmark.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()



if __name__ == "__main__":
    main()

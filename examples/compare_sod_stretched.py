import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_toro import exact_riemann_euler
from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D

def main():
    nx = 150
    tmax = 0.2
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)

    # 1. Uniform mesh (nx=150)
    mesh_uni = StaggeredMesh1D(nx=nx, xmin=0.0, xmax=1.0)
    sol_uni = StaggeredEulerSolver1D(mesh_uni, eos, cfl=0.45, bc_type="neumann")
    rho_u = np.where(mesh_uni.x_cell < 0.5, 1.0, 0.125)
    p_u = np.where(mesh_uni.x_cell < 0.5, 1.0, 0.1)
    u_u = np.zeros(nx + 1)
    e_u = eos.internal_energy(rho_u, p_u)
    rho_u, e_u, u_u, steps_u = sol_uni.run(rho_u, e_u, u_u, t_end=tmax)
    p_u = eos.pressure(rho_u, e_u)
    uc_u = 0.5 * (u_u[:-1] + u_u[1:])

    # 2. Stretched mesh clustered near contact & shock (x ~ 0.75, nx=150)
    mesh_str = StaggeredMesh1D.from_stretched(nx=nx, xmin=0.0, xmax=1.0, beta=3.5, center=0.75)
    sol_str = StaggeredEulerSolver1D(mesh_str, eos, cfl=0.45, bc_type="neumann")
    rho_s = np.where(mesh_str.x_cell < 0.5, 1.0, 0.125)
    p_s = np.where(mesh_str.x_cell < 0.5, 1.0, 0.1)
    u_s = np.zeros(nx + 1)
    e_s = eos.internal_energy(rho_s, p_s)
    rho_s, e_s, u_s, steps_s = sol_str.run(rho_s, e_s, u_s, t_end=tmax)
    p_s = eos.pressure(rho_s, e_s)
    uc_s = 0.5 * (u_s[:-1] + u_s[1:])

    # 3. Exact analytical solution
    x_fine = np.linspace(0.0, 1.0, 1000)
    rho_ex, u_ex, p_ex = exact_riemann_euler(
        x_fine, tmax, 0.5, 1.0, 0.0, 1.0, 0.125, 0.0, 0.1, gamma=gamma
    )

    print(f"Uniform mesh  : {steps_u} steps, dx = {mesh_uni.dx[0]:.5f}")
    print(f"Stretched mesh: {steps_s} steps, dx_min = {np.min(mesh_str.dx):.5f}, dx_max = {np.max(mesh_str.dx):.5f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"1D Sod Shock Tube: Uniform vs Stretched Mesh (nx={nx}, t={tmax})", fontsize=13)

    # Density
    axes[0, 0].plot(x_fine, rho_ex, "k-", lw=1.5, label="Exact")
    axes[0, 0].plot(mesh_uni.x_cell, rho_u, "b--o", ms=2.5, lw=1.0, label="Uniform")
    axes[0, 0].plot(mesh_str.x_cell, rho_s, "r-s", ms=2.5, lw=1.2, label="Stretched (x0=0.75)")
    axes[0, 0].set_title("Density ($\\rho$)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Velocity
    axes[0, 1].plot(x_fine, u_ex, "k-", lw=1.5, label="Exact")
    axes[0, 1].plot(mesh_uni.x_cell, uc_u, "b--o", ms=2.5, lw=1.0, label="Uniform")
    axes[0, 1].plot(mesh_str.x_cell, uc_s, "r-s", ms=2.5, lw=1.2, label="Stretched")
    axes[0, 1].set_title("Velocity ($u$)")
    axes[0, 1].grid(True, alpha=0.3)

    # Pressure
    axes[1, 0].plot(x_fine, p_ex, "k-", lw=1.5, label="Exact")
    axes[1, 0].plot(mesh_uni.x_cell, p_u, "b--o", ms=2.5, lw=1.0, label="Uniform")
    axes[1, 0].plot(mesh_str.x_cell, p_s, "r-s", ms=2.5, lw=1.2, label="Stretched")
    axes[1, 0].set_title("Pressure ($p$)")
    axes[1, 0].grid(True, alpha=0.3)

    # Local cell spacing dx(x)
    axes[1, 1].plot(mesh_uni.x_cell, mesh_uni.dx, "b--", lw=1.5, label="Uniform $\\Delta x$")
    axes[1, 1].plot(mesh_str.x_cell, mesh_str.dx, "r-", lw=1.8, label="Stretched $\\Delta x_i$")
    axes[1, 1].set_title("Local Cell Spacing ($\\Delta x_i$)")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_file = "sod_uniform_vs_stretched.png"
    plt.savefig(out_file, dpi=150)
    print(f"Saved comparison plot to {out_file}")
    plt.close(fig)

if __name__ == "__main__":
    main()

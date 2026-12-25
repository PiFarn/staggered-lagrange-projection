import os
import numpy as np
import matplotlib.pyplot as plt
from slp_solver import (
    StaggeredMesh1D,
    StaggeredMesh2D,
    IdealGasEOS,
    StaggeredEulerSolver1D,
    StaggeredEulerSolver2D,
)

def convergence_1d_advection():
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    resolutions = [40, 80, 160, 320, 640]
    errors_l1 = []
    dxs = []

    for nx in resolutions:
        mesh = StaggeredMesh1D(nx=nx, xmin=0.0, xmax=1.0)
        solver = StaggeredEulerSolver1D(mesh, eos, cfl=0.4, bc_type="periodic")
        rho0 = 1.0 + 0.3 * np.sin(2.0 * np.pi * mesh.x_cell)
        p0 = np.ones(nx)
        u0 = np.ones(nx + 1)
        e0 = eos.internal_energy(rho0, p0)

        rho_f, _, _, _ = solver.run(rho0.copy(), e0, u0, t_end=1.0)  # 1 full period
        err = float(np.sum(np.abs(rho_f - rho0) * mesh.dx))
        errors_l1.append(err)
        dxs.append(1.0 / nx)

    rates = [np.log(errors_l1[k] / errors_l1[k + 1]) / np.log(2.0) for k in range(len(resolutions) - 1)]
    print("1D Smooth Density Advection L1 errors:", [f"{e:.3e}" for e in errors_l1])
    print("1D Observed convergence rates        :", [f"{r:.2f}" for r in rates])
    return np.array(dxs), np.array(errors_l1), rates

def convergence_2d_vortex():
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    resolutions = [32, 64, 128, 256]
    errors_l1 = []
    dxs = []

    beta = 1.5
    for n in resolutions:
        mesh = StaggeredMesh2D(nx=n, ny=n, xmin=-5.0, xmax=5.0, ymin=-5.0, ymax=5.0)
        solver = StaggeredEulerSolver2D(mesh, eos, cfl=0.4, bc_type="periodic")

        def exact_state(xc, yc, xfx, yfx, xfy, yfy):
            r2_c = xc ** 2 + yc ** 2
            temp_c = 1.0 - ((gamma - 1.0) * beta ** 2 / (8.0 * gamma * np.pi ** 2)) * np.exp(1.0 - r2_c)
            rho = temp_c ** (1.0 / (gamma - 1.0))
            p = rho ** gamma

            r2_fx = xfx ** 2 + yfx ** 2
            ux = 1.0 - (beta / (2.0 * np.pi)) * np.exp(0.5 * (1.0 - r2_fx)) * yfx

            r2_fy = xfy ** 2 + yfy ** 2
            uy = 1.0 + (beta / (2.0 * np.pi)) * np.exp(0.5 * (1.0 - r2_fy)) * xfy
            return rho, p, ux, uy

        rho0, p0, ux0, uy0 = exact_state(
            mesh.X_cell, mesh.Y_cell, mesh.X_fx, mesh.Y_fx, mesh.X_fy, mesh.Y_fy
        )
        e0 = eos.internal_energy(rho0, p0)
        rho_f, _, _, _, _ = solver.run(rho0.copy(), e0, ux0, uy0, t_end=1.0)
        rho_ex, _, _, _ = exact_state(
            mesh.X_cell - 1.0, mesh.Y_cell - 1.0, mesh.X_fx - 1.0, mesh.Y_fx - 1.0, mesh.X_fy - 1.0, mesh.Y_fy - 1.0
        )
        vol = mesh.dy[:, None] * mesh.dx[None, :]
        err = float(np.sum(np.abs(rho_f - rho_ex) * vol)) / 100.0
        errors_l1.append(err)
        dxs.append(10.0 / n)

    rates = [np.log(errors_l1[k] / errors_l1[k + 1]) / np.log(2.0) for k in range(len(resolutions) - 1)]
    print("2D Isentropic Vortex L1 errors       :", [f"{e:.3e}" for e in errors_l1])
    print("2D Observed convergence rates        :", [f"{r:.2f}" for r in rates])
    return np.array(dxs), np.array(errors_l1), rates

def main():
    dx1, err1, r1 = convergence_1d_advection()
    dx2, err2, r2 = convergence_2d_vortex()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.suptitle("Mesh Convergence Analysis ($L^1$ Density Error)", fontsize=13)

    axes[0].loglog(dx1, err1, "bo-", lw=1.8, label=f"1D SLP (avg slope {np.mean(r1):.2f})")
    axes[0].loglog(dx1, err1[0] * (dx1 / dx1[0]) ** 1.0, "k--", lw=1.2, label="Order 1 ($\\mathcal{O}(\\Delta x)$)")
    axes[0].set_xlabel("Grid spacing $\\Delta x$")
    axes[0].set_ylabel("$L^1$ Error")
    axes[0].set_title("1D Smooth Density Wave (1 Period)")
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].loglog(dx2, err2, "rs-", lw=1.8, label=f"2D SLP (avg slope {np.mean(r2):.2f})")
    axes[1].loglog(dx2, err2[0] * (dx2 / dx2[0]) ** 1.0, "k--", lw=1.2, label="Order 1 ($\\mathcal{O}(\\Delta x)$)")
    axes[1].set_xlabel("Grid spacing $\\Delta x$")
    axes[1].set_ylabel("$L^1$ Error")
    axes[1].set_title("2D Convected Isentropic Vortex (t=1.0)")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    out = "results/mesh_convergence.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved convergence plot to {out}")

if __name__ == "__main__":
    main()

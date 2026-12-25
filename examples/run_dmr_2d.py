import os
import time
import numpy as np
import matplotlib.pyplot as plt
from slp_solver import StaggeredMesh2D, IdealGasEOS, StaggeredEulerSolver2D

def main():
    nx, ny = 320, 80
    tmax = 0.20
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=4.0, ymin=0.0, ymax=1.0)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=0.45, bc_type="neumann")

    # Oblique Mach 10 shock at 60 deg angle starting at x0 = 1/6
    x0 = 1.0 / 6.0
    cot60 = 1.0 / np.sqrt(3.0)
    rho_L, u_L, v_L, p_L = 8.0, 8.25 * np.cos(np.pi / 6.0), -8.25 * np.sin(np.pi / 6.0), 116.5
    rho_R, u_R, v_R, p_R = 1.4, 0.0, 0.0, 1.0

    cond_c = mesh.X_cell < x0 + mesh.Y_cell * cot60
    rho = np.where(cond_c, rho_L, rho_R)
    p = np.where(cond_c, p_L, p_R)
    e = eos.internal_energy(rho, p)

    ux = np.where(mesh.X_fx < x0 + mesh.Y_fx * cot60, u_L, u_R)
    uy = np.where(mesh.X_fy < x0 + mesh.Y_fy * cot60, v_L, v_R)

    print(f"Running 2D Double Mach Reflection ({nx}x{ny}, t={tmax})...")
    t0 = time.perf_counter()
    t = 0.0
    steps = 0
    while t < tmax - 1e-15:
        dt = solver.compute_dt(rho, e, ux, uy)
        if t + dt > tmax:
            dt = tmax - t
        solver.step(rho, e, ux, uy, dt=dt)
        t += dt
        steps += 1

        # Enforce exact post-shock inflow on left/top moving shock & reflecting wall on y=0 for x >= 1/6
        rho[:, 0] = rho_L
        p_col0 = np.full(ny, p_L)
        e[:, 0] = eos.internal_energy(rho[:, 0], p_col0)
        ux[:, 0] = u_L
        uy[:-1, 0] = v_L

        x_shock_top = x0 + (1.0 + 20.0 * t) * cot60
        top_L = mesh.x_cell < x_shock_top
        rho[-1, :] = np.where(top_L, rho_L, rho_R)
        e[-1, :] = eos.internal_energy(rho[-1, :], np.where(top_L, p_L, p_R))
        ux[-1, :] = np.where(mesh.x_face < x_shock_top, u_L, u_R)
        uy[-1, :] = np.where(top_L, v_L, v_R)

        # Reflecting wall along y = 0 for x >= 1/6, fixed post-shock state for x < 1/6
        bot_L = mesh.x_cell < x0
        rho[0, bot_L] = rho_L
        e[0, bot_L] = eos.internal_energy(rho[0, bot_L], np.full(np.sum(bot_L), p_L))
        ux[0, mesh.x_face < x0] = u_L
        uy[0, :] = np.where(bot_L, v_L, 0.0)

    elapsed = time.perf_counter() - t0
    print(f"Finished in {steps} steps ({elapsed:.2f} s)")

    fig, ax = plt.subplots(figsize=(12, 3.6))
    im = ax.pcolormesh(mesh.x_face, mesh.y_face, rho, cmap="turbo", shading="auto")
    ax.contour(mesh.X_cell, mesh.Y_cell, rho, levels=22, colors="k", linewidths=0.35, alpha=0.65)
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.set_title(f"2D Double Mach Reflection (Mach 10, {nx}x{ny}, t={tmax})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, label="Density ($\\rho$)", shrink=0.85)
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    out = "results/double_mach_reflection_2d.png"
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")

if __name__ == "__main__":
    main()

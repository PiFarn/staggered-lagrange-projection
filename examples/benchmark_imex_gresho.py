import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from slp_solver import (
    StaggeredMesh2D,
    IdealGasEOS,
    StaggeredEulerSolver2D,
    StaggeredEulerIMEXSolver2D,
)

def init_gresho(mesh: StaggeredMesh2D, eos: IdealGasEOS, mach: float):
    p0 = 1.0 / (eos.gamma * mach * mach)

    def u_theta(r):
        return np.where(r < 0.2, 5.0 * r, np.where(r < 0.4, 2.0 - 5.0 * r, 0.0))

    dx_fx, dy_fx = mesh.X_fx - 0.5, mesh.Y_fx - 0.5
    r_fx = np.hypot(dx_fx, dy_fx)
    ux = np.where(r_fx > 1e-14, -u_theta(r_fx) * dy_fx / np.maximum(r_fx, 1e-14), 0.0)

    dx_fy, dy_fy = mesh.X_fy - 0.5, mesh.Y_fy - 0.5
    r_fy = np.hypot(dx_fy, dy_fy)
    uy = np.where(r_fy > 1e-14, u_theta(r_fy) * dx_fy / np.maximum(r_fy, 1e-14), 0.0)

    r_c = np.hypot(mesh.X_cell - 0.5, mesh.Y_cell - 0.5)
    p = np.where(
        r_c < 0.2,
        p0 + 12.5 * r_c ** 2,
        np.where(
            r_c < 0.4,
            p0 + 12.5 * r_c ** 2 + 4.0 * (1.0 - 5.0 * r_c + np.log(5.0 * r_c)),
            p0 + 4.0 * np.log(2.0) - 2.0,
        ),
    )
    rho = np.ones((mesh.ny, mesh.nx))
    e = eos.internal_energy(rho, p)
    return rho, e, ux, uy, r_c

def cell_speed(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    uc = 0.5 * (ux[:, :-1] + ux[:, 1:])
    vc = 0.5 * (uy[:-1, :] + uy[1:, :])
    return np.hypot(uc, vc)

def main():
    parser = argparse.ArgumentParser(description="Benchmark IMEX vs Explicit on 2D Low-Mach Gresho Vortex.")
    parser.add_argument("--n", type=int, default=64, help="Grid resolution Nx=Ny (default: 64)")
    parser.add_argument("--mach", type=float, default=1e-3, help="Reference Mach number (default: 1e-3)")
    parser.add_argument("--tmax", type=float, default=0.5, help="Final physical time (default: 0.5)")
    parser.add_argument("--cfl", type=float, default=0.45, help="CFL number (default: 0.45)")
    args = parser.parse_args()

    eos = IdealGasEOS(gamma=1.4)
    mesh = StaggeredMesh2D(nx=args.n, ny=args.n, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)

    rho0, e0, ux0, uy0, r_c = init_gresho(mesh, eos, args.mach)
    spd0 = cell_speed(ux0, uy0)
    ek0 = float(np.sum(0.5 * rho0 * spd0 ** 2))

    # 1. Run Explicit Solver
    sol_exp = StaggeredEulerSolver2D(mesh, eos, cfl=args.cfl, bc_type="periodic")
    rho_e, e_e, ux_e, uy_e = rho0.copy(), e0.copy(), ux0.copy(), uy0.copy()
    t0 = time.perf_counter()
    steps_exp = 0
    t_cur = 0.0
    while t_cur < args.tmax - 1e-15:
        dt_chunk = min(0.02, args.tmax - t_cur)
        rho_e, e_e, ux_e, uy_e, s_c = sol_exp.run(rho_e, e_e, ux_e, uy_e, t_end=dt_chunk)
        steps_exp += s_c
        t_cur += dt_chunk
    time_exp = time.perf_counter() - t0
    spd_e = cell_speed(ux_e, uy_e)
    ek_e = float(np.sum(0.5 * rho_e * spd_e ** 2))

    # 2. Run IMEX Solver
    sol_imex = StaggeredEulerIMEXSolver2D(mesh, eos, cfl=args.cfl, bc_type="periodic")
    rho_i, e_i, ux_i, uy_i = rho0.copy(), e0.copy(), ux0.copy(), uy0.copy()
    t0 = time.perf_counter()
    rho_i, e_i, ux_i, uy_i, steps_imex = sol_imex.run(rho_i, e_i, ux_i, uy_i, t_end=args.tmax)
    time_imex = time.perf_counter() - t0
    spd_i = cell_speed(ux_i, uy_i)
    ek_i = float(np.sum(0.5 * rho_i * spd_i ** 2))

    speedup = time_exp / max(time_imex, 1e-9)
    print("=" * 68)
    print(f"2D Gresho Vortex Benchmark | Grid {args.n}x{args.n}, Mach = {args.mach:.1e}, t = {args.tmax}")
    print(f"Explicit Solver : {steps_exp:6d} steps | CPU = {time_exp:6.3f} s | Ek/Ek0 = {ek_e/ek0:.4f}")
    print(f"IMEX Solver     : {steps_imex:6d} steps | CPU = {time_imex:6.3f} s | Ek/Ek0 = {ek_i/ek0:.4f}")
    print(f"Speedup (IMEX vs Explicit) : {speedup:.1f}x")
    print("=" * 68)

    # 3. Comparative 2x2 Visual Plot
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
    fig.suptitle(
        f"Low-Mach Gresho Vortex (M={args.mach:.0e}, {args.n}x{args.n}, t={args.tmax}) — Speedup: {speedup:.1f}x",
        fontsize=13,
    )

    im0 = axes[0, 0].pcolormesh(mesh.x_face, mesh.y_face, spd0, cmap="viridis", shading="auto", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title("Initial Exact Velocity $|\\mathbf{u}|$ (t=0)")
    axes[0, 0].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].pcolormesh(mesh.x_face, mesh.y_face, spd_e, cmap="viridis", shading="auto", vmin=0.0, vmax=1.0)
    axes[0, 1].set_title(f"Explicit ({steps_exp} steps, {time_exp:.2f}s) — $E_k/E_{{k0}}={ek_e/ek0:.3f}$")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(im1, ax=axes[0, 1])

    im2 = axes[1, 0].pcolormesh(mesh.x_face, mesh.y_face, spd_i, cmap="viridis", shading="auto", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title(f"IMEX ({steps_imex} steps, {time_imex:.2f}s) — $E_k/E_{{k0}}={ek_i/ek0:.3f}$")
    axes[1, 0].set_aspect("equal")
    fig.colorbar(im2, ax=axes[1, 0])

    # Radial velocity profile u_theta(r)
    r_line = np.linspace(0.0, 0.5, 300)
    u_ex_line = np.where(r_line < 0.2, 5.0 * r_line, np.where(r_line < 0.4, 2.0 - 5.0 * r_line, 0.0))
    axes[1, 1].plot(r_line, u_ex_line, "k-", lw=1.8, label="Exact $u_\\theta(r)$")
    axes[1, 1].scatter(r_c.ravel(), spd_e.ravel(), s=2.0, alpha=0.35, color="royalblue", label="Explicit")
    axes[1, 1].scatter(r_c.ravel(), spd_i.ravel(), s=2.0, alpha=0.35, color="crimson", label="IMEX")
    axes[1, 1].set_xlim(0.0, 0.5)
    axes[1, 1].set_ylim(-0.05, 1.1)
    axes[1, 1].set_xlabel("Radius $r$")
    axes[1, 1].set_ylabel("Speed $|\\mathbf{u}|$")
    axes[1, 1].set_title("Radial Azimuthal Velocity Profile")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = f"benchmark_imex_gresho_M{args.mach:.0e}.png"
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved benchmark plot to {out_png}")

if __name__ == "__main__":
    main()

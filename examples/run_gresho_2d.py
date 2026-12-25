import argparse
import time
import numpy as np
import matplotlib.pyplot as plt

from slp_solver import StaggeredMesh2D, IdealGasEOS, StaggeredEulerSolver2D

def initialize_gresho_2d(
    mesh: StaggeredMesh2D, eos: IdealGasEOS, mach: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Initialize the 2D stationary Gresho vortex benchmark at a given Mach number.
    Matches tests/Gresho2D.py (Liska & Wendroff 2003 / Miczek et al. 2015).
    """
    u0 = 1.0
    rho0 = 1.0
    p0 = rho0 * u0 * u0 / (eos.gamma * mach * mach)

    r1, r2 = 0.2, 0.4

    # Cell-centered pressure and density
    r_cell = np.sqrt(mesh.X_cell**2 + mesh.Y_cell**2)
    p = np.where(
        r_cell < r1,
        p0 + 12.5 * r_cell**2,
        np.where(
            r_cell < r2,
            p0 + 12.5 * r_cell**2 + 4.0 * (1.0 - 5.0 * r_cell + np.log(r_cell / r1)),
            p0 - 2.0 + 4.0 * np.log(2.0),
        ),
    )
    rho = np.full((mesh.ny, mesh.nx), rho0, dtype=np.float64)
    e = eos.internal_energy(rho, p)

    # Face-centered normal velocities (ux on vertical faces, uy on horizontal faces)
    r_fx = np.sqrt(mesh.X_fx**2 + mesh.Y_fx**2)
    theta_fx = np.arctan2(mesh.Y_fx, mesh.X_fx)
    vel_theta_fx = np.where(
        r_fx < r1, 5.0 * r_fx, np.where(r_fx < r2, 2.0 - 5.0 * r_fx, 0.0)
    )
    ux = -vel_theta_fx * np.sin(theta_fx)

    r_fy = np.sqrt(mesh.X_fy**2 + mesh.Y_fy**2)
    theta_fy = np.arctan2(mesh.Y_fy, mesh.X_fy)
    vel_theta_fy = np.where(
        r_fy < r1, 5.0 * r_fy, np.where(r_fy < r2, 2.0 - 5.0 * r_fy, 0.0)
    )
    uy = vel_theta_fy * np.cos(theta_fy)

    return rho, e, ux, uy, rho0, p0

def main():
    parser = argparse.ArgumentParser(description="Run 2D Low-Mach Gresho Vortex benchmark.")
    parser.add_argument("--nx", type=int, default=120, help="Number of cells in X (default: 120)")
    parser.add_argument("--ny", type=int, default=120, help="Number of cells in Y (default: 120)")
    parser.add_argument("--mach", type=float, default=0.05, help="Peak Mach number (default: 0.05)")
    parser.add_argument("--tmax", type=float, default=0.2, help="Final simulation time (default: 0.2)")
    parser.add_argument("--cfl", type=float, default=0.45, help="CFL number (default: 0.45)")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive plot window")
    args = parser.parse_args()

    mesh = StaggeredMesh2D(
        nx=args.nx, ny=args.ny, xmin=-0.5, xmax=0.5, ymin=-0.5, ymax=0.5
    )
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=args.cfl, bc_type="periodic")

    rho, e, ux, uy, rho0, p0 = initialize_gresho_2d(mesh, eos, mach=args.mach)

    ux_init_cell = 0.5 * (ux[:, :-1] + ux[:, 1:])
    uy_init_cell = 0.5 * (uy[:-1, :] + uy[1:, :])
    ekin_init = float(np.sum(0.5 * rho * (ux_init_cell**2 + uy_init_cell**2)))

    print("=" * 65)
    print(f"Running 2D Gresho Vortex | {args.nx}x{args.ny}, Mach={args.mach}, tmax={args.tmax}")

    t0 = time.perf_counter()
    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=args.tmax)
    elapsed = time.perf_counter() - t0

    p = eos.pressure(rho, e)
    c = eos.sound_speed(rho, p)
    ux_cell = 0.5 * (ux[:, :-1] + ux[:, 1:])
    uy_cell = 0.5 * (uy[:-1, :] + uy[1:, :])
    vel_norm = np.sqrt(ux_cell**2 + uy_cell**2)
    mach_field = vel_norm / c

    ekin_final = float(np.sum(0.5 * rho * (ux_cell**2 + uy_cell**2)))
    ekin_ratio = ekin_final / ekin_init

    print(
        f"Completed in {n_steps} steps ({elapsed:.3f} s) | "
        f"Kinetic energy preserved: {ekin_ratio * 100:.2f}%"
    )

    # 2x2 visualization matching utils/PlotRes.py
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        f"2D Gresho Vortex (M={args.mach}, {args.nx}x{args.ny}, t={args.tmax}, Ekin={ekin_ratio*100:.1f}%)",
        fontsize=13,
    )

    im0 = axes[0, 0].pcolormesh(mesh.X_cell, mesh.Y_cell, rho / rho0, shading="auto", cmap="viridis")
    fig.colorbar(im0, ax=axes[0, 0])
    axes[0, 0].set_title("Normalized Density ($\\rho / \\rho_0$)")

    im1 = axes[0, 1].pcolormesh(mesh.X_cell, mesh.Y_cell, vel_norm, shading="auto", cmap="viridis")
    fig.colorbar(im1, ax=axes[0, 1])
    step_q = max(1, args.nx // 20)
    axes[0, 1].quiver(
        mesh.X_cell[::step_q, ::step_q],
        mesh.Y_cell[::step_q, ::step_q],
        ux_cell[::step_q, ::step_q],
        uy_cell[::step_q, ::step_q],
        color="white",
    )
    axes[0, 1].set_title("Velocity Magnitude & Field ($|u|$)")

    im2 = axes[1, 0].pcolormesh(mesh.X_cell, mesh.Y_cell, p / p0, shading="auto", cmap="viridis")
    fig.colorbar(im2, ax=axes[1, 0])
    axes[1, 0].set_title("Normalized Pressure ($p / p_0$)")

    im3 = axes[1, 1].pcolormesh(mesh.X_cell, mesh.Y_cell, mach_field, shading="auto", cmap="viridis")
    fig.colorbar(im3, ax=axes[1, 1])
    axes[1, 1].set_title("Local Mach Number ($|u| / c$)")

    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    out_file = f"gresho2d_M{str(args.mach).replace('.', '_')}_tmax_{args.tmax}.png"
    plt.savefig(out_file, dpi=150)
    print(f"Saved plot to {out_file}")
    if not args.no_show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()

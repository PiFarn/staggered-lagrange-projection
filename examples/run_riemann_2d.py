import argparse
import time
import numpy as np
import matplotlib.pyplot as plt

from slp_solver import StaggeredMesh2D, IdealGasEOS, StaggeredEulerSolver2D

# Classical 2D Riemann configurations from Lax & Liu (1998) / Liska & Wendroff (2003)
# Matching tests/Riemann2D.py and utils/PlotRes.py contour settings
# All 19 Classical 2D Riemann configurations from Lax & Liu (1998) / Liska & Wendroff (2003)
# Matching tests/Riemann2D.py
RIEMANN_2D_CASES = {
    1: {
        "name": "Riemann 2D Case 1 (Four Rarefactions)",
        "LU": (0.5197, (-0.7259, 0.0), 0.4),
        "RU": (1.0, (0.0, 0.0), 1.0),
        "LD": (0.1072, (-0.7259, -1.4045), 0.0439),
        "RD": (0.2579, (0.0, -1.4045), 0.15),
        "tmax": 0.2,
        "levels": 25,
    },
    2: {
        "name": "Riemann 2D Case 2 (Four Rarefactions Symmetric)",
        "LU": (0.5197, (-0.7259, 0.0), 0.4),
        "RU": (1.0, (0.0, 0.0), 1.0),
        "LD": (1.0, (-0.7259, -0.7259), 1.0),
        "RD": (0.5197, (0.0, -0.7259), 0.4),
        "tmax": 0.2,
        "levels": 25,
    },
    3: {
        "name": "Riemann 2D Case 3 (Four Shocks)",
        "LU": (0.5323, (1.206, 0.0), 0.3),
        "RU": (1.5, (0.0, 0.0), 1.5),
        "LD": (0.138, (1.206, 1.206), 0.029),
        "RD": (0.5323, (0.0, 1.206), 0.3),
        "tmax": 0.3,
        "levels": np.arange(0.16, 1.71, 0.05),
    },
    4: {
        "name": "Riemann 2D Case 4 (Four Shocks Symmetric)",
        "LU": (0.5065, (0.8939, 0.0), 0.35),
        "RU": (1.1, (0.0, 0.0), 1.1),
        "LD": (1.1, (0.8939, 0.8939), 1.1),
        "RD": (0.5065, (0.0, 0.8939), 0.35),
        "tmax": 0.25,
        "levels": np.arange(0.52, 1.92, 0.05),
    },
    5: {
        "name": "Riemann 2D Case 5 (Four Contact Discontinuities)",
        "LU": (2.0, (-0.75, 0.5), 1.0),
        "RU": (1.0, (-0.75, -0.5), 1.0),
        "LD": (1.0, (0.75, 0.5), 1.0),
        "RD": (3.0, (0.75, -0.5), 1.0),
        "tmax": 0.23,
        "levels": 25,
    },
    6: {
        "name": "Riemann 2D Case 6 (Four Contacts Spiral)",
        "LU": (2.0, (0.75, 0.5), 1.0),
        "RU": (1.0, (0.75, -0.5), 1.0),
        "LD": (1.0, (-0.75, 0.5), 1.0),
        "RD": (3.0, (-0.75, -0.5), 1.0),
        "tmax": 0.3,
        "levels": np.arange(0.25, 3.05, 0.1),
    },
    7: {
        "name": "Riemann 2D Case 7 (Two Rarefactions + Two Contacts)",
        "LU": (0.5197, (-0.6259, 0.1), 0.4),
        "RU": (1.0, (0.1, 0.1), 1.0),
        "LD": (0.8, (0.1, 0.1), 0.4),
        "RD": (0.5197, (0.1, -0.6259), 0.4),
        "tmax": 0.25,
        "levels": 25,
    },
    8: {
        "name": "Riemann 2D Case 8 (Two Rarefactions + Two Contacts)",
        "LU": (1.0, (-0.6259, 0.1), 1.0),
        "RU": (0.5197, (0.1, 0.1), 0.4),
        "LD": (0.8, (0.1, 0.1), 1.0),
        "RD": (1.0, (0.1, -0.6259), 1.0),
        "tmax": 0.25,
        "levels": 25,
    },
    9: {
        "name": "Riemann 2D Case 9 (Two Rarefactions + Two Contacts)",
        "LU": (2.0, (0.0, -0.3), 1.0),
        "RU": (1.0, (0.0, 0.3), 1.4),
        "LD": (1.039, (0.0, -0.8133), 0.4),
        "RD": (0.5197, (0.0, -0.4259), 0.4),
        "tmax": 0.3,
        "levels": 25,
    },
    10: {
        "name": "Riemann 2D Case 10 (Two Rarefactions + Two Contacts)",
        "LU": (0.5, (0.0, 0.6076), 1.0),
        "RU": (1.0, (0.0, 0.4297), 1.0),
        "LD": (0.2281, (0.0, -0.6076), 0.3333),
        "RD": (0.4562, (0.0, -0.4297), 0.3333),
        "tmax": 0.15,
        "levels": 25,
    },
    11: {
        "name": "Riemann 2D Case 11 (Shock + Rarefaction + Two Contacts)",
        "LU": (0.5313, (0.8276, 0.0), 0.4),
        "RU": (1.0, (0.1, 0.0), 1.0),
        "LD": (0.8, (0.1, 0.0), 0.4),
        "RD": (0.5313, (0.1, 0.7276), 0.4),
        "tmax": 0.3,
        "levels": 25,
    },
    12: {
        "name": "Riemann 2D Case 12 (Two Shocks + Two Contacts)",
        "LU": (1.0, (0.7276, 0.0), 1.0),
        "RU": (0.5313, (0.0, 0.0), 0.4),
        "LD": (0.8, (0.0, 0.0), 1.0),
        "RD": (1.0, (0.0, 0.7276), 1.0),
        "tmax": 0.25,
        "levels": np.arange(0.54, 1.70, 0.04),
    },
    13: {
        "name": "Riemann 2D Case 13 (Two Shocks + Two Contacts)",
        "LU": (2.0, (0.0, 0.3), 1.0),
        "RU": (1.0, (0.0, -0.3), 1.0),
        "LD": (1.0625, (0.0, 0.8145), 0.4),
        "RD": (0.5313, (0.0, 0.7276), 0.4),
        "tmax": 0.3,
        "levels": 25,
    },
    14: {
        "name": "Riemann 2D Case 14 (Two Shocks + Two Contacts)",
        "LU": (1.0, (0.0, -1.2172), 8.0),
        "RU": (2.0, (0.0, -0.5606), 8.0),
        "LD": (0.4736, (0.0, 1.2172), 2.6667),
        "RD": (0.9474, (0.0, 1.1606), 2.6667),
        "tmax": 0.1,
        "levels": 25,
    },
    15: {
        "name": "Riemann 2D Case 15 (Shock + Rarefaction + Two Contacts)",
        "LU": (0.5197, (-0.6259, -0.3), 0.4),
        "RU": (1.0, (0.1, -0.3), 1.0),
        "LD": (0.8, (0.1, -0.3), 0.4),
        "RD": (0.5313, (0.1, 0.4276), 0.4),
        "tmax": 0.2,
        "levels": np.arange(0.43, 0.99, 0.02),
    },
    16: {
        "name": "Riemann 2D Case 16 (Shock + Rarefaction + Two Contacts)",
        "LU": (1.0222, (-0.6259, 0.1), 1.0),
        "RU": (0.5313, (0.1, 0.1), 0.4),
        "LD": (0.8, (0.1, 0.1), 1.0),
        "RD": (1.0, (0.1, 0.8276), 1.0),
        "tmax": 0.2,
        "levels": 25,
    },
    17: {
        "name": "Riemann 2D Case 17 (Shock + Rarefaction + Two Contacts)",
        "LU": (2.0, (0.0, -0.3), 1.0),
        "RU": (1.0, (0.0, -0.4), 1.0),
        "LD": (1.0625, (0.0, 0.2145), 0.4),
        "RD": (0.5197, (0.0, -1.1259), 0.4),
        "tmax": 0.3,
        "levels": np.arange(0.53, 1.98, 0.05),
    },
    18: {
        "name": "Riemann 2D Case 18 (Shock + Rarefaction + Two Contacts)",
        "LU": (2.0, (0.0, -0.3), 1.0),
        "RU": (1.0, (0.0, 1.0), 1.0),
        "LD": (1.0625, (0.0, 0.2145), 0.4),
        "RD": (0.5197, (0.0, 0.2741), 0.4),
        "tmax": 0.2,
        "levels": 25,
    },
    19: {
        "name": "Riemann 2D Case 19 (Shock + Rarefaction + Two Contacts)",
        "LU": (2.0, (0.0, -0.3), 1.0),
        "RU": (1.0, (0.0, 0.3), 1.0),
        "LD": (1.0625, (0.0, 0.2145), 0.4),
        "RD": (0.5197, (0.0, -0.4259), 0.4),
        "tmax": 0.3,
        "levels": 25,
    },
}


def run_case(case_id: int, nx: int, ny: int, cfl: float, show_plot: bool) -> None:
    if case_id not in RIEMANN_2D_CASES:
        raise ValueError(f"Unsupported Riemann 2D case: {case_id}. Available: {list(RIEMANN_2D_CASES)}")

    cfg = RIEMANN_2D_CASES[case_id]
    rho_lu, vel_lu, p_lu = cfg["LU"]
    rho_ru, vel_ru, p_ru = cfg["RU"]
    rho_ld, vel_ld, p_ld = cfg["LD"]
    rho_rd, vel_rd, p_rd = cfg["RD"]
    tmax = cfg["tmax"]

    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=cfl, bc_type="neumann")

    mid_x, mid_y = 0.5, 0.5

    # Cell-centered density and pressure
    left_c = mesh.X_cell < mid_x
    bottom_c = mesh.Y_cell < mid_y
    rho = np.where(
        left_c,
        np.where(bottom_c, rho_ld, rho_lu),
        np.where(bottom_c, rho_rd, rho_ru),
    )
    p = np.where(
        left_c,
        np.where(bottom_c, p_ld, p_lu),
        np.where(bottom_c, p_rd, p_ru),
    )
    e = eos.internal_energy(rho, p)

    # Face-centered normal velocities
    left_fx = mesh.X_fx < mid_x
    bottom_fx = mesh.Y_fx < mid_y
    ux = np.where(
        left_fx,
        np.where(bottom_fx, vel_ld[0], vel_lu[0]),
        np.where(bottom_fx, vel_rd[0], vel_ru[0]),
    )

    left_fy = mesh.X_fy < mid_x
    bottom_fy = mesh.Y_fy < mid_y
    uy = np.where(
        left_fy,
        np.where(bottom_fy, vel_ld[1], vel_lu[1]),
        np.where(bottom_fy, vel_rd[1], vel_ru[1]),
    )

    print("=" * 65)
    print(f"Running {cfg['name']} | {nx}x{ny}, CFL={cfl}, tmax={tmax}")

    t0 = time.perf_counter()
    rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=tmax)
    elapsed = time.perf_counter() - t0
    print(f"Finished in {n_steps} steps ({elapsed:.3f} s)", flush=True)

    p_final = eos.pressure(rho, e)
    ux_cell = 0.5 * (ux[:, :-1] + ux[:, 1:])
    uy_cell = 0.5 * (uy[:-1, :] + uy[1:, :])
    vel_norm = np.sqrt(ux_cell**2 + uy_cell**2)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"{cfg['name']} ({nx}x{ny}, CFL={cfl}, t={tmax})", fontsize=13)

    im0 = axes[0, 0].pcolormesh(mesh.X_cell, mesh.Y_cell, rho, shading="auto", cmap="viridis")
    fig.colorbar(im0, ax=axes[0, 0])

    axes[0, 0].contour(
        mesh.X_cell, mesh.Y_cell, rho, levels=cfg["levels"], colors="black", linewidths=0.5
    )


    axes[0, 0].set_title("Density ($\\rho$)")



    im1 = axes[0, 1].pcolormesh(mesh.X_cell, mesh.Y_cell, vel_norm, shading="auto", cmap="viridis")
    fig.colorbar(im1, ax=axes[0, 1])
    step_q = max(1, nx // 20)
    axes[0, 1].quiver(
        mesh.X_cell[::step_q, ::step_q],
        mesh.Y_cell[::step_q, ::step_q],
        ux_cell[::step_q, ::step_q],
        uy_cell[::step_q, ::step_q],
        color="white",
    )
    axes[0, 1].set_title("Velocity Magnitude ($|u|$)")

    im2 = axes[1, 0].pcolormesh(mesh.X_cell, mesh.Y_cell, p_final, shading="auto", cmap="viridis")
    fig.colorbar(im2, ax=axes[1, 0])
    axes[1, 0].set_title("Pressure ($p$)")

    im3 = axes[1, 1].pcolormesh(mesh.X_cell, mesh.Y_cell, e, shading="auto", cmap="viridis")
    fig.colorbar(im3, ax=axes[1, 1])
    axes[1, 1].set_title("Specific Internal Energy ($e$)")

    for ax in axes.flat:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    plt.tight_layout()
    out_file = f"riemann2d_case{case_id}_{nx}x{ny}_cfl_{cfl}_tmax_{tmax}.png"
    plt.savefig(out_file, dpi=150)
    print(f"Saved plot to {out_file}")
    if show_plot:
        plt.show()
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Run 2D Riemann benchmark problems.")
    parser.add_argument(
        "-n", "--nums", type=int, nargs="+", default=[3, 12],
        help="Case numbers to run (3, 4, 11, 12). Default: 3 12"
    )
    parser.add_argument("--nx", type=int, default=200, help="Cells in X (default: 200)")
    parser.add_argument("--ny", type=int, default=200, help="Cells in Y (default: 200)")
    parser.add_argument("--cfl", type=float, default=0.5, help="CFL number (default: 0.5)")
    parser.add_argument("--no-show", action="store_true", help="Do not open plot windows")
    args = parser.parse_args()

    for num in args.nums:
        run_case(num, nx=args.nx, ny=args.ny, cfl=args.cfl, show_plot=not args.no_show)

if __name__ == "__main__":
    main()

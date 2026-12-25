import argparse
import time
import numpy as np
import matplotlib.pyplot as plt

from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D
from slp_solver.exact_riemann import exact_riemann_euler


# Benchmark suite from E. F. Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics"
# Matching tests/Toro.py and tests/test.ini settings
TORO_TESTS = {
    1: {
        "name": "Toro 1 (Modified Sod Shock Tube)",
        "WL": (1.0, 0.75, 1.0),
        "WR": (0.125, 0.0, 0.1),
        "x0": 0.3,
        "tmax": 0.2,
        "cfl": 0.45,
        "nx": 500,
    },
    2: {
        "name": "Toro 2 (123 Problem - Strong Double Rarefaction)",
        "WL": (1.0, -2.0, 0.4),
        "WR": (1.0, 2.0, 0.4),
        "x0": 0.5,
        "tmax": 0.15,
        "cfl": 0.1,
        "nx": 500,
    },
    3: {
        "name": "Toro 3 (Left Woodward-Colella Blast Wave)",
        "WL": (1.0, 0.0, 1000.0),
        "WR": (1.0, 0.0, 0.01),
        "x0": 0.5,
        "tmax": 0.012,
        "cfl": 0.1,
        "nx": 500,
    },
    4: {
        "name": "Toro 4 (Collision of Two Strong Shocks)",
        "WL": (5.99924, 19.5975, 460.894),
        "WR": (5.99242, -6.19633, 46.095),
        "x0": 0.4,
        "tmax": 0.035,
        "cfl": 0.1,
        "nx": 500,
    },
    5: {
        "name": "Toro 5 (Stationary Contact / High-Energy Shock)",
        "WL": (1.0, -19.5975, 1000.0),
        "WR": (1.0, -19.59745, 0.01),
        "x0": 0.8,
        "tmax": 0.012,
        "cfl": 0.1,
        "nx": 500,
    },
    6: {
        "name": "Toro 6 (Stationary Contact Discontinuity)",
        "WL": (1.4, 0.0, 1.0),
        "WR": (1.0, 0.0, 1.0),
        "x0": 0.5,
        "tmax": 2.0,
        "cfl": 0.1,
        "nx": 500,
    },
    7: {
        "name": "Toro 7 (Slowly Moving Contact Discontinuity)",
        "WL": (1.4, 0.1, 1.0),
        "WR": (1.0, 0.1, 1.0),
        "x0": 0.5,
        "tmax": 2.0,
        "cfl": 0.1,
        "nx": 500,
    },
}


def run_toro_case(test_id: int, nx: int = 500, cfl :float = 0.45, save_plot: bool = True, show_plot: bool = True) -> None:

    if test_id not in TORO_TESTS:
        raise ValueError(f"Unknown Toro test ID: {test_id}. Choose between 1 and 7.")

    cfg = TORO_TESTS[test_id]
    rho_l, u_l, p_l = cfg["WL"]
    rho_r, u_r, p_r = cfg["WR"]
    x0 = cfg["x0"]
    tmax = cfg["tmax"]
    # cfl = cfg["cfl"]
    cfl = cfl if cfl is not None else cfg["cfl"]
    gamma = 1.4

    print("=" * 65)
    print(f"Running {cfg['name']} | nx={nx}, CFL={cfl}, tmax={tmax}")

    mesh = StaggeredMesh1D(nx=nx, xmin=0.0, xmax=1.0)
    eos = IdealGasEOS(gamma=gamma)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=cfl, bc_type="neumann")

    # Initialize cell-centered thermodynamic variables and face-centered velocity
    rho = np.where(mesh.x_cell < x0, rho_l, rho_r)
    p = np.where(mesh.x_cell < x0, p_l, p_r)
    u = np.where(mesh.x_face < x0, u_l, u_r)
    e = eos.internal_energy(rho, p)

    t0 = time.perf_counter()
    rho, e, u, n_steps = solver.run(rho, e, u, t_end=tmax)
    elapsed = time.perf_counter() - t0

    p_num = eos.pressure(rho, e)
    u_num = 0.5 * (u[:-1] + u[1:])

    # Compute exact analytical Riemann solution
    rho_ex, u_ex, p_ex = exact_riemann_euler(
        mesh.x_cell, tmax, x0, rho_l, u_l, p_l, rho_r, u_r, p_r, gamma=gamma
    )
    e_ex = eos.internal_energy(rho_ex, p_ex)

    # Compute L1 relative errors
    l1_rho = np.mean(np.abs(rho - rho_ex)) / np.mean(np.abs(rho_ex))
    l1_p = np.mean(np.abs(p_num - p_ex)) / np.mean(np.abs(p_ex))
    print(
        f"Finished in {n_steps} steps ({elapsed * 1e3:.2f} ms) | "
        f"Rel L1 Error -> rho: {l1_rho:.3e}, p: {l1_p:.3e}"
    )

    # 2x2 subplot layout matching utils/PlotRes.py
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"{cfg['name']} (nx={nx}, CFL={cfl}, t={tmax})", fontsize=13)

    plots = [
        (axes[0, 0], rho_ex, rho, "Density ($\\rho$)", "b-"),
        (axes[0, 1], u_ex, u_num, "Velocity ($u$)", "r-"),
        (axes[1, 0], p_ex, p_num, "Pressure ($p$)", "g-"),
        (axes[1, 1], e_ex, e, "Specific Internal Energy ($e$)", "m-"),
    ]

    for ax, exact_val, num_val, title, style in plots:
        ax.plot(mesh.x_cell, exact_val, "k--", lw=1.4, label="Exact Riemann")
        ax.plot(mesh.x_cell, num_val, style, lw=1.5, label=f"SLP ({nx} cells)")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    for ax, y_data in zip(axes.flat, [rho, u_num, p_num, e]):
        ymin, ymax = float(np.min(y_data)), float(np.max(y_data))
        if ymax - ymin < 1e-6:
            mid = 0.5 * (ymin + ymax)
            ax.set_ylim(mid - 0.05, mid + 0.05)


    plt.tight_layout()
    if save_plot:
        out_name = f"toro_{test_id}_cfl_{cfl}_tmax_{tmax}.png"
        plt.savefig(out_name, dpi=150)
        print(f"Saved figure to {out_name}")
    if show_plot:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run Toro 1D Euler Riemann benchmarks (Tests 1-7).")
    parser.add_argument(
        "-n",
        "--nums",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7],
        choices=[1, 2, 3, 4, 5, 6, 7],
        help="Toro test numbers to run (default: 1 2 3 4 5 6 7)",
    )
    parser.add_argument(
        "--nx",
        type=int,
        default=500,
        help="Number of spatial cells (default: 500)",
    )
    parser.add_argument(
        "--cfl",
        type=float,
        default=None,
        help="CFL (default: 0.45)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without displaying interactive matplotlib windows",
    )
    args = parser.parse_args()

    for num in args.nums:
        run_toro_case(num, nx=args.nx, cfl=args.cfl, show_plot=not args.no_show)


if __name__ == "__main__":
    main()

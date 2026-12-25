import argparse
import time
import numpy as np
import matplotlib.pyplot as plt

from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_toro import exact_riemann_euler

# 1D Isentropic Riemann Benchmarks from Riemann1D.py:
# - Test 1 & 2: Herbin, Latché, Nguyen (ESAIM: Proc. 2013, Vol. 40, pp. 83-102)
# - Test 3, 4 & 5: Chalons, Coulombel (hal-01838843, 2018)
RIEMANN_1D_CASES = {
    1: {
        "name": "Riemann 1D Test 1 (Herbin-Latché-Nguyen)",
        "rhoL": 1.0,
        "velL": 5.0,
        "rhoR": 10.0,
        "velR": 7.5,
        "xd": 0.5,
        "tmax": 0.025,
        "xmin": 0.0,
        "xmax": 1.0,
        "gamma": 2.0,
        "k": 1.0,
    },
    2: {
        "name": "Riemann 1D Test 2 (Herbin-Latché-Nguyen Shifted)",
        "rhoL": 1.0,
        "velL": 5.0 - 3.148,
        "rhoR": 10.0,
        "velR": 7.5 - 3.148,
        "xd": 0.5,
        "tmax": 0.025,
        "xmin": 0.0,
        "xmax": 1.0,
        "gamma": 2.0,
        "k": 1.0,
    },
    3: {
        "name": "Riemann 1D Test 3 (Chalons-Coulombel Shock-Shock)",
        "rhoL": 1.0,
        "velL": 1.0,
        "rhoR": 2.0,
        "velR": 0.5,
        "xd": 0.3,
        "tmax": 0.25,
        "xmin": -0.2,
        "xmax": 0.8,
        "gamma": 1.6,
        "k": (1.6 - 1.0) ** 2 / (4.0 * 1.6),
    },
    4: {
        "name": "Riemann 1D Test 4 (Chalons-Coulombel Rarefaction-Rarefaction)",
        "rhoL": 0.5,
        "velL": -0.5,
        "rhoR": 1.0,
        "velR": -0.2,
        "xd": -0.2,
        "tmax": 0.25,
        "xmin": -0.7,
        "xmax": 0.3,
        "gamma": 1.6,
        "k": (1.6 - 1.0) ** 2 / (4.0 * 1.6),
    },
    5: {
        "name": "Riemann 1D Test 5 (Chalons-Coulombel Rarefaction-Shock)",
        "rhoL": 1.0,
        "velL": -0.5,
        "rhoR": 0.5,
        "velR": -0.5,
        "xd": -0.2,
        "tmax": 0.25,
        "xmin": -0.7,
        "xmax": 0.3,
        "gamma": 1.6,
        "k": (1.6 - 1.0) ** 2 / (4.0 * 1.6),
    },
}


def run_test(num: int, nbcells_list: list[int], cfl: float, show_plot: bool) -> None:
    if num not in RIEMANN_1D_CASES:
        raise ValueError(f"Unsupported Riemann 1D test: {num}. Choose between 1 and 5.")

    cfg = RIEMANN_1D_CASES[num]
    gamma = cfg["gamma"]
    k = cfg["k"]
    tmax = cfg["tmax"]

    print("=" * 65)
    print(f"Starting {cfg['name']} | CFL={cfl}, tmax={tmax}, grids={nbcells_list}")

    base_colors = ["g", "b", "c", "y", "m"]
    color_map = []
    if len(nbcells_list) > 1:
        color_map = base_colors[0 : max(len(nbcells_list) - 2, 1)]
    color_map.extend(["r", "b"])
    color_map = color_map[: len(nbcells_list)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"{cfg['name']} (CFL={cfl}, t={tmax})", fontsize=13)

    titles = [
        ("Density ($\\rho$)", r"$\rho \ (kg/m^3)$"),
        ("Velocity ($u$)", r"$u \ (m/s)$"),
        ("Pressure ($p$)", r"$p \ (Pa)$"),
        ("Internal Energy ($e$)", r"$e \ (J/kg)$"),
    ]

    # Compute exact analytical Riemann solution on a fine grid
    x_exact = np.linspace(cfg["xmin"], cfg["xmax"], 2000)
    eos_ex = IdealGasEOS(gamma=gamma)
    pL = k * (cfg["rhoL"] ** gamma)
    pR = k * (cfg["rhoR"] ** gamma)
    rho_ex, u_ex, p_ex = exact_riemann_euler(
        x_exact, tmax, cfg["xd"], cfg["rhoL"], cfg["velL"], pL, cfg["rhoR"], cfg["velR"], pR, gamma=gamma
    )
    e_ex = eos_ex.internal_energy(rho_ex, p_ex)
    for ax, exact_field in zip(axes.flat, [rho_ex, u_ex, p_ex, e_ex]):
        ax.plot(x_exact, exact_field, "k--", lw=1.4, label="Exact Riemann")

    for idx, nx in enumerate(nbcells_list):
        mesh = StaggeredMesh1D(nx=nx, xmin=cfg["xmin"], xmax=cfg["xmax"])
        eos = IdealGasEOS(gamma=gamma)
        solver = StaggeredEulerSolver1D(mesh, eos, cfl=cfl, bc_type="neumann")

        rho = np.where(mesh.x_cell < cfg["xd"], cfg["rhoL"], cfg["rhoR"])
        u = np.where(mesh.x_face < cfg["xd"], cfg["velL"], cfg["velR"])
        p_init = k * np.power(rho, gamma)
        e = eos.internal_energy(rho, p_init)

        t0 = time.perf_counter()
        rho, e, u, n_steps = solver.run(rho, e, u, t_end=tmax)
        elapsed = time.perf_counter() - t0

        p = eos.pressure(rho, e)
        u_cell = 0.5 * (u[:-1] + u[1:])
        print(f"  nx={nx:4d}: finished in {n_steps:5d} steps ({elapsed * 1e3:6.2f} ms)")

        fields = [rho, u_cell, p, e]
        for ax, field in zip(axes.flat, fields):
            ax.plot(mesh.x_cell, field, color=color_map[idx], lw=1.5, label=f"{nx} cells")

    for ax, (title, ylabel) in zip(axes.flat, titles):
        ax.set_title(title)
        ax.set_xlabel(r"$x \ (m)$")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    plt.tight_layout()
    out_file = f"riemann1d_test{num}_cfl_{cfl}_tmax_{tmax}.png"
    plt.savefig(out_file, dpi=150)
    print(f"Saved plot to {out_file}")
    if show_plot:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run 1D Isentropic Riemann benchmarks (Tests 1-5).")
    parser.add_argument(
        "-n",
        "--nums",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        choices=[1, 2, 3, 4, 5],
        help="Test numbers to run (default: 1 2 3 4 5)",
    )
    parser.add_argument(
        "--nbcells",
        type=int,
        nargs="+",
        default=[200, 400, 800],
        help="List of grid resolutions to overlay (default: 200 400 800)",
    )
    parser.add_argument("--cfl", type=float, default=0.45, help="CFL number (default: 0.45)")
    parser.add_argument("--no-show", action="store_true", help="Do not open plot windows")
    args = parser.parse_args()

    for num in args.nums:
        run_test(num, nbcells_list=args.nbcells, cfl=args.cfl, show_plot=not args.no_show)


if __name__ == "__main__":
    main()

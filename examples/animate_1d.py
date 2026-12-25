import argparse
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_toro import TORO_TESTS, exact_riemann_euler
from run_riemann_1d import RIEMANN_1D_CASES
from slp_solver import StaggeredMesh1D, IdealGasEOS, StaggeredEulerSolver1D

def main():
    parser = argparse.ArgumentParser(description="Animate 1D Toro (1-7) and Isentropic Riemann (1-5) tests.")
    parser.add_argument("--suite", choices=["toro", "riemann1d", "sod", "lax", "contact"], default="toro", help="Test suite (default: toro)")
    parser.add_argument("-n", "--num", type=int, default=1, help="Case number (1-7 for toro, 1-5 for riemann1d)")
    parser.add_argument("--nx", type=int, default=500, help="Number of cells (default: 500)")
    parser.add_argument("--cfl", type=float, default=None, help="CFL number (default: suite/case default)")
    parser.add_argument("--frames", type=int, default=60, help="Number of animation frames (default: 60)")
    parser.add_argument("--fps", type=int, default=15, help="Frames per second (default: 15)")
    args = parser.parse_args()

    if args.suite == "toro":
        if args.num not in TORO_TESTS:
            raise ValueError("Choose --num between 1 and 7 for toro.")
        cfg = TORO_TESTS[args.num]
        xmin, xmax, x0, tmax = 0.0, 1.0, cfg["x0"], cfg["tmax"]
        rho_l, u_l, p_l = cfg["WL"]
        rho_r, u_r, p_r = cfg["WR"]
        gamma = 1.4
        cfl = args.cfl if args.cfl is not None else cfg["cfl"]
        title = cfg["name"]
    elif args.suite == "riemann1d":
        if args.num not in RIEMANN_1D_CASES:
            raise ValueError("Choose --num between 1 and 5 for riemann1d.")
        cfg = RIEMANN_1D_CASES[args.num]
        xmin, xmax, x0, tmax = cfg["xmin"], cfg["xmax"], cfg["xd"], cfg["tmax"]
        gamma, k = cfg["gamma"], cfg["k"]
        rho_l, u_l, p_l = cfg["rhoL"], cfg["velL"], k * (cfg["rhoL"] ** gamma)
        rho_r, u_r, p_r = cfg["rhoR"], cfg["velR"], k * (cfg["rhoR"] ** gamma)
        cfl = args.cfl if args.cfl is not None else 0.45
        title = cfg["name"]
    elif args.suite == "sod":
        xmin, xmax, x0, tmax, gamma = 0.0, 1.0, 0.5, 0.2, 1.4
        rho_l, u_l, p_l = 1.0, 0.0, 1.0
        rho_r, u_r, p_r = 0.125, 0.0, 0.1
        cfl = args.cfl if args.cfl is not None else 0.45
        title = "1D Sod Shock Tube"
    elif args.suite == "lax":
        xmin, xmax, x0, tmax, gamma = 0.0, 1.0, 0.5, 0.14, 1.4
        rho_l, u_l, p_l = 0.445, 0.698, 3.528
        rho_r, u_r, p_r = 0.5, 0.0, 0.571
        cfl = args.cfl if args.cfl is not None else 0.45
        title = "1D Lax Shock Tube"
    else:  # contact
        xmin, xmax, x0, tmax, gamma = 0.0, 1.0, 0.25, 1.0, 1.4
        rho_l, u_l, p_l = 1.0, 1.0, 1.0
        rho_r, u_r, p_r = 0.125, 1.0, 1.0
        cfl = args.cfl if args.cfl is not None else 0.45
        title = "1D Isolated Moving Contact (Periodic)"

    bc_type = "periodic" if args.suite == "contact" else "neumann"
    mesh = StaggeredMesh1D(nx=args.nx, xmin=xmin, xmax=xmax)
    eos = IdealGasEOS(gamma=gamma)
    solver = StaggeredEulerSolver1D(mesh, eos, cfl=cfl, bc_type=bc_type)

    if args.suite == "contact":
        rho = np.where((mesh.x_cell > 0.25) & (mesh.x_cell < 0.75), 1.0, 0.125)
        p = np.ones(args.nx)
        u = np.ones(args.nx + 1)
    else:
        rho = np.where(mesh.x_cell < x0, rho_l, rho_r)
        p = np.where(mesh.x_cell < x0, p_l, p_r)
        u = np.where(mesh.x_face < x0, u_l, u_r)
    e = eos.internal_energy(rho, p)

    times = np.linspace(0.0, tmax, args.frames + 1)
    snaps_num = [(rho.copy(), 0.5 * (u[:-1] + u[1:]), p.copy(), e.copy())]
    snaps_ex = [(rho.copy(), 0.5 * (u[:-1] + u[1:]), p.copy(), e.copy())]

    print(f"Computing {title} ({args.nx} cells, CFL={cfl}, {args.frames} frames)...")
    t0 = time.perf_counter()
    for idx in range(1, args.frames + 1):
        dt_chunk = times[idx] - times[idx - 1]
        rho, e, u, _ = solver.run(rho, e, u, t_end=dt_chunk)
        p_num = eos.pressure(rho, e)
        u_num = 0.5 * (u[:-1] + u[1:])
        snaps_num.append((rho.copy(), u_num, p_num, e.copy()))

        if args.suite == "contact":
            x_shift = (mesh.x_cell - times[idx]) % 1.0
            rho_ex = np.where((x_shift > 0.25) & (x_shift < 0.75), 1.0, 0.125)
            u_ex = np.ones_like(mesh.x_cell)
            p_ex = np.ones_like(mesh.x_cell)
        else:
            rho_ex, u_ex, p_ex = exact_riemann_euler(
                mesh.x_cell, times[idx], x0, rho_l, u_l, p_l, rho_r, u_r, p_r, gamma=gamma
            )
        snaps_ex.append((rho_ex, u_ex, p_ex, eos.internal_energy(rho_ex, p_ex)))
    print(f"Done in {time.perf_counter() - t0:.2f} s. Rendering GIF...")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    labels = ["Density ($\\rho$)", "Velocity ($u$)", "Pressure ($p$)", "Internal Energy ($e$)"]
    styles = ["b-", "r-", "g-", "m-"]
    lines_num, lines_ex = [], []

    for j, ax in enumerate(axes.flat):
        all_vals = np.concatenate([s[j] for s in snaps_num] + [s[j] for s in snaps_ex])
        ymin, ymax = float(np.min(all_vals)), float(np.max(all_vals))
        margin = max(0.08 * (ymax - ymin), 0.05)
        ax.set_ylim(ymin - margin, ymax + margin)
        ax.set_xlim(xmin, xmax)
        ax.set_title(labels[j])
        ax.grid(True, alpha=0.3)
        lex, = ax.plot(mesh.x_cell, snaps_ex[0][j], "k--", lw=1.3, label="Exact")
        lnum, = ax.plot(mesh.x_cell, snaps_num[0][j], styles[j], lw=1.5, label="SLP")
        ax.legend(loc="best")
        lines_ex.append(lex)
        lines_num.append(lnum)

    def update(frame_idx):
        for j in range(4):
            lines_ex[j].set_ydata(snaps_ex[frame_idx][j])
            lines_num[j].set_ydata(snaps_num[frame_idx][j])
        fig.suptitle(f"{title} (nx={args.nx}, CFL={cfl}, t={times[frame_idx]:.4f})", fontsize=12)
        return lines_ex + lines_num

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    anim = animation.FuncAnimation(fig, update, frames=len(snaps_num), interval=1000 // args.fps, blit=False)
    suffix = f"{args.num}" if args.suite in ("toro", "riemann1d") else ""
    out_file = f"anim_{args.suite}{suffix}_nx{args.nx}.gif"
    anim.save(out_file, writer=animation.PillowWriter(fps=args.fps))
    plt.close(fig)
    print(f"Saved animation to {out_file}")

if __name__ == "__main__":
    main()

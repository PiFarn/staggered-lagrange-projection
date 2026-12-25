import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from slp_solver import StaggeredMesh2D, IdealGasEOS, StaggeredEulerSolver2D

def main():
    nx, ny = 240, 120
    tmax = 1.1
    n_frames = 60
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh2D(nx=nx, ny=ny, xmin=0.0, xmax=2.0, ymin=-0.5, ymax=0.5)
    solver = StaggeredEulerSolver2D(mesh, eos, cfl=0.45, bc_type="neumann")

    # Ambient medium at rest
    rho = np.ones((ny, nx))
    p = np.ones((ny, nx))
    ux = np.zeros((ny, nx + 1))
    uy = np.zeros((ny + 1, nx))
    e = eos.internal_energy(rho, p)

    # Jet nozzle parameters on left boundary (x = 0, |y| < 0.075)
    nozzle_c = np.abs(mesh.y_cell) < 0.075
    nozzle_fy = np.abs(mesh.y_face) < 0.075
    rho_jet = 3.0
    u_jet = 3.0
    p_jet = 1.0
    e_jet = float(eos.internal_energy(np.array([rho_jet]), np.array([p_jet]))[0])

    times = np.linspace(0.0, tmax, n_frames + 1)
    snapshots = [rho.copy()]
    t = 0.0

    print(f"Simulating 2D Supersonic Jet Propulsion ({nx}x{ny}, t={tmax})...")
    for k in range(1, n_frames + 1):
        target = times[k]
        while t < target - 1e-15:
            # Enforce nozzle inflow boundary conditions before each step
            rho[nozzle_c, 0] = rho_jet
            e[nozzle_c, 0] = e_jet
            ux[nozzle_c, 0] = u_jet
            ux[~nozzle_c, 0] = 0.0
            uy[nozzle_fy, 0] = 0.0

            dt = solver.compute_dt(rho, e, ux, uy)
            if t + dt > target:
                dt = target - t
            solver.step(rho, e, ux, uy, dt=dt)
            t += dt

        snapshots.append(rho.copy())

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    art = ax.pcolormesh(mesh.x_face, mesh.y_face, snapshots[0], cmap="inferno", shading="auto", vmin=0.4, vmax=4.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(art, ax=ax, label="Density ($\\rho$)", shrink=0.88)

    def update(frame):
        art.set_array(snapshots[frame].ravel())
        ax.set_title(f"2D Supersonic Jet Propulsion into Ambient Medium (t = {times[frame]:.3f})")
        return (art,)

    plt.tight_layout()
    anim = animation.FuncAnimation(fig, update, frames=len(snapshots), interval=55, blit=False)
    os.makedirs("results", exist_ok=True)
    out_gif = "results/anim_jet_2d.gif"
    anim.save(out_gif, writer=animation.PillowWriter(fps=18))
    plt.close(fig)
    print(f"Saved 2D jet animation: {out_gif}")

if __name__ == "__main__":
    main()

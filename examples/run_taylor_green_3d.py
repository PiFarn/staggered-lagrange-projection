import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from slp_solver import StaggeredMesh3D, IdealGasEOS, StaggeredEulerSolver3D

def compute_vorticity_mag(mesh, ux, uy, uz):
    # Cell-centered velocities
    uc = 0.5 * (ux[:, :, :-1] + ux[:, :, 1:])
    vc = 0.5 * (uy[:, :-1, :] + uy[:, 1:, :])
    wc = 0.5 * (uz[:-1, :, :] + uz[1:, :, :])

    dx, dy, dz = mesh.dx[0], mesh.dy[0], mesh.dz[0]
    dw_dy = np.gradient(wc, dy, axis=1)
    dv_dz = np.gradient(vc, dz, axis=0)
    du_dz = np.gradient(uc, dz, axis=0)
    dw_dx = np.gradient(wc, dx, axis=2)
    dv_dx = np.gradient(vc, dx, axis=2)
    du_dy = np.gradient(uc, dy, axis=1)

    wx = dw_dy - dv_dz
    wy = du_dz - dw_dx
    wz = dv_dx - du_dy
    return np.sqrt(wx ** 2 + wy ** 2 + wz ** 2), uc, vc, wc

def main():
    parser = argparse.ArgumentParser(description="3D Compressible Taylor-Green Vortex (OpenMP).")
    parser.add_argument("--n", type=int, default=64, help="Cells per axis (default: 64)")
    parser.add_argument("--mach", type=float, default=0.1, help="Reference Mach number (default: 0.1)")
    parser.add_argument("--cfl", type=float, default=0.45, help="CFL number (default: 0.45)")
    parser.add_argument("--tmax", type=float, default=4.0, help="Final time (default: 4.0)")
    parser.add_argument("--frames", type=int, default=40, help="GIF frames (default: 40)")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    n = args.n
    L = 2.0 * np.pi
    gamma = 1.4
    eos = IdealGasEOS(gamma=gamma)
    mesh = StaggeredMesh3D(nx=n, ny=n, nz=n, xmin=0.0, xmax=L, ymin=0.0, ymax=L, zmin=0.0, zmax=L)
    solver = StaggeredEulerSolver3D(mesh, eos, cfl=args.cfl, bc_type="periodic")

    # Face coordinates for staggered velocities
    Zf_x, Yf_x, Xf_x = np.meshgrid(mesh.z_cell, mesh.y_cell, mesh.x_face, indexing="ij")
    Zf_y, Yf_y, Xf_y = np.meshgrid(mesh.z_cell, mesh.y_face, mesh.x_cell, indexing="ij")

    ux = np.sin(Xf_x) * np.cos(Yf_x) * np.cos(Zf_x)
    uy = -np.cos(Xf_y) * np.sin(Yf_y) * np.cos(Zf_y)
    uz = np.zeros((n + 1, n, n))

    p0 = 1.0 / (gamma * args.mach ** 2)
    p = p0 + (1.0 / 16.0) * (np.cos(2.0 * mesh.X_cell) + np.cos(2.0 * mesh.Y_cell)) * (
        np.cos(2.0 * mesh.Z_cell) + 2.0
    )
    rho = np.ones((n, n, n))
    e = eos.internal_energy(rho, p)

    print("=" * 65)
    print(f"3D Taylor-Green Vortex | {n}^3 = {n**3:,} cells, M={args.mach}, tmax={args.tmax}")
    t0 = time.perf_counter()

    mid = n // 2
    times = np.linspace(0.0, args.tmax, args.frames + 1)
    omega0, uc0, vc0, wc0 = compute_vorticity_mag(mesh, ux, uy, uz)
    slices_w = [omega0[mid, :, :].copy()]
    ek_hist = [0.5 * float(np.mean(rho * (uc0 ** 2 + vc0 ** 2 + wc0 ** 2)))]
    ens_hist = [0.5 * float(np.mean(omega0 ** 2))]
    total_steps = 0

    for k in range(1, args.frames + 1):
        rho, e, ux, uy, uz, steps = solver.run(rho, e, ux, uy, uz, t_end=times[k] - times[k - 1])
        total_steps += steps
        if k % 10 == 0:
            print(f'  Frame {k}/{args.frames} (t={times[k]:.2f}, steps={total_steps})')
        om, uc, vc, wc = compute_vorticity_mag(mesh, ux, uy, uz)
        slices_w.append(om[mid, :, :].copy())
        ek_hist.append(0.5 * float(np.mean(rho * (uc ** 2 + vc ** 2 + wc ** 2))))
        ens_hist.append(0.5 * float(np.mean(om ** 2)))

    elapsed = time.perf_counter() - t0
    omega_f, _, _, _ = compute_vorticity_mag(mesh, ux, uy, uz)
    print(f"Finished in {total_steps} steps ({elapsed:.2f} s)")

    # 1. 3D Smooth Vorticity Isosurfaces & Orthogonal Projections
    from skimage.measure import marching_cubes
    fig3d = plt.figure(figsize=(9.5, 8))
    ax3d = fig3d.add_subplot(111, projection="3d")
    vmax = float(np.percentile(omega_f, 99.5))
    norm = plt.Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.cm.magma

    X_xy, Y_xy = np.meshgrid(mesh.x_cell, mesh.y_cell)
    ax3d.plot_surface(X_xy, Y_xy, np.zeros_like(X_xy), facecolors=cmap(norm(omega_f[0, :, :])),
                      shade=False, alpha=0.9, rstride=1, cstride=1, antialiased=True)
    X_xz, Z_xz = np.meshgrid(mesh.x_cell, mesh.z_cell)
    ax3d.plot_surface(X_xz, np.full_like(X_xz, L), Z_xz, facecolors=cmap(norm(omega_f[:, -1, :])),
                      shade=False, alpha=0.9, rstride=1, cstride=1, antialiased=True)
    Y_yz, Z_yz = np.meshgrid(mesh.y_cell, mesh.z_cell)
    ax3d.plot_surface(np.zeros_like(Y_yz), Y_yz, Z_yz, facecolors=cmap(norm(omega_f[:, :, 0])),
                      shade=False, alpha=0.9, rstride=1, cstride=1, antialiased=True)

    # Extract smooth 3D vortex tube isosurfaces at two vorticity levels
    for lvl_pct, col, alp in [(92.0, "#f1605d", 0.35), (96.5, "#fcfdbf", 0.85)]:
        lvl = float(np.percentile(omega_f, lvl_pct))
        verts, faces, _, _ = marching_cubes(omega_f, level=lvl, spacing=(mesh.dz[0], mesh.dy[0], mesh.dx[0]))
        vx = mesh.x_cell[0] + verts[:, 2]
        vy = mesh.y_cell[0] + verts[:, 1]
        vz = mesh.z_cell[0] + verts[:, 0]
        ax3d.plot_trisurf(vx, vy, faces, vz, color=col, alpha=alp, shade=True, linewidth=0.0)

    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    fig3d.colorbar(mappable, ax=ax3d, shrink=0.62, pad=0.08, label="Vorticity Magnitude $|\\boldsymbol{\\omega}|$")
    ax3d.set_xlim(0, L)
    ax3d.set_ylim(0, L)
    ax3d.set_zlim(0, L)
    ax3d.set_xlabel("X", labelpad=8)
    ax3d.set_ylabel("Y", labelpad=8)
    ax3d.set_zlabel("Z", labelpad=8)
    ax3d.view_init(elev=25, azim=-46)
    ax3d.set_title(f"3D Taylor-Green Vortex — Smooth Vorticity Isosurfaces (t={args.tmax})", pad=12)
    plt.tight_layout()
    out_3d = f"tgv_3d_volumetric_{n}x{n}x{n}.png"
    plt.savefig(out_3d, dpi=180)
    plt.close(fig3d)
    print(f"Saved improved 3D volumetric vortex presentation to {out_3d}")

    # 2. Diagnostic 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.suptitle(f"3D Taylor-Green Vortex ({n}$^3$ cells, M={args.mach}, t={args.tmax})", fontsize=13)

    im1 = axes[0, 0].pcolormesh(mesh.x_face, mesh.y_face, omega_f[mid, :, :], cmap="magma", shading="auto")
    axes[0, 0].set_title("Mid-Plane Vorticity $|\\boldsymbol{\\omega}|$ (z = $\\pi$)")
    axes[0, 0].set_aspect("equal")
    fig.colorbar(im1, ax=axes[0, 0])

    im2 = axes[0, 1].pcolormesh(mesh.x_face, mesh.z_face, omega_f[:, mid, :], cmap="inferno", shading="auto")
    axes[0, 1].set_title("Meridional Vorticity $|\\boldsymbol{\\omega}|$ (y = $\\pi$)")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(im2, ax=axes[0, 1])

    axes[1, 0].plot(times, ek_hist, "b-", lw=2.0)
    axes[1, 0].set_xlabel("Time $t$")
    axes[1, 0].set_ylabel("Mean Kinetic Energy $E_k(t)$")
    axes[1, 0].set_title("3D Kinetic Energy Evolution")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(times, ens_hist, "r-", lw=2.0)
    axes[1, 1].set_xlabel("Time $t$")
    axes[1, 1].set_ylabel("Mean Enstrophy $\\Omega(t)$")
    axes[1, 1].set_title("3D Vortex Stretching & Enstrophy Growth")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_diag = f"tgv_3d_diag_{n}x{n}x{n}.png"
    plt.savefig(out_diag, dpi=150)
    plt.close(fig)
    print(f"Saved diagnostic plot to {out_diag}")

    # 3. Animated GIF of mid-plane vorticity
    fig_a, ax_a = plt.subplots(figsize=(6.5, 5.5))
    art = ax_a.pcolormesh(mesh.x_face, mesh.y_face, slices_w[0], cmap="magma", shading="auto", vmin=0.0, vmax=vmax)
    ax_a.set_aspect("equal")
    fig_a.colorbar(art, ax=ax_a, label="Vorticity $|\\boldsymbol{\\omega}|$")

    def update(frame):
        art.set_array(slices_w[frame].ravel())
        ax_a.set_title(f"3D Taylor-Green Vortex — z=$\\pi$ (t={times[frame]:.2f})")
        return (art,)

    plt.tight_layout()
    anim = animation.FuncAnimation(fig_a, update, frames=len(slices_w), interval=70, blit=False)
    out_gif = f"anim_tgv_3d_{n}x{n}x{n}.gif"
    anim.save(out_gif, writer=animation.PillowWriter(fps=15))
    plt.close(fig_a)
    print(f"Saved 3D animation to {out_gif}")

if __name__ == "__main__":
    main()

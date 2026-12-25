import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from slp_solver import StaggeredMesh3D, IdealGasEOS, StaggeredEulerSolver3D

def save_sedov_3d_perspective(mesh, rho, n, tmax):
    from skimage.measure import marching_cubes
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    mid = n // 2
    vmin, vmax = 0.08, float(np.percentile(rho, 99.5))
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.inferno

    # 1. Three orthogonal cutaway planes intersecting at (0,0,0) with full interior gradient
    # Plane z = 0 (excluding front-right octant x>0, y<0)
    X_xy, Y_xy = np.meshgrid(mesh.x_cell, mesh.y_cell)
    Z_xy = np.zeros_like(X_xy)
    c_xy = cmap(norm(rho[mid, :, :]))
    c_xy[:mid, mid:, 3] = 0.0
    ax.plot_surface(X_xy, Y_xy, Z_xy, facecolors=c_xy, shade=False, rstride=1, cstride=1, antialiased=True)

    # Plane y = 0 (upper & lower, excluding front-right octant x>0, z>0)
    X_xz, Z_xz = np.meshgrid(mesh.x_cell, mesh.z_cell)
    Y_xz = np.zeros_like(X_xz)
    c_xz = cmap(norm(rho[:, mid, :]))
    c_xz[mid:, mid:, 3] = 0.0
    ax.plot_surface(X_xz, Y_xz, Z_xz, facecolors=c_xz, shade=False, rstride=1, cstride=1, antialiased=True)

    # Plane x = 0 (excluding front-right octant y<0, z>0)
    Y_yz, Z_yz = np.meshgrid(mesh.y_cell, mesh.z_cell)
    X_yz = np.zeros_like(Y_yz)
    c_yz = cmap(norm(rho[:, :, mid]))
    c_yz[mid:, :mid, 3] = 0.0
    ax.plot_surface(X_yz, Y_yz, Z_yz, facecolors=c_yz, shade=False, rstride=1, cstride=1, antialiased=True)

    # 2. Translucent smooth 3D shock shell (octant clipped)
    rho_clip = rho.copy()
    rho_clip[mid:, :mid, mid:] = 0.0
    level = 1.0 + 0.42 * (float(np.max(rho)) - 1.0)
    verts, faces, _, _ = marching_cubes(rho_clip, level=level, spacing=(mesh.dz[0], mesh.dy[0], mesh.dx[0]))
    vx = mesh.x_cell[0] + verts[:, 2]
    vy = mesh.y_cell[0] + verts[:, 1]
    vz = mesh.z_cell[0] + verts[:, 0]
    ax.plot_trisurf(vx, vy, faces, vz, color="#fcffa4", alpha=0.28, shade=True, linewidth=0.0)

    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    fig.colorbar(mappable, ax=ax, shrink=0.62, pad=0.08, label="Density ($\\rho$)")

    ticks = [-0.8, -0.4, 0.0, 0.4, 0.8]
    ax.set_xticks(ticks); ax.set_yticks(ticks); ax.set_zticks(ticks)
    ax.set_xlim(-1.0, 1.0); ax.set_ylim(-1.0, 1.0); ax.set_zlim(-1.0, 1.0)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("X", labelpad=8); ax.set_ylabel("Y", labelpad=8); ax.set_zlabel("Z", labelpad=8)
    ax.view_init(elev=26, azim=-45)
    ax.set_title(f"3D Sedov Spherical Blast — Volumetric Octant Cutaway (t={tmax})", pad=12)
    plt.tight_layout()
    out_3d = f"sedov_3d_volumetric_{n}x{n}x{n}.png"
    plt.savefig(out_3d, dpi=180)
    plt.close(fig)
    print(f"Saved clean 3D Sedov visualization to {out_3d}")


def main():
    parser = argparse.ArgumentParser(description="3D Spherical Sedov Blast Wave (OpenMP).")
    parser.add_argument("--n", type=int, default=64, help="Cells per axis (default: 64 -> 262,144 cells)")
    parser.add_argument("--cfl", type=float, default=0.35, help="CFL number (default: 0.35)")
    parser.add_argument("--tmax", type=float, default=0.12, help="Final time (default: 0.12)")
    parser.add_argument("--frames", type=int, default=40, help="GIF frames (default: 40)")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    n = args.n
    mesh = StaggeredMesh3D(nx=n, ny=n, nz=n, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0)
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolver3D(mesh, eos, cfl=args.cfl, bc_type="neumann")

    R = np.sqrt(mesh.X_cell ** 2 + mesh.Y_cell ** 2 + mesh.Z_cell ** 2)
    rho = np.ones((n, n, n))
    p = np.where(R < 0.15, 40.0, 1e-2)
    ux = np.zeros((n, n, n + 1))
    uy = np.zeros((n, n + 1, n))
    uz = np.zeros((n + 1, n, n))
    e = eos.internal_energy(rho, p)

    print("=" * 65)
    print(f"3D Spherical Sedov Blast | {n}x{n}x{n} = {n**3:,} cells, CFL={args.cfl}")
    t0 = time.perf_counter()

    mid = n // 2
    times = np.linspace(0.0, args.tmax, args.frames + 1)
    slices_xy = [rho[mid, :, :].copy()]
    total_steps = 0

    for k in range(1, args.frames + 1):
        rho, e, ux, uy, uz, steps = solver.run(rho, e, ux, uy, uz, t_end=times[k] - times[k - 1])
        total_steps += steps
        slices_xy.append(rho[mid, :, :].copy())

    elapsed = time.perf_counter() - t0
    p_final = eos.pressure(rho, e)
    print(f"Finished in {total_steps} steps ({elapsed:.2f} s)")

    # 1. Static 4-panel diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    fig.suptitle(f"3D Spherical Sedov Blast ({n}$^3$ cells, t={args.tmax})", fontsize=13)

    im1 = axes[0, 0].pcolormesh(mesh.x_face, mesh.y_face, rho[mid, :, :], cmap="viridis", shading="auto")
    axes[0, 0].set_title("Equatorial Slice z = 0 ($\\rho$)")
    axes[0, 0].set_aspect("equal")
    fig.colorbar(im1, ax=axes[0, 0])

    im2 = axes[0, 1].pcolormesh(mesh.x_face, mesh.z_face, rho[:, mid, :], cmap="plasma", shading="auto")
    axes[0, 1].set_title("Meridional Slice y = 0 ($\\rho$)")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(im2, ax=axes[0, 1])

    r_flat = R.ravel()
    idx_sub = np.linspace(0, r_flat.size - 1, min(25000, r_flat.size), dtype=int)
    axes[1, 0].scatter(r_flat[idx_sub], rho.ravel()[idx_sub], s=1.0, alpha=0.25, color="navy")
    axes[1, 0].set_xlim(0.0, 1.0)
    axes[1, 0].set_xlabel("Radius $r$")
    axes[1, 0].set_ylabel("Density ($\\rho$)")
    axes[1, 0].set_title("Radial Density Scatter $\\rho(r)$")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].scatter(r_flat[idx_sub], p_final.ravel()[idx_sub], s=1.0, alpha=0.25, color="darkred")
    axes[1, 1].set_xlim(0.0, 1.0)
    axes[1, 1].set_xlabel("Radius $r$")
    axes[1, 1].set_ylabel("Pressure ($p$)")
    axes[1, 1].set_title("Radial Pressure Scatter $p(r)$")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = f"sedov_3d_{n}x{n}x{n}.png"
    plt.savefig(out_png, dpi=150)
    print(f"Saved static plot to {out_png}")
    plt.close(fig)

    # 2. Animated GIF of the equatorial slice
    fig_a, ax_a = plt.subplots(figsize=(6.5, 5.5))
    art = ax_a.pcolormesh(mesh.x_face, mesh.y_face, slices_xy[0], cmap="viridis", shading="auto", vmin=0.05, vmax=3.5)
    ax_a.set_aspect("equal")
    fig_a.colorbar(art, ax=ax_a, label="Density ($\\rho$)")

    def update(frame):
        art.set_array(slices_xy[frame].ravel())
        ax_a.set_title(f"3D Sedov Blast — Slice z=0 (t={times[frame]:.3f})")
        return (art,)

    plt.tight_layout()
    anim = animation.FuncAnimation(fig_a, update, frames=len(slices_xy), interval=70, blit=False)
    out_gif = f"anim_sedov_3d_{n}x{n}x{n}.gif"
    anim.save(out_gif, writer=animation.PillowWriter(fps=15))
    plt.close(fig_a)
    print(f"Saved 3D animation to {out_gif}")

    save_sedov_3d_perspective(mesh, rho, n, args.tmax)

if __name__ == "__main__":
    main()


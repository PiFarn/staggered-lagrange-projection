import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from slp_solver import TetrahedralMesh3D, IdealGasEOS, StaggeredEulerSolverCR3D


def main():
    parser = argparse.ArgumentParser(
        description="3D Spherical Blast on Unstructured Tetrahedral Crouzeix-Raviart Mesh."
    )
    parser.add_argument("--n", type=int, default=16, help="Base grid subdivisions per axis (default: 16 -> 24,576 tets)")
    parser.add_argument("--jitter", type=float, default=0.18, help="Mesh distortion jitter (default: 0.18)")
    parser.add_argument("--cfl", type=float, default=0.35, help="CFL number (default: 0.35)")
    parser.add_argument("--tmax", type=float, default=0.10, help="Final physical time (default: 0.10)")
    args = parser.parse_args()

    t0_mesh = time.perf_counter()
    mesh = TetrahedralMesh3D.from_box(
        nx=args.n, ny=args.n, nz=args.n,
        xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0,
        jitter=args.jitter, seed=42
    )
    t_mesh = time.perf_counter() - t0_mesh

    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerSolverCR3D(mesh, eos, cfl=args.cfl)

    r_cells = np.linalg.norm(mesh.cell_centers, axis=1)
    rho = np.ones(mesh.n_cells)
    p = np.where(r_cells < 0.22, 30.0, 0.1)
    ux = np.zeros(mesh.n_faces)
    uy = np.zeros(mesh.n_faces)
    uz = np.zeros(mesh.n_faces)
    e = eos.internal_energy(rho, p)

    print("=" * 68)
    print(f"3D Unstructured Tetrahedral CR Blast | {mesh.n_cells:,} tets, {mesh.n_faces:,} faces, jitter={args.jitter}")
    print(f"Mesh built in {t_mesh:.2f} s | Running up to t={args.tmax}...")

    t0 = time.perf_counter()
    rho, e, ux, uy, uz, n_steps = solver.run(rho, e, ux, uy, uz, t_end=args.tmax)
    elapsed = time.perf_counter() - t0
    p_final = eos.pressure(rho, e)
    print(f"Finished in {n_steps} steps ({elapsed:.2f} s)")

    # 1. 3D Polyhedral Cutaway Presentation (actual triangular faces of the deformed mesh!)
    fig3d = plt.figure(figsize=(9.5, 8))
    ax3d = fig3d.add_subplot(111, projection="3d")

    vmin, vmax = 0.15, float(np.percentile(rho, 99.0))
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.viridis

    # Select faces lying on the cut planes (x~0, y~0, z~0) or exterior back walls (z~-1, y~1, x~-1)
    # plus high-density shock shell faces (with front octant x>0, y<0, z>0 removed)
    fc = mesh.face_centers
    cL = mesh.face_cells[:, 0]
    cR = mesh.face_cells[:, 1]
    rho_face = np.where(cR >= 0, 0.5 * (rho[cL] + rho[np.maximum(cR, 0)]), rho[cL])

    h = 2.0 / args.n
    in_front_octant = (fc[:, 0] > 0.0) & (fc[:, 1] < 0.0) & (fc[:, 2] > 0.0)

    # Cutaway planes through origin (for cells outside front octant)
    cut_xy = (np.abs(fc[:, 2]) < 0.55 * h) & (fc[:, 0] >= 0.0) & (fc[:, 1] <= 0.0)
    cut_xz = (np.abs(fc[:, 1]) < 0.55 * h) & (fc[:, 0] >= 0.0) & (fc[:, 2] >= 0.0)
    cut_yz = (np.abs(fc[:, 0]) < 0.55 * h) & (fc[:, 1] <= 0.0) & (fc[:, 2] >= 0.0)

    # Back walls of the 3D bounding box
    wall_z = (cR < 0) & (fc[:, 2] < -1.0 + 0.2 * h)
    wall_y = (cR < 0) & (fc[:, 1] > 1.0 - 0.2 * h)
    wall_x = (cR < 0) & (fc[:, 0] < -1.0 + 0.2 * h)

    # Shock shell faces (high density jump across face, excluding front octant)
    jump = np.where(cR >= 0, np.abs(rho[cL] - rho[np.maximum(cR, 0)]), 0.0)
    shock_shell = (cR >= 0) & (~in_front_octant) & (rho_face > 1.35) & (jump > 0.15)

    mask_faces = cut_xy | cut_xz | cut_yz | wall_z | wall_y | wall_x | shock_shell
    sel_faces = mesh.faces[mask_faces]
    sel_vals = rho_face[mask_faces]

    polys = mesh.nodes[sel_faces]  # (N_sel, 3, 3)
    colors = cmap(norm(sel_vals))
    colors[:, 3] = np.where(shock_shell[mask_faces], 0.85, 0.95)

    poly_coll = Poly3DCollection(polys, facecolors=colors, edgecolors="k", linewidths=0.12)
    ax3d.add_collection3d(poly_coll)

    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    fig3d.colorbar(mappable, ax=ax3d, shrink=0.62, pad=0.08, label="Density ($\\rho$)")

    ax3d.set_xlim(-1.0, 1.0)
    ax3d.set_ylim(-1.0, 1.0)
    ax3d.set_zlim(-1.0, 1.0)
    ax3d.set_xlabel("X", labelpad=8)
    ax3d.set_ylabel("Y", labelpad=8)
    ax3d.set_zlabel("Z", labelpad=8)
    ax3d.view_init(elev=26, azim=-44)
    ax3d.set_title(
        f"3D Crouzeix-Raviart Tetrahedral Blast ({mesh.n_cells:,} tets, t={args.tmax})",
        pad=12,
    )
    plt.tight_layout()
    out_3d = f"sedov_cr_3d_volumetric_{args.n}x{args.n}x{args.n}.png"
    plt.savefig(out_3d, dpi=180)
    plt.close(fig3d)
    print(f"Saved 3D tetrahedral cutaway to {out_3d}")

    # 2. Diagnostic 1x3 figure (Equatorial slice + Radial profiles)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle(f"3D Unstructured CR Tetrahedral Blast ({mesh.n_cells:,} tets, t={args.tmax})", fontsize=13)

    eq_mask = np.abs(mesh.cell_centers[:, 2]) < (1.2 / args.n)
    sc = axes[0].scatter(
        mesh.cell_centers[eq_mask, 0],
        mesh.cell_centers[eq_mask, 1],
        c=rho[eq_mask],
        cmap="viridis",
        s=18,
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].set_aspect("equal")
    axes[0].set_title("Equatorial Slice $z \\approx 0$ ($\\rho$)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(sc, ax=axes[0])

    idx_sub = np.linspace(0, mesh.n_cells - 1, min(15000, mesh.n_cells), dtype=int)
    axes[1].scatter(r_cells[idx_sub], rho[idx_sub], s=1.5, alpha=0.3, color="navy")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel("Radius $r$")
    axes[1].set_ylabel("Density ($\\rho$)")
    axes[1].set_title("Radial Density $\\rho(r)$")
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(r_cells[idx_sub], p_final[idx_sub], s=1.5, alpha=0.3, color="darkred")
    axes[2].set_xlim(0.0, 1.0)
    axes[2].set_xlabel("Radius $r$")
    axes[2].set_ylabel("Pressure ($p$)")
    axes[2].set_title("Radial Pressure $p(r)$")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_diag = f"sedov_cr_3d_diag_{args.n}x{args.n}x{args.n}.png"
    plt.savefig(out_diag, dpi=150)
    plt.close(fig)
    print(f"Saved diagnostic plot to {out_diag}")


if __name__ == "__main__":
    main()

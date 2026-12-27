import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import NearestNDInterpolator
from skimage.measure import marching_cubes
from slp_solver import TetrahedralMesh3D, IdealGasEOS, StaggeredEulerSolverCR3D, StaggeredEulerIMEXSolverCR3D


def slice_tetrahedra_plane(nodes, tets, cell_vals, axis: int, coord: float, octant_filter):
    """Exact geometric intersection of 3D tetrahedra with plane x_axis = coord."""
    pts_tet = nodes[tets]  # (Nc, 4, 3)
    d = pts_tet[:, :, axis] - coord  # (Nc, 4)
    has_pos = np.any(d > 0.0, axis=1)
    has_neg = np.any(d < 0.0, axis=1)
    hit = np.where(has_pos & has_neg)[0]

    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    polys = []
    vals = []

    for c in hit:
        dc = d[c]
        pc = pts_tet[c]
        inter_pts = []
        for i, j in edges:
            if (dc[i] > 0.0 and dc[j] <= 0.0) or (dc[i] <= 0.0 and dc[j] > 0.0):
                t = dc[i] / (dc[i] - dc[j])
                inter_pts.append(pc[i] + t * (pc[j] - pc[i]))
        if len(inter_pts) < 3:
            continue
        poly = np.array(inter_pts)
        ctr = np.mean(poly, axis=0)
        if not octant_filter(ctr):
            continue
        # Order vertices counter-clockwise around normal to axis
        u_ax = (axis + 1) % 3
        v_ax = (axis + 2) % 3
        ang = np.arctan2(poly[:, v_ax] - ctr[v_ax], poly[:, u_ax] - ctr[u_ax])
        poly = poly[np.argsort(ang)]
        polys.append(poly)
        vals.append(cell_vals[c])

    return polys, np.array(vals, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(
        description="3D Spherical Blast on Unstructured Tetrahedral Crouzeix-Raviart Mesh."
    )
    parser.add_argument("--n", type=int, default=22, help="Subdivisions per axis (default: 22 -> 63,888 tets)")
    parser.add_argument("--jitter", type=float, default=0.18, help="Mesh distortion jitter (default: 0.18)")
    parser.add_argument("--cfl", type=float, default=0.35, help="CFL number (default: 0.35)")
    parser.add_argument("--tmax", type=float, default=0.10, help="Final physical time (default: 0.10)")
    parser.add_argument("--imex", action="store_true", help="Use IMEX CR-3D solver")
    args = parser.parse_args()

    mesh = TetrahedralMesh3D.from_box(
        nx=args.n, ny=args.n, nz=args.n,
        xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0,
        jitter=args.jitter, seed=42
    )
    eos = IdealGasEOS(gamma=1.4)
    solver = StaggeredEulerIMEXSolverCR3D(mesh, eos, cfl=args.cfl) if args.imex else StaggeredEulerSolverCR3D(mesh, eos, cfl=args.cfl)

    r_cells = np.linalg.norm(mesh.cell_centers, axis=1)
    rho = np.ones(mesh.n_cells)
    p = np.where(r_cells < 0.22, 30.0, 0.1)
    ux = np.zeros(mesh.n_faces)
    uy = np.zeros(mesh.n_faces)
    uz = np.zeros(mesh.n_faces)
    e = eos.internal_energy(rho, p)

    print("=" * 68)
    print(f"3D Tetrahedral CR Blast | {mesh.n_cells:,} tets, jitter={args.jitter}")
    t0 = time.perf_counter()
    rho, e, ux, uy, uz, n_steps = solver.run(rho, e, ux, uy, uz, t_end=args.tmax)
    elapsed = time.perf_counter() - t0
    print(f"Finished in {n_steps} steps ({elapsed:.2f} s)")

    fig3d = plt.figure(figsize=(9.5, 8))
    ax3d = fig3d.add_subplot(111, projection="3d")
    ax3d.computed_zorder = False

    vmin, vmax = 0.12, float(np.percentile(rho, 99.2))
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.inferno

    # Exact planar slices at x=0, y=0, z=0 (leaving front-right octant x>0, y<0, z>0 open)
    p_xy, v_xy = slice_tetrahedra_plane(
        mesh.nodes, mesh.tets, rho, axis=2, coord=0.0,
        octant_filter=lambda c: not (c[0] > 0.0 and c[1] < 0.0)
    )
    p_xz, v_xz = slice_tetrahedra_plane(
        mesh.nodes, mesh.tets, rho, axis=1, coord=0.0,
        octant_filter=lambda c: not (c[0] > 0.0 and c[2] > 0.0)
    )
    p_yz, v_yz = slice_tetrahedra_plane(
        mesh.nodes, mesh.tets, rho, axis=0, coord=0.0,
        octant_filter=lambda c: not (c[1] < 0.0 and c[2] > 0.0)
    )

    all_polys = p_xy + p_xz + p_yz
    all_vals = np.concatenate([v_xy, v_xz, v_yz])
    coll = Poly3DCollection(
        all_polys, facecolors=cmap(norm(all_vals)), edgecolors=(0, 0, 0, 0.18), linewidths=0.25
    )
    ax3d.add_collection3d(coll)

    # Smooth 3D shock shell isosurface (octant-clipped)
    ng = 48
    g1 = np.linspace(-1.0, 1.0, ng)
    Zg, Yg, Xg = np.meshgrid(g1, g1, g1, indexing="ij")
    interp = NearestNDInterpolator(mesh.cell_centers, rho)
    rho_grid = interp(Xg, Yg, Zg)
    level = 1.0 + 0.42 * (float(np.max(rho)) - 1.0)
    verts, faces, _, _ = marching_cubes(rho_grid, level=level, spacing=(2.0 / (ng - 1),) * 3)
    vx, vy, vz = -1.0 + verts[:, 2], -1.0 + verts[:, 1], -1.0 + verts[:, 0]
    keep = ~((np.mean(vx[faces], axis=1) > 0.0) & (np.mean(vy[faces], axis=1) < 0.0) & (np.mean(vz[faces], axis=1) > 0.0))
    ax3d.plot_trisurf(
        vx, vy, faces[keep], vz,
        color="#fcffa4", alpha=0.26, shade=True, linewidth=0.0
    )

    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    fig3d.colorbar(mappable, ax=ax3d, shrink=0.62, pad=0.08, label="Density ($\\rho$)")

    ticks = [-0.8, -0.4, 0.0, 0.4, 0.8]
    ax3d.set_xticks(ticks); ax3d.set_yticks(ticks); ax3d.set_zticks(ticks)
    ax3d.set_xlim(-1.0, 1.0); ax3d.set_ylim(-1.0, 1.0); ax3d.set_zlim(-1.0, 1.0)
    ax3d.set_box_aspect([1, 1, 1])
    ax3d.set_xlabel("X", labelpad=8); ax3d.set_ylabel("Y", labelpad=8); ax3d.set_zlabel("Z", labelpad=8)
    ax3d.view_init(elev=26, azim=-45)
    ax3d.set_title(
        f"3D Crouzeix-Raviart Tetrahedral Blast ({mesh.n_cells:,} tets, t={args.tmax})",
        pad=12,
    )
    plt.tight_layout()
    out_3d = "sedov_cr_3d_volumetric.png"
    plt.savefig(out_3d, dpi=180)
    plt.close(fig3d)
    print(f"Saved clean 3D CR tetrahedral cutaway to {out_3d}")


if __name__ == "__main__":
    main()

import numpy as np
from scipy.spatial import Delaunay


class TriangularMesh2D:
    """
    2D Unstructured Triangular Mesh for Crouzeix-Raviart (P1_nc x P0)
    Staggered Lagrange-Projection schemes.
    """

    def __init__(self, points: np.ndarray, triangles: np.ndarray):
        self.points = np.asarray(points, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int32)
        self.n_cells = self.triangles.shape[0]

        # Ensure counter-clockwise orientation of all triangles
        p0 = self.points[self.triangles[:, 0]]
        p1 = self.points[self.triangles[:, 1]]
        p2 = self.points[self.triangles[:, 2]]
        cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        flip = cross < 0.0
        if np.any(flip):
            self.triangles[flip, 1], self.triangles[flip, 2] = (
                self.triangles[flip, 2].copy(),
                self.triangles[flip, 1].copy(),
            )
            p1 = self.points[self.triangles[:, 1]]
            p2 = self.points[self.triangles[:, 2]]
            cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])

        self.cell_area = 0.5 * cross
        self.cell_center = (p0 + p1 + p2) / 3.0

        # Build unique edge table
        edge_map: dict[tuple[int, int], int] = {}
        edge_cells: list[list[int]] = []
        edge_verts: list[tuple[int, int]] = []
        self.cell_edges = np.zeros((self.n_cells, 3), dtype=np.int32)
        self.cell_edge_signs = np.zeros((self.n_cells, 3), dtype=np.float64)

        local_pairs = [(1, 2), (2, 0), (0, 1)]
        for c in range(self.n_cells):
            tri = self.triangles[c]
            for loc_idx, (i1, i2) in enumerate(local_pairs):
                v1, v2 = int(tri[i1]), int(tri[i2])
                key = (min(v1, v2), max(v1, v2))
                if key not in edge_map:
                    e_id = len(edge_verts)
                    edge_map[key] = e_id
                    edge_verts.append((v1, v2))
                    edge_cells.append([c, -1])
                    self.cell_edges[c, loc_idx] = e_id
                    self.cell_edge_signs[c, loc_idx] = 1.0
                else:
                    e_id = edge_map[key]
                    edge_cells[e_id][1] = c
                    self.cell_edges[c, loc_idx] = e_id
                    self.cell_edge_signs[c, loc_idx] = -1.0

        self.n_edges = len(edge_verts)
        self.edge_verts = np.asarray(edge_verts, dtype=np.int32)
        self.edge_cells = np.asarray(edge_cells, dtype=np.int32)

        # Edge geometry: length, midpoint, and unit normal pointing from K_L to K_R
        ev0 = self.points[self.edge_verts[:, 0]]
        ev1 = self.points[self.edge_verts[:, 1]]
        vec = ev1 - ev0
        self.edge_length = np.linalg.norm(vec, axis=1)
        self.edge_mid = 0.5 * (ev0 + ev1)

        # Outward normal for K_L (since K_L is CCW and edge is v0 -> v1)
        nx = vec[:, 1] / self.edge_length
        ny = -vec[:, 0] / self.edge_length
        self.edge_normal = np.column_stack([nx, ny])

        # Dual diamond volume V_sigma = 1/3 * (|K_L| + |K_R|)
        cL = self.edge_cells[:, 0]
        cR = self.edge_cells[:, 1]
        self.dual_volume = np.where(
            cR >= 0,
            (self.cell_area[cL] + self.cell_area[np.maximum(cR, 0)]) / 3.0,
            self.cell_area[cL] / 3.0,
        )

    @classmethod
    def from_rectangle(
        cls,
        nx: int,
        ny: int,
        xmin: float = 0.0,
        xmax: float = 1.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        jitter: float = 0.0,
        seed: int = 42,
    ) -> "TriangularMesh2D":
        """
        Generate a triangular mesh on [xmin, xmax] x [ymin, ymax].
        If jitter > 0, interior vertices are randomly perturbed and re-triangulated
        via Delaunay to produce a genuinely unstructured irregular mesh.
        """
        xs = np.linspace(xmin, xmax, nx + 1)
        ys = np.linspace(ymin, ymax, ny + 1)
        X, Y = np.meshgrid(xs, ys)
        pts = np.column_stack([X.ravel(), Y.ravel()])

        if jitter > 0.0:
            rng = np.random.default_rng(seed)
            dx = (xmax - xmin) / nx
            dy = (ymax - ymin) / ny
            interior = (
                (pts[:, 0] > xmin + 1e-12)
                & (pts[:, 0] < xmax - 1e-12)
                & (pts[:, 1] > ymin + 1e-12)
                & (pts[:, 1] < ymax - 1e-12)
            )
            pts[interior, 0] += rng.uniform(-jitter * dx, jitter * dx, size=np.sum(interior))
            pts[interior, 1] += rng.uniform(-jitter * dy, jitter * dy, size=np.sum(interior))

        tri = Delaunay(pts)
        return cls(pts, tri.simplices)

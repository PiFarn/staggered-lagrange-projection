from __future__ import annotations
import numpy as np


class TetrahedralMesh3D:
    def __init__(self, nodes: np.ndarray, tets: np.ndarray):
        self.nodes = np.ascontiguousarray(nodes, dtype=np.float64)
        self.tets = np.ascontiguousarray(tets, dtype=np.int32)
        self.n_nodes = self.nodes.shape[0]
        self.n_cells = self.tets.shape[0]

        p0 = self.nodes[self.tets[:, 0]]
        p1 = self.nodes[self.tets[:, 1]]
        p2 = self.nodes[self.tets[:, 2]]
        p3 = self.nodes[self.tets[:, 3]]

        det = np.einsum("ni,ni->n", p1 - p0, np.cross(p2 - p0, p3 - p0))
        flip = det < 0.0
        if np.any(flip):
            self.tets[flip, 1], self.tets[flip, 2] = (
                self.tets[flip, 2].copy(),
                self.tets[flip, 1].copy(),
            )
            p1 = self.nodes[self.tets[:, 1]]
            p2 = self.nodes[self.tets[:, 2]]
            det = np.einsum("ni,ni->n", p1 - p0, np.cross(p2 - p0, p3 - p0))

        self.cell_volume = np.ascontiguousarray(np.abs(det) / 6.0, dtype=np.float64)
        self.cell_centers = np.ascontiguousarray(
            0.25 * (p0 + p1 + p2 + p3), dtype=np.float64
        )

        # Local faces opposite to vertices 0, 1, 2, 3
        loc_faces = np.stack(
            [
                self.tets[:, [1, 2, 3]],
                self.tets[:, [0, 3, 2]],
                self.tets[:, [0, 1, 3]],
                self.tets[:, [0, 2, 1]],
            ],
            axis=1,
        )  # (n_cells, 4, 3)

        all_faces = loc_faces.reshape(-1, 3)
        sorted_faces = np.sort(all_faces, axis=1)
        unique_faces, inv = np.unique(sorted_faces, axis=0, return_inverse=True)

        self.faces = np.ascontiguousarray(unique_faces, dtype=np.int32)
        self.n_faces = self.faces.shape[0]
        self.cell_faces = np.ascontiguousarray(
            inv.reshape(self.n_cells, 4), dtype=np.int32
        )

        f0 = self.nodes[self.faces[:, 0]]
        f1 = self.nodes[self.faces[:, 1]]
        f2 = self.nodes[self.faces[:, 2]]
        cross_f = np.cross(f1 - f0, f2 - f0)
        area_f = 0.5 * np.linalg.norm(cross_f, axis=1)
        self.face_area = np.ascontiguousarray(area_f, dtype=np.float64)
        self.face_normal = np.ascontiguousarray(
            cross_f / np.maximum(2.0 * area_f[:, None], 1e-30), dtype=np.float64
        )
        self.face_centers = np.ascontiguousarray(
            (f0 + f1 + f2) / 3.0, dtype=np.float64
        )

        self.face_cells = np.full((self.n_faces, 2), -1, dtype=np.int32)
        self.cell_face_signs = np.zeros((self.n_cells, 4), dtype=np.float64)

        for c in range(self.n_cells):
            cc = self.cell_centers[c]
            for m in range(4):
                fid = int(self.cell_faces[c, m])
                outward = np.dot(self.face_centers[fid] - cc, self.face_normal[fid])
                sgn = 1.0 if outward >= 0.0 else -1.0
                self.cell_face_signs[c, m] = sgn
                if sgn > 0.0:
                    self.face_cells[fid, 0] = c
                else:
                    self.face_cells[fid, 1] = c

        # Handle boundary faces where face_cells[:, 0] == -1
        for fid in range(self.n_faces):
            if self.face_cells[fid, 0] == -1 and self.face_cells[fid, 1] != -1:
                c_in = self.face_cells[fid, 1]
                self.face_normal[fid] *= -1.0
                self.face_cells[fid, 0] = c_in
                self.face_cells[fid, 1] = -1
                for m in range(4):
                    if self.cell_faces[c_in, m] == fid:
                        self.cell_face_signs[c_in, m] = 1.0

        cL = self.face_cells[:, 0]
        cR = self.face_cells[:, 1]
        vL = self.cell_volume[cL]
        vR = np.where(cR >= 0, self.cell_volume[np.maximum(cR, 0)], 0.0)
        self.dual_volume = np.ascontiguousarray(0.25 * (vL + vR), dtype=np.float64)

    @classmethod
    def from_box(
        cls,
        nx: int,
        ny: int,
        nz: int,
        xmin: float = 0.0,
        xmax: float = 1.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        zmin: float = 0.0,
        zmax: float = 1.0,
        jitter: float = 0.0,
        seed: int = 42,
    ) -> "TetrahedralMesh3D":
        xs = np.linspace(xmin, xmax, nx + 1)
        ys = np.linspace(ymin, ymax, ny + 1)
        zs = np.linspace(zmin, zmax, nz + 1)
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

        if jitter > 0.0:
            rng = np.random.default_rng(seed)
            dx, dy, dz = (xmax - xmin) / nx, (ymax - ymin) / ny, (zmax - zmin) / nz
            for k in range(1, nz):
                for j in range(1, ny):
                    for i in range(1, nx):
                        nid = (k * (ny + 1) + j) * (nx + 1) + i
                        nodes[nid, 0] += jitter * dx * rng.uniform(-0.5, 0.5)
                        nodes[nid, 1] += jitter * dy * rng.uniform(-0.5, 0.5)
                        nodes[nid, 2] += jitter * dz * rng.uniform(-0.5, 0.5)

        def vid(k: int, j: int, i: int) -> int:
            return (k * (ny + 1) + j) * (nx + 1) + i

        # 6 conforming tetrahedra per cube sharing main diagonal v000 -> v111
        tets = []
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    v000 = vid(k, j, i)
                    v100 = vid(k, j, i + 1)
                    v010 = vid(k, j + 1, i)
                    v110 = vid(k, j + 1, i + 1)
                    v001 = vid(k + 1, j, i)
                    v101 = vid(k + 1, j, i + 1)
                    v011 = vid(k + 1, j + 1, i)
                    v111 = vid(k + 1, j + 1, i + 1)
                    tets.extend(
                        [
                            [v000, v100, v110, v111],
                            [v000, v110, v010, v111],
                            [v000, v010, v011, v111],
                            [v000, v011, v001, v111],
                            [v000, v001, v101, v111],
                            [v000, v101, v100, v111],
                        ]
                    )
        return cls(nodes, np.array(tets, dtype=np.int32))

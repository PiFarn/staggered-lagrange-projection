import numpy as np

class StaggeredMesh1D:
    def __init__(
        self,
        nx: int | None = None,
        xmin: float = 0.0,
        xmax: float = 1.0,
        x_face: np.ndarray | None = None,
    ):
        if x_face is not None:
            self.x_face = np.ascontiguousarray(x_face, dtype=np.float64)
            self.nx = self.x_face.size - 1
            self.xmin = float(self.x_face[0])
            self.xmax = float(self.x_face[-1])
        else:
            if nx is None:
                raise ValueError("Provide either nx or x_face.")
            self.nx = int(nx)
            self.xmin = float(xmin)
            self.xmax = float(xmax)
            self.x_face = np.linspace(self.xmin, self.xmax, self.nx + 1)

        self.dx = np.diff(self.x_face)  # array of shape (nx,)
        self.x_cell = 0.5 * (self.x_face[:-1] + self.x_face[1:])

    @classmethod
    def from_stretched(
        cls, nx: int, xmin: float = 0.0, xmax: float = 1.0, beta: float = 2.0, center: float = 0.5
    ) -> "StaggeredMesh1D":
        """Generate a tanh-clustered non-uniform 1D mesh around `center`."""
        s = np.linspace(0.0, 1.0, nx + 1)
        x_norm = center + (1.0 - center) * np.sinh(beta * (s - center)) / np.sinh(beta * (1.0 - center))
        # Ensure exact endpoints [0, 1]
        x_norm = (x_norm - x_norm[0]) / (x_norm[-1] - x_norm[0])
        return cls(x_face=xmin + (xmax - xmin) * x_norm)


class StaggeredMesh2D:
    def __init__(
        self,
        nx: int | None = None,
        ny: int | None = None,
        xmin: float = 0.0,
        xmax: float = 1.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        x_face: np.ndarray | None = None,
        y_face: np.ndarray | None = None,
    ):
        if x_face is not None:
            self.x_face = np.ascontiguousarray(x_face, dtype=np.float64)
            self.nx = self.x_face.size - 1
            self.xmin, self.xmax = float(self.x_face[0]), float(self.x_face[-1])
        else:
            self.nx = int(nx)
            self.xmin, self.xmax = float(xmin), float(xmax)
            self.x_face = np.linspace(self.xmin, self.xmax, self.nx + 1)

        if y_face is not None:
            self.y_face = np.ascontiguousarray(y_face, dtype=np.float64)
            self.ny = self.y_face.size - 1
            self.ymin, self.ymax = float(self.y_face[0]), float(self.y_face[-1])
        else:
            self.ny = int(ny)
            self.ymin, self.ymax = float(ymin), float(ymax)
            self.y_face = np.linspace(self.ymin, self.ymax, self.ny + 1)

        self.dx = np.diff(self.x_face)  # shape (nx,)
        self.dy = np.diff(self.y_face)  # shape (ny,)
        self.x_cell = 0.5 * (self.x_face[:-1] + self.x_face[1:])
        self.y_cell = 0.5 * (self.y_face[:-1] + self.y_face[1:])

        self.X_cell, self.Y_cell = np.meshgrid(self.x_cell, self.y_cell)
        self.X_fx, self.Y_fx = np.meshgrid(self.x_face, self.y_cell)
        self.X_fy, self.Y_fy = np.meshgrid(self.x_cell, self.y_face)


class StaggeredMesh3D:
    def __init__(
        self,
        nx: int | None = None,
        ny: int | None = None,
        nz: int | None = None,
        xmin: float = 0.0,
        xmax: float = 1.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        zmin: float = 0.0,
        zmax: float = 1.0,
        x_face: np.ndarray | None = None,
        y_face: np.ndarray | None = None,
        z_face: np.ndarray | None = None,
    ):
        if x_face is not None:
            self.x_face = np.ascontiguousarray(x_face, dtype=np.float64)
            self.nx = self.x_face.size - 1
            self.xmin, self.xmax = float(self.x_face[0]), float(self.x_face[-1])
        else:
            self.nx = int(nx)
            self.xmin, self.xmax = float(xmin), float(xmax)
            self.x_face = np.linspace(self.xmin, self.xmax, self.nx + 1)

        if y_face is not None:
            self.y_face = np.ascontiguousarray(y_face, dtype=np.float64)
            self.ny = self.y_face.size - 1
            self.ymin, self.ymax = float(self.y_face[0]), float(self.y_face[-1])
        else:
            self.ny = int(ny)
            self.ymin, self.ymax = float(ymin), float(ymax)
            self.y_face = np.linspace(self.ymin, self.ymax, self.ny + 1)

        if z_face is not None:
            self.z_face = np.ascontiguousarray(z_face, dtype=np.float64)
            self.nz = self.z_face.size - 1
            self.zmin, self.zmax = float(self.z_face[0]), float(self.z_face[-1])
        else:
            self.nz = int(nz)
            self.zmin, self.zmax = float(zmin), float(zmax)
            self.z_face = np.linspace(self.zmin, self.zmax, self.nz + 1)

        self.dx = np.diff(self.x_face)
        self.dy = np.diff(self.y_face)
        self.dz = np.diff(self.z_face)
        self.x_cell = 0.5 * (self.x_face[:-1] + self.x_face[1:])
        self.y_cell = 0.5 * (self.y_face[:-1] + self.y_face[1:])
        self.z_cell = 0.5 * (self.z_face[:-1] + self.z_face[1:])

        # Indexing order: (k, j, i) <-> (z, y, x)
        self.Z_cell, self.Y_cell, self.X_cell = np.meshgrid(
            self.z_cell, self.y_cell, self.x_cell, indexing="ij"
        )

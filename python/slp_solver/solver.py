from __future__ import annotations
import numpy as np
from . import _slp_core
from .eos import IdealGasEOS
from .mesh import StaggeredMesh1D, StaggeredMesh2D, StaggeredMesh3D
from .mesh_tri import TriangularMesh2D
from .mesh_tet import TetrahedralMesh3D

class StaggeredEulerSolver1D:
    def __init__(self, mesh: StaggeredMesh1D, eos: IdealGasEOS, cfl: float = 0.45, bc_type: str = "neumann"):
        if bc_type not in ("neumann", "periodic"):
            raise ValueError(f"Unsupported bc_type '{bc_type}'.")
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)
        self.bc_type, self.periodic = bc_type, (bc_type == "periodic")

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, u: np.ndarray) -> float:
        dt = _slp_core.compute_dt_1d(rho, e, u, self.mesh.dx, self.eos.gamma, self.cfl)
        if not np.isfinite(dt) or dt <= 0.0:
            raise RuntimeError(f"1D solver stopped: invalid time step ({dt}).")
        return float(dt)

    def step(self, rho: np.ndarray, e: np.ndarray, u: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, u)
        _slp_core.step_euler_1d(rho, e, u, self.mesh.dx, float(dt), self.eos.gamma, self.periodic)
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, u: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        u = np.ascontiguousarray(u, dtype=np.float64)
        n = _slp_core.run_euler_1d(rho, e, u, self.mesh.dx, float(t_end), self.eos.gamma, self.cfl, self.periodic)
        return rho, e, u, int(n)

class StaggeredEulerSolver2D:
    def __init__(self, mesh: StaggeredMesh2D, eos: IdealGasEOS, cfl: float = 0.45, bc_type: str = "neumann"):
        if bc_type not in ("neumann", "periodic"):
            raise ValueError(f"Unsupported bc_type '{bc_type}'.")
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)
        self.bc_type, self.periodic = bc_type, (bc_type == "periodic")

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> float:
        return float(_slp_core.compute_dt_2d(rho, e, ux, uy, self.mesh.dx, self.mesh.dy, self.eos.gamma, self.cfl, self.periodic))

    def step(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, ux, uy)
        _slp_core.step_euler_2d(rho, e, ux, uy, self.mesh.dx, self.mesh.dy, float(dt), self.eos.gamma, self.periodic)
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        ux = np.ascontiguousarray(ux, dtype=np.float64)
        uy = np.ascontiguousarray(uy, dtype=np.float64)
        n = _slp_core.run_euler_2d(rho, e, ux, uy, self.mesh.dx, self.mesh.dy, float(t_end), self.eos.gamma, self.cfl, self.periodic)
        return rho, e, ux, uy, int(n)

class StaggeredEulerSolverCR2D:
    def __init__(self, mesh: TriangularMesh2D, eos: IdealGasEOS, cfl: float = 0.45):
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> float:
        return float(_slp_core.compute_dt_cr_2d(
            rho, e, ux, uy, self.mesh.cell_area, self.mesh.edge_length,
            self.mesh.edge_normal, self.mesh.cell_edges, self.eos.gamma, self.cfl
        ))

    def step(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, ux, uy)
        _slp_core.step_euler_cr_2d(
            rho, e, ux, uy, self.mesh.cell_area, self.mesh.dual_volume,
            self.mesh.edge_length, self.mesh.edge_normal, self.mesh.edge_cells,
            self.mesh.cell_edges, self.mesh.cell_edge_signs, float(dt), self.eos.gamma
        )
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        ux = np.ascontiguousarray(ux, dtype=np.float64)
        uy = np.ascontiguousarray(uy, dtype=np.float64)
        n = _slp_core.run_euler_cr_2d(
            rho, e, ux, uy, self.mesh.cell_area, self.mesh.dual_volume,
            self.mesh.edge_length, self.mesh.edge_normal, self.mesh.edge_cells,
            self.mesh.cell_edges, self.mesh.cell_edge_signs, float(t_end), self.eos.gamma, self.cfl
        )
        return rho, e, ux, uy, int(n)

class StaggeredEulerSolver3D:
    def __init__(self, mesh: StaggeredMesh3D, eos: IdealGasEOS, cfl: float = 0.45, bc_type: str = "neumann"):
        if bc_type not in ("neumann", "periodic"):
            raise ValueError(f"Unsupported bc_type '{bc_type}'.")
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)
        self.bc_type, self.periodic = bc_type, (bc_type == "periodic")

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> float:
        return float(_slp_core.compute_dt_3d(
            rho, e, ux, uy, uz, self.mesh.dx, self.mesh.dy, self.mesh.dz, self.eos.gamma, self.cfl
        ))

    def step(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, ux, uy, uz)
        _slp_core.step_euler_3d(
            rho, e, ux, uy, uz, self.mesh.dx, self.mesh.dy, self.mesh.dz, float(dt), self.eos.gamma, self.periodic
        )
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        ux = np.ascontiguousarray(ux, dtype=np.float64)
        uy = np.ascontiguousarray(uy, dtype=np.float64)
        uz = np.ascontiguousarray(uz, dtype=np.float64)
        n = _slp_core.run_euler_3d(
            rho, e, ux, uy, uz, self.mesh.dx, self.mesh.dy, self.mesh.dz, float(t_end), self.eos.gamma, self.cfl, self.periodic
        )
        return rho, e, ux, uy, uz, int(n)

class StaggeredEulerIMEXSolver1D:
    def __init__(self, mesh: StaggeredMesh1D, eos: IdealGasEOS, cfl: float = 0.45, bc_type: str = "neumann"):
        if bc_type not in ("neumann", "periodic"):
            raise ValueError(f"Unsupported bc_type '{bc_type}'.")
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)
        self.bc_type, self.periodic = bc_type, (bc_type == "periodic")

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, u: np.ndarray) -> float:
        return float(_slp_core.compute_dt_imex_1d(rho, e, u, self.mesh.dx, self.eos.gamma, self.cfl))

    def step(self, rho: np.ndarray, e: np.ndarray, u: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, u)
        _slp_core.step_euler_imex_1d(rho, e, u, self.mesh.dx, float(dt), self.eos.gamma, self.periodic)
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, u: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        u = np.ascontiguousarray(u, dtype=np.float64)
        n = _slp_core.run_euler_imex_1d(rho, e, u, self.mesh.dx, float(t_end), self.eos.gamma, self.cfl, self.periodic)
        return rho, e, u, int(n)

class StaggeredEulerIMEXSolver2D:
    def __init__(self, mesh: StaggeredMesh2D, eos: IdealGasEOS, cfl: float = 0.45, bc_type: str = "neumann"):
        if bc_type not in ("neumann", "periodic"):
            raise ValueError(f"Unsupported bc_type '{bc_type}'.")
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)
        self.bc_type, self.periodic = bc_type, (bc_type == "periodic")

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> float:
        return float(_slp_core.compute_dt_imex_2d(rho, e, ux, uy, self.mesh.dx, self.mesh.dy, self.eos.gamma, self.cfl))

    def step(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, ux, uy)
        _slp_core.step_euler_imex_2d(rho, e, ux, uy, self.mesh.dx, self.mesh.dy, float(dt), self.eos.gamma, self.periodic)
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        ux = np.ascontiguousarray(ux, dtype=np.float64)
        uy = np.ascontiguousarray(uy, dtype=np.float64)
        n = _slp_core.run_euler_imex_2d(rho, e, ux, uy, self.mesh.dx, self.mesh.dy, float(t_end), self.eos.gamma, self.cfl, self.periodic)
        return rho, e, ux, uy, int(n)

class StaggeredEulerIMEXSolver3D:
    def __init__(self, mesh: StaggeredMesh3D, eos: IdealGasEOS, cfl: float = 0.45, bc_type: str = "neumann"):
        if bc_type not in ("neumann", "periodic"):
            raise ValueError(f"Unsupported bc_type '{bc_type}'.")
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)
        self.bc_type, self.periodic = bc_type, (bc_type == "periodic")

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> float:
        return float(_slp_core.compute_dt_imex_3d(
            rho, e, ux, uy, uz, self.mesh.dx, self.mesh.dy, self.mesh.dz, self.eos.gamma, self.cfl
        ))

    def step(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, ux, uy, uz)
        _slp_core.step_euler_imex_3d(
            rho, e, ux, uy, uz, self.mesh.dx, self.mesh.dy, self.mesh.dz, float(dt), self.eos.gamma, self.periodic
        )
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        ux = np.ascontiguousarray(ux, dtype=np.float64)
        uy = np.ascontiguousarray(uy, dtype=np.float64)
        uz = np.ascontiguousarray(uz, dtype=np.float64)
        n = _slp_core.run_euler_imex_3d(
            rho, e, ux, uy, uz, self.mesh.dx, self.mesh.dy, self.mesh.dz, float(t_end), self.eos.gamma, self.cfl, self.periodic
        )
        return rho, e, ux, uy, uz, int(n)

class StaggeredEulerSolverCR3D:
    def __init__(self, mesh: TetrahedralMesh3D, eos: IdealGasEOS, cfl: float = 0.4):
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> float:
        return float(_slp_core.compute_dt_cr_3d(
            rho, e, ux, uy, uz, self.mesh.cell_volume, self.mesh.face_area,
            self.mesh.face_normal, self.mesh.cell_faces, self.eos.gamma, self.cfl
        ))

    def step(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, ux, uy, uz)
        _slp_core.step_euler_cr_3d(
            rho, e, ux, uy, uz, self.mesh.cell_volume, self.mesh.dual_volume,
            self.mesh.face_area, self.mesh.face_normal, self.mesh.face_cells,
            self.mesh.cell_faces, self.mesh.cell_face_signs, float(dt), self.eos.gamma
        )
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        ux = np.ascontiguousarray(ux, dtype=np.float64)
        uy = np.ascontiguousarray(uy, dtype=np.float64)
        uz = np.ascontiguousarray(uz, dtype=np.float64)
        n = _slp_core.run_euler_cr_3d(
            rho, e, ux, uy, uz, self.mesh.cell_volume, self.mesh.dual_volume,
            self.mesh.face_area, self.mesh.face_normal, self.mesh.face_cells,
            self.mesh.cell_faces, self.mesh.cell_face_signs, float(t_end), self.eos.gamma, self.cfl
        )
        return rho, e, ux, uy, uz, int(n)

class StaggeredEulerIMEXSolverCR2D:
    def __init__(self, mesh: TriangularMesh2D, eos: IdealGasEOS, cfl: float = 0.45):
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> float:
        return float(_slp_core.compute_dt_imex_cr_2d(
            rho, e, ux, uy, self.mesh.cell_area, self.mesh.edge_length,
            self.mesh.edge_normal, self.mesh.cell_edges, self.eos.gamma, self.cfl
        ))

    def step(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, ux, uy)
        _slp_core.step_euler_imex_cr_2d(
            rho, e, ux, uy, self.mesh.cell_area, self.mesh.dual_volume,
            self.mesh.edge_length, self.mesh.edge_normal, self.mesh.edge_cells,
            self.mesh.cell_edges, self.mesh.cell_edge_signs, float(dt), self.eos.gamma
        )
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        ux = np.ascontiguousarray(ux, dtype=np.float64)
        uy = np.ascontiguousarray(uy, dtype=np.float64)
        n = _slp_core.run_euler_imex_cr_2d(
            rho, e, ux, uy, self.mesh.cell_area, self.mesh.dual_volume,
            self.mesh.edge_length, self.mesh.edge_normal, self.mesh.edge_cells,
            self.mesh.cell_edges, self.mesh.cell_edge_signs, float(t_end), self.eos.gamma, self.cfl
        )
        return rho, e, ux, uy, int(n)

class StaggeredEulerIMEXSolverCR3D:
    def __init__(self, mesh: TetrahedralMesh3D, eos: IdealGasEOS, cfl: float = 0.4):
        self.mesh, self.eos, self.cfl = mesh, eos, float(cfl)

    def compute_dt(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> float:
        return float(_slp_core.compute_dt_imex_cr_3d(
            rho, e, ux, uy, uz, self.mesh.cell_volume, self.mesh.face_area,
            self.mesh.face_normal, self.mesh.cell_faces, self.eos.gamma, self.cfl
        ))

    def step(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, dt: float | None = None) -> float:
        if dt is None:
            dt = self.compute_dt(rho, e, ux, uy, uz)
        _slp_core.step_euler_imex_cr_3d(
            rho, e, ux, uy, uz, self.mesh.cell_volume, self.mesh.dual_volume,
            self.mesh.face_area, self.mesh.face_normal, self.mesh.face_cells,
            self.mesh.cell_faces, self.mesh.cell_face_signs, float(dt), self.eos.gamma
        )
        return float(dt)

    def run(self, rho: np.ndarray, e: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, t_end: float):
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        e = np.ascontiguousarray(e, dtype=np.float64)
        ux = np.ascontiguousarray(ux, dtype=np.float64)
        uy = np.ascontiguousarray(uy, dtype=np.float64)
        uz = np.ascontiguousarray(uz, dtype=np.float64)
        n = _slp_core.run_euler_imex_cr_3d(
            rho, e, ux, uy, uz, self.mesh.cell_volume, self.mesh.dual_volume,
            self.mesh.face_area, self.mesh.face_normal, self.mesh.face_cells,
            self.mesh.cell_faces, self.mesh.cell_face_signs, float(t_end), self.eos.gamma, self.cfl
        )
        return rho, e, ux, uy, uz, int(n)

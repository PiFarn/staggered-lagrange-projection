# Staggered Lagrange-Projection (SLP) Euler Solver

[![C++17 & Python CI](https://github.com/PiFarn/staggered-lagrange-projection/actions/workflows/ci.yml/badge.svg)](https://github.com/PiFarn/staggered-lagrange-projection/actions/workflows/ci.yml)

High-performance **C++17 / OpenMP** solver with a **Python (`pybind11`)** interface for the compressible Euler equations using a **Staggered Lagrange-Projection (MAC & Crouzeix-Raviart)** discretization, featuring both **Explicit All-Mach** and **IMEX (Implicit-Explicit)** time-stepping schemes.

## Key Features

* **1D, 2D & 3D Cartesian Explicit Solvers (MAC Grid)**:
  * Supports both uniform and **non-uniform stretched meshes** ($\Delta x_i, \Delta y_j, \Delta z_k$ via `from_stretched`).
  * Supports **Neumann** and **Periodic** boundary conditions.
  * Exact preservation of isolated contact discontinuities and stationary uniform flows, with strict conservation of mass and total energy.
* **1D, 2D & 3D IMEX (Implicit-Explicit) Solvers**:
  * Implicit acoustic pressure step solved for $\Pi^{\sharp}$ (exact **Thomas / Sherman-Morrison** tridiagonal solver in 1D; OpenMP-parallel **Jacobi-Preconditioned Conjugate Gradient** in 2D and 3D).
  * Time step governed solely by the material velocity $\vert{}\mathbf{u}\vert{}$, independent of the acoustic sound speed $c$ in the low-Mach limit ($M \ll 1$).
* **2D & 3D Unstructured Solvers (Crouzeix-Raviart $\mathbb{P}_1^{\text{nc}} \times \mathbb{P}_0$)**:
  * **2D Triangular (`TriangularMesh2D`, `StaggeredEulerSolverCR2D, StaggeredEulerIMEXSolverCR2D`)**: cell-centered density and internal energy on triangles, edge-centered velocities.
  * **3D Tetrahedral (`TetrahedralMesh3D`, `StaggeredEulerSolverCR3D, StaggeredEulerIMEXSolverCR3D`)**: cell-centered scalars on tetrahedra, face-centered velocities on distorted 3D tetrahedral meshes.

---

## Validation & Benchmark Gallery

### 1. Low-Mach IMEX vs Explicit Solver ($M = 10^{-3}$)
Stationary 2D Gresho vortex at $M = 10^{-3}$: the IMEX solver achieves a **132.5× speedup** (87 material steps vs 142,325 acoustic steps) with identical kinetic energy preservation ($E_k / E_{k0} = 0.814$):

![Low-Mach IMEX Gresho Benchmark](results/imex_convergence/benchmark_imex_gresho_M1e-03.png)

### 2. Non-Uniform Stretched Meshes (1D Sod Shock Tube)
Local mesh clustering around the contact discontinuity and shock front at equal cell count ($n_x = 150$):

![Sod Uniform vs Stretched](results/1d/sod_uniform_vs_stretched.png)

### 3. 3D Cartesian Simulations (Spherical Sedov Blast & Taylor-Green Vortex)

| 3D Spherical Sedov Blast | 3D Shock Propagation | 3D Taylor-Green Vortex |
| :---: | :---: | :---: |
| ![3D Sedov Volumetric](results/3d/sedov_3d_volumetric_64x64x64.png) | ![3D Sedov Animation](results/3d/anim_sedov_3d_64x64x64.gif) | ![3D Taylor-Green Vortex](results/3d/tgv_3d_volumetric_64x64x64.png) |

### 4. Unstructured 2D Triangular & 3D Tetrahedral Crouzeix-Raviart Meshes

| 2D Cylindrical Blast (7,200 triangles) | 3D Spherical Blast (63,888 distorted tetrahedra) |
| :---: | :---: |
| ![2D CR Cylindrical Blast](results/2d/sedov_cr2d_7200tri.png) | ![3D CR Tetrahedral Blast](results/3d/sedov_cr_3d_volumetric.png) |

### 5. 2D Fluid Dynamics Animations (Cartesian & Unstructured)

| Kelvin-Helmholtz Instability (180×180) | Gresho Vortex (100×100) | 2D Riemann Case 3 (180×180) | Unstructured CR Shock-Bubble (80×80) |
| :---: | :---: | :---: | :---: |
| ![2D Kelvin-Helmholtz](results/2d/anim_khi_180x180.gif) | ![2D Gresho Vortex](results/2d/anim_gresho_100x100.gif) | ![2D Riemann Case 3](results/2d/animated_2d/anim_case3_180x180.gif) | ![2D CR Shock-Bubble](results/2d/anim_shock_bubble_cr_80x80.gif) |

---

### 6. Additional Classic CFD Benchmarks (1D Blast Waves, 2D Double Mach Reflection & 3D KHI)

| 1D Woodward-Colella Blast Waves | 2D Double Mach Reflection (Mach 10) | 3D Kelvin-Helmholtz Rolls |
| :---: | :---: | :---: |
| ![1D Woodward-Colella](results/1d/woodward_colella_1d.png) | ![2D Double Mach Reflection](results/2d/double_mach_reflection_2d.png) | ![3D Kelvin-Helmholtz](results/3d/khi_3d_64x64x64.png) |

---

### 7. Mesh Convergence, 3D VTK Animation & 2D Supersonic Jet Propulsion

| Mesh Convergence ($L^1$ Error) | 3D Sedov Blast Animation (VTK) | 2D Supersonic Jet Propulsion |
| :---: | :---: | :---: |
| ![Mesh Convergence](results/imex_convergence/mesh_convergence.png) | ![3D Sedov VTK GIF](results/3d/anim_sedov_3d_vtk.gif) | ![2D Jet Propulsion](results/2d/anim_jet_2d.gif) |

---

## Installation & Testing

```bash
pip install --no-build-isolation -e .
pytest -v
```

## Quick Start (Python)

```python
import numpy as np
from slp_solver import StaggeredMesh2D, IdealGasEOS, StaggeredEulerIMEXSolver2D

mesh = StaggeredMesh2D(nx=64, ny=64, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
eos = IdealGasEOS(gamma=1.4)
solver = StaggeredEulerIMEXSolver2D(mesh, eos, cfl=0.45, bc_type="periodic")

rho = np.ones((64, 64))
p = np.full((64, 64), 1.0 / (1.4 * 1e-6))  # Mach = 1e-3
ux = np.zeros((64, 65))
uy = np.zeros((65, 64))
e = eos.internal_energy(rho, p)

rho, e, ux, uy, n_steps = solver.run(rho, e, ux, uy, t_end=0.25)
```

## License

This project is licensed under the [MIT License](LICENSE).

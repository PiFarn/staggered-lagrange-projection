# Staggered Lagrange-Projection (SLP) Euler Solver

[![C++17 & Python CI](https://github.com)](https://github.com)


Solveur haute performance **C++17 / OpenMP** avec interface **Python (`pybind11`)** pour les équations d'Euler compressibles en formulation **Lagrange-Projection décalée (Staggered Lagrange-Projection / MAC & Crouzeix-Raviart)**, incluant les schémas **Explicite All-Mach** et **IMEX (Implicite-Explicite)**.

## Fonctionnalités principales

* **Solveurs Explicites 1D, 2D et 3D Cartésiens (MAC)** :
  * Maillages uniformes et **maillages étirés non-uniformes** (\(\Delta x_i, \Delta y_j, \Delta z_k\) variables via `from_stretched`).
  * Conditions aux limites de **Neumann** et **Périodiques**.
  * Préservation exacte des discontinuités de contact et des écoulements stationnaires, conservation stricte de la masse et de l'énergie totale.
* **Solveurs IMEX (Implicite-Explicite) 1D, 2D et 3D** :
  * Phase acoustique implicite résolue sur la pression \(\Pi^{\sharp}\) (algorithme exact de **Thomas / Sherman-Morrison** en 1D, **Gradient Conjugué préconditionné Jacobi** parallélisé OpenMP en 2D et 3D).
  * Pas de temps dicté uniquement par la vitesse matérielle \(\vert{}\mathbf{u}\vert{}\) (indépendant de la célérité du son c à très bas nombre de Mach \(M \ll 1\)).
* **Solveur 2D Non Structuré Triangulaire (Crouzeix-Raviart \(\mathbb{P}_1^{\text{nc}} \times \mathbb{P}_0\))** :
  * Densité et énergie interne aux centres des triangles, vitesses aux milieux des arêtes sur maillages irréguliers (`TriangularMesh2D`).

---

## Galerie de Validation & Benchmarks

### 1. Schéma IMEX vs Explicite à très bas Mach (M = 10⁻³)
Préservation du tourbillon stationnaire de Gresho en régime quasi-incompressible (M = 10⁻³) avec un pas de temps matériel ~ 400× supérieur à la limite CFL acoustique :

![Benchmark IMEX Gresho](results/benchmark_imex_gresho_M1e-03.png)

### 2. Maillages étirés non-uniformes (Tube de Sod 1D)
Raffinement local autour de la discontinuité de contact et du choc à nombre de mailles égal (\(n_x = 150\)) :

![Sod Uniforme vs Étiré](results/sod_uniform_vs_stretched.png)

### 3. Simulations 3D (Sedov Sphérique & Vortex de Taylor-Green)

| Explosion sphérique de Sedov 3D (64³) | Propagation de l'onde de choc 3D (GIF) | Vortex de Taylor-Green 3D (64³) |
| :---: | :---: | :---: |
| ![Sedov 3D Volumétrique](results/sedov_3d_volumetric_64x64x64.png) | ![Sedov 3D Animation](results/anim_sedov_3d_64x64x64.gif) | ![Taylor-Green 3D](results/tgv_3d_volumetric_64x64x64.png) |

---

### 4. Maillages Non Structurés Triangulaires (Crouzeix-Raviart)
| Explosion Cylindrique 2D (7 200 triangles) | Explosion Sphérique 3D (24 576 tétraèdres) |

| :---: | :---: |
| ![Blast Cylindrique CR 2D](results/sedov_cr2d_7200tri.png) | ![Blast Sphérique CR 3D](results/sedov_cr_3d_volumetric_16x16x16.png) |

---

### 5. Dynamique des Fluides 2D (Animations Cartésiennes & Non Structurées)

| Instabilité de Kelvin-Helmholtz (180×180) | Tourbillon de Gresho (100×100) | Choc-Bulle Triangulaire CR (80×80) |
| :---: | :---: | :---: |
| ![Kelvin-Helmholtz 2D](results/animated_2d/anim_khi_180x180.gif) | ![Gresho 2D](results/animated_2d/anim_gresho_100x100.gif) | ![Choc-Bulle CR 2D](results/animated_2d/anim_shock_bubble_cr_80x80.gif) |

---

## Installation et Tests

```bash
pip install --no-build-isolation -e .
pytest -v
```

## Démarrage rapide (Python)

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

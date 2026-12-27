#pragma once
#include <cstddef>
#include <cstdint>

namespace slp {

double compute_dt_cr_2d(
    const double* __restrict__ rho,
    const double* __restrict__ e,
    const double* __restrict__ ux,
    const double* __restrict__ uy,
    const double* __restrict__ cell_area,
    const double* __restrict__ edge_length,
    const double* __restrict__ edge_normal,
    const int32_t* __restrict__ cell_edges,
    std::size_t n_cells,
    double gamma,
    double cfl
);

void step_euler_cr_2d(
    double* __restrict__ rho,
    double* __restrict__ e,
    double* __restrict__ ux,
    double* __restrict__ uy,
    const double* __restrict__ cell_area,
    const double* __restrict__ dual_volume,
    const double* __restrict__ edge_length,
    const double* __restrict__ edge_normal,
    const int32_t* __restrict__ edge_cells,
    const int32_t* __restrict__ cell_edges,
    const double* __restrict__ cell_edge_signs,
    std::size_t n_cells,
    std::size_t n_edges,
    double dt,
    double gamma
);

std::size_t run_euler_cr_2d(
    double* __restrict__ rho,
    double* __restrict__ e,
    double* __restrict__ ux,
    double* __restrict__ uy,
    const double* __restrict__ cell_area,
    const double* __restrict__ dual_volume,
    const double* __restrict__ edge_length,
    const double* __restrict__ edge_normal,
    const int32_t* __restrict__ edge_cells,
    const int32_t* __restrict__ cell_edges,
    const double* __restrict__ cell_edge_signs,
    std::size_t n_cells,
    std::size_t n_edges,
    double t_end,
    double gamma,
    double cfl
);


double compute_dt_imex_cr_2d(
    const double* __restrict__ rho,
    const double* __restrict__ e,
    const double* __restrict__ ux,
    const double* __restrict__ uy,
    const double* __restrict__ cell_area,
    const double* __restrict__ edge_length,
    const double* __restrict__ edge_normal,
    const int32_t* __restrict__ cell_edges,
    std::size_t n_cells,
    double gamma,
    double cfl
);

void step_euler_imex_cr_2d(
    double* __restrict__ rho,
    double* __restrict__ e,
    double* __restrict__ ux,
    double* __restrict__ uy,
    const double* __restrict__ cell_area,
    const double* __restrict__ dual_volume,
    const double* __restrict__ edge_length,
    const double* __restrict__ edge_normal,
    const int32_t* __restrict__ edge_cells,
    const int32_t* __restrict__ cell_edges,
    const double* __restrict__ cell_edge_signs,
    std::size_t n_cells,
    std::size_t n_edges,
    double dt,
    double gamma,
    double* max_cfl_ratio = nullptr
);

std::size_t run_euler_imex_cr_2d(
    double* __restrict__ rho,
    double* __restrict__ e,
    double* __restrict__ ux,
    double* __restrict__ uy,
    const double* __restrict__ cell_area,
    const double* __restrict__ dual_volume,
    const double* __restrict__ edge_length,
    const double* __restrict__ edge_normal,
    const int32_t* __restrict__ edge_cells,
    const int32_t* __restrict__ cell_edges,
    const double* __restrict__ cell_edge_signs,
    std::size_t n_cells,
    std::size_t n_edges,
    double t_end,
    double gamma,
    double cfl
);
} // namespace slp

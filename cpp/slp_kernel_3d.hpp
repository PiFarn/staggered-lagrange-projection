#pragma once
#include <cstddef>

namespace slp {

double compute_dt_3d(
    const double* rho, const double* e,
    const double* ux, const double* uy, const double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double gamma, double cfl
);

void step_euler_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double dt, double gamma, bool periodic
);

std::size_t run_euler_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double t_end, double gamma, double cfl, bool periodic
);


double compute_dt_imex_3d(
    const double* rho, const double* e,
    const double* ux, const double* uy, const double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double gamma, double cfl
);

void step_euler_imex_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double dt, double gamma, bool periodic,
    double* max_cfl_ratio = nullptr
);

std::size_t run_euler_imex_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double t_end, double gamma, double cfl, bool periodic
);

} // namespace slp

#pragma once
#include <cstddef>

namespace slp {

double compute_dt_1d(
    const double* rho, const double* e, const double* u,
    const double* dx, std::size_t nx, double gamma, double cfl
);

void step_euler_1d(
    double* rho, double* e, double* u,
    const double* dx, std::size_t nx, double dt, double gamma, bool periodic
);

std::size_t run_euler_1d(
    double* rho, double* e, double* u,
    const double* dx, std::size_t nx, double t_end, double gamma, double cfl, bool periodic
);

double compute_dt_2d(
    const double* rho, const double* e, const double* ux, const double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double gamma, double cfl, bool periodic
);

void step_euler_2d(
    double* rho, double* e, double* ux, double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double dt, double gamma, bool periodic
);

std::size_t run_euler_2d(
    double* rho, double* e, double* ux, double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double t_end, double gamma, double cfl, bool periodic
);


double compute_dt_imex_1d(
    const double* rho, const double* e, const double* u,
    const double* dx, std::size_t nx, double gamma, double cfl
);

void step_euler_imex_1d(
    double* rho, double* e, double* u,
    const double* dx, std::size_t nx, double dt, double gamma, bool periodic,
    double* max_cfl_ratio = nullptr
);

std::size_t run_euler_imex_1d(
    double* rho, double* e, double* u,
    const double* dx, std::size_t nx, double t_end, double gamma, double cfl, bool periodic
);


double compute_dt_imex_2d(
    const double* rho, const double* e, const double* ux, const double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double gamma, double cfl
);

void step_euler_imex_2d(
    double* rho, double* e, double* ux, double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double dt, double gamma, bool periodic,
    double* max_cfl_ratio = nullptr
);

std::size_t run_euler_imex_2d(
    double* rho, double* e, double* ux, double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double t_end, double gamma, double cfl, bool periodic
);

} // namespace slp

#pragma once
#include <cstddef>
#include <cstdint>

namespace slp {

double compute_dt_cr_3d(
    const double* rho, const double* e,
    const double* ux, const double* uy, const double* uz,
    const double* cell_vol, const double* face_area,
    const double* face_normal, const int32_t* cell_faces,
    std::size_t n_cells, double gamma, double cfl
);

void step_euler_cr_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* cell_vol, const double* dual_vol,
    const double* face_area, const double* face_normal,
    const int32_t* face_cells, const int32_t* cell_faces,
    const double* cell_face_signs,
    std::size_t n_cells, std::size_t n_faces,
    double dt, double gamma
);

std::size_t run_euler_cr_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* cell_vol, const double* dual_vol,
    const double* face_area, const double* face_normal,
    const int32_t* face_cells, const int32_t* cell_faces,
    const double* cell_face_signs,
    std::size_t n_cells, std::size_t n_faces,
    double t_end, double gamma, double cfl
);


double compute_dt_imex_cr_3d(
    const double* rho, const double* e,
    const double* ux, const double* uy, const double* uz,
    const double* cell_vol, const double* face_area,
    const double* face_normal, const int32_t* cell_faces,
    std::size_t n_cells, double gamma, double cfl
);

void step_euler_imex_cr_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* cell_vol, const double* dual_vol,
    const double* face_area, const double* face_normal,
    const int32_t* face_cells, const int32_t* cell_faces,
    const double* cell_face_signs,
    std::size_t n_cells, std::size_t n_faces,
    double dt, double gamma, double* max_cfl_ratio = nullptr
);

std::size_t run_euler_imex_cr_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* cell_vol, const double* dual_vol,
    const double* face_area, const double* face_normal,
    const int32_t* face_cells, const int32_t* cell_faces,
    const double* cell_face_signs,
    std::size_t n_cells, std::size_t n_faces,
    double t_end, double gamma, double cfl
);
} // namespace slp

#include "slp_cr_3d_kernel.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace slp {

double compute_dt_cr_3d(
    const double* rho, const double* e,
    const double* ux, const double* uy, const double* uz,
    const double* cell_vol, const double* face_area,
    const double* face_normal, const int32_t* cell_faces,
    std::size_t n_cells, double gamma, double cfl
) {
    const double gm1 = gamma - 1.0;
    double dt_min = 1e30;

    #pragma omp parallel for reduction(min:dt_min) schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double r = std::max(rho[c], 1e-8);
        const double p = std::max(gm1 * r * e[c], 1e-14);
        const double cs = std::sqrt(gamma * p / r);
        double sum_flux = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            const double vn = ux[f] * face_normal[3 * f]
                            + uy[f] * face_normal[3 * f + 1]
                            + uz[f] * face_normal[3 * f + 2];
            sum_flux += face_area[f] * (std::abs(vn) + cs);
        }
        if (sum_flux > 0.0) {
            dt_min = std::min(dt_min, cell_vol[c] / sum_flux);
        }
    }
    return (dt_min < 1e29) ? (cfl * dt_min) : 0.0;
}

void step_euler_cr_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* cell_vol, const double* dual_vol,
    const double* face_area, const double* face_normal,
    const int32_t* face_cells, const int32_t* cell_faces,
    const double* cell_face_signs,
    std::size_t n_cells, std::size_t n_faces,
    double dt, double gamma
) {
    const double gm1 = gamma - 1.0;
    std::vector<double> ro(n_cells), eo(n_cells), eto(n_cells), Pi(n_cells), vs(n_cells), asq(n_cells);
    std::vector<double> uxo(ux, ux + n_faces), uyo(uy, uy + n_faces), uzo(uz, uz + n_faces);

    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double r = std::max(rho[c], 1e-8), ei = std::max(e[c], 1e-14);
        const double p = std::max(gm1 * r * ei, 1e-14), cs = std::sqrt(gamma * p / r);
        double u2_sum = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            u2_sum += ux[f] * ux[f] + uy[f] * uy[f] + uz[f] * uz[f];
        }
        ro[c] = r; eo[c] = ei;
        eto[c] = ei + 0.125 * u2_sum;
        Pi[c] = p; vs[c] = cs; asq[c] = r * r * cs * cs;
    }

    std::vector<double> rf_old(n_faces), uxs(n_faces), uys(n_faces), uzs(n_faces);
    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        const double nx = face_normal[3 * f], ny = face_normal[3 * f + 1], nz = face_normal[3 * f + 2];
        if (cR < 0) {
            rf_old[f] = ro[cL];
            const double vn = uxo[f] * nx + uyo[f] * ny + uzo[f] * nz;
            uxs[f] = uxo[f] - vn * nx;
            uys[f] = uyo[f] - vn * ny;
            uzs[f] = uzo[f] - vn * nz;
        } else {
            const double rf = (cell_vol[cL] * ro[cL] + cell_vol[cR] * ro[cR]) / (4.0 * dual_vol[f]);
            const double cf = 0.5 * (vs[cL] + vs[cR]);
            rf_old[f] = rf;
            const double du_n = 0.5 * (Pi[cR] - Pi[cL]) / (rf * cf);
            uxs[f] = uxo[f] - du_n * nx;
            uys[f] = uyo[f] - du_n * ny;
            uzs[f] = uzo[f] - du_n * nz;
        }
    }

    std::vector<double> Divu(n_cells), Jr(n_cells), rt(n_cells), Pit(n_cells);
    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double dtsv = dt / cell_vol[c];
        double div = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            const double vn = uxs[f] * face_normal[3 * f]
                            + uys[f] * face_normal[3 * f + 1]
                            + uzs[f] * face_normal[3 * f + 2];
            div += cell_face_signs[4 * c + m] * face_area[f] * vn;
        }
        Divu[c] = div;
        Jr[c] = std::max(1.0 + dtsv * div, 0.1);
        rt[c] = ro[c] / Jr[c];
        Pit[c] = Pi[c] - asq[c] * div * dtsv / ro[c];
    }

    std::vector<double> Jv(n_faces), rft(n_faces), uxt(n_faces), uyt(n_faces), uzt(n_faces), Pif(n_faces);
    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        const double nx = face_normal[3 * f], ny = face_normal[3 * f + 1], nz = face_normal[3 * f + 2];
        const double dtsvf = dt / dual_vol[f];
        if (cR < 0) {
            Jv[f] = std::max(1.0 + (dt / cell_vol[cL]) * Divu[cL], 0.1);
            rft[f] = rf_old[f] / Jv[f];
            uxt[f] = uxs[f]; uyt[f] = uys[f]; uzt[f] = uzs[f];
            Pif[f] = Pit[cL];
        } else {
            const double div_f = 0.5 * (Divu[cL] + Divu[cR]);
            Jv[f] = std::max(1.0 + dtsvf * div_f, 0.1);
            rft[f] = rf_old[f] / Jv[f];
            const double acc = (face_area[f] * (Pit[cR] - Pit[cL]) * dtsvf) / rf_old[f];
            uxt[f] = uxo[f] - acc * nx;
            uyt[f] = uyo[f] - acc * ny;
            uzt[f] = uzo[f] - acc * nz;
            const double mL = ro[cL] * cell_vol[cL], mR = ro[cR] * cell_vol[cR];
            const double ph = mR / (mL + mR);
            Pif[f] = ph * Pit[cL] + (1.0 - ph) * Pit[cR];
        }
    }

    std::vector<double> Fmass(n_faces);
    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        const double vn = uxs[f] * face_normal[3 * f]
                        + uys[f] * face_normal[3 * f + 1]
                        + uzs[f] * face_normal[3 * f + 2];
        if (cR < 0) Fmass[f] = 0.0;
        else Fmass[f] = face_area[f] * vn * ((vn > 0.0) ? rt[cL] : rt[cR]);
    }

    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double bm = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            bm -= cell_face_signs[4 * c + m] * Fmass[f];
        }
        rho[c] = std::max(rt[c] * Jr[c] + bm * (dt / cell_vol[c]), 1e-4);
    }

    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        if (cR < 0) {
            ux[f] = uxt[f]; uy[f] = uyt[f]; uz[f] = uzt[f];
            continue;
        }
        double bx = 0.0, by = 0.0, bz = 0.0;
        const int32_t cells[2] = {cL, cR};
        for (int side = 0; side < 2; ++side) {
            const int32_t c = cells[side];
            for (int m = 0; m < 4; ++m) {
                const int32_t fk = cell_faces[4 * c + m];
                const double fm = 0.25 * cell_face_signs[4 * c + m] * Fmass[fk];
                const int32_t c_up = (fm > 0.0) ? c : ((face_cells[2 * fk] == c) ? face_cells[2 * fk + 1] : face_cells[2 * fk]);
                double ux_up = uxt[fk], uy_up = uyt[fk], uz_up = uzt[fk];
                if (c_up >= 0) {
                    ux_up = 0.25 * (uxt[cell_faces[4 * c_up]] + uxt[cell_faces[4 * c_up + 1]] + uxt[cell_faces[4 * c_up + 2]] + uxt[cell_faces[4 * c_up + 3]]);
                    uy_up = 0.25 * (uyt[cell_faces[4 * c_up]] + uyt[cell_faces[4 * c_up + 1]] + uyt[cell_faces[4 * c_up + 2]] + uyt[cell_faces[4 * c_up + 3]]);
                    uz_up = 0.25 * (uzt[cell_faces[4 * c_up]] + uzt[cell_faces[4 * c_up + 1]] + uzt[cell_faces[4 * c_up + 2]] + uzt[cell_faces[4 * c_up + 3]]);
                }
                bx -= fm * ux_up;
                by -= fm * uy_up;
                bz -= fm * uz_up;
            }
        }
        const double rfn = std::max((cell_vol[cL] * rho[cL] + cell_vol[cR] * rho[cR]) / (4.0 * dual_vol[f]), 1e-8);
        const double dtsvf = dt / dual_vol[f];
        ux[f] = (rft[f] * uxt[f] * Jv[f] + bx * dtsvf) / rfn;
        uy[f] = (rft[f] * uyt[f] * Jv[f] + by * dtsvf) / rfn;
        uz[f] = (rft[f] * uzt[f] * Jv[f] + bz * dtsvf) / rfn;
    }

    std::vector<double> ret(n_cells), Fe(n_faces);
    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double dtsv = dt / cell_vol[c];
        double w = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            const double vn = uxs[f] * face_normal[3 * f]
                            + uys[f] * face_normal[3 * f + 1]
                            + uzs[f] * face_normal[3 * f + 2];
            w += cell_face_signs[4 * c + m] * face_area[f] * Pif[f] * vn;
        }
        ret[c] = rt[c] * ((ro[c] * eto[c] - w * dtsv) / ro[c]);
    }

    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        const double vn = uxs[f] * face_normal[3 * f]
                        + uys[f] * face_normal[3 * f + 1]
                        + uzs[f] * face_normal[3 * f + 2];
        if (cR < 0) Fe[f] = 0.0;
        else Fe[f] = face_area[f] * vn * ((vn > 0.0) ? ret[cL] : ret[cR]);
    }

    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double dtsv = dt / cell_vol[c];
        double be = 0.0, u2_sum = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            be -= cell_face_signs[4 * c + m] * Fe[f];
            u2_sum += ux[f] * ux[f] + uy[f] * uy[f] + uz[f] * uz[f];
        }
        const double eu = (ret[c] * Jr[c] + be * dtsv) / rho[c];
        const double ec = eu - 0.125 * u2_sum;
        if (ec <= 1e-5 || rho[c] <= 2e-3) {
            e[c] = std::clamp(eo[c] - (Pit[c] * Divu[c] * dtsv) / ro[c], 1e-12, 10.0);
        } else {
            e[c] = ec;
        }
    }
}

std::size_t run_euler_cr_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* cell_vol, const double* dual_vol,
    const double* face_area, const double* face_normal,
    const int32_t* face_cells, const int32_t* cell_faces,
    const double* cell_face_signs,
    std::size_t n_cells, std::size_t n_faces,
    double t_end, double gamma, double cfl
) {
    double t = 0.0;
    std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 20000) throw std::runtime_error("CR 3D solver exceeded max_steps.");
        double dt = compute_dt_cr_3d(rho, e, ux, uy, uz, cell_vol, face_area, face_normal, cell_faces, n_cells, gamma, cfl);
        if (!(dt > 1e-10)) throw std::runtime_error("CR 3D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        step_euler_cr_3d(rho, e, ux, uy, uz, cell_vol, dual_vol, face_area, face_normal, face_cells, cell_faces, cell_face_signs, n_cells, n_faces, dt, gamma);
        t += dt; ++n_steps;
    }
    return n_steps;
}

} // namespace slp

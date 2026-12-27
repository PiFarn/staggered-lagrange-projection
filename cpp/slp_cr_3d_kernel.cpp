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
        if (n_steps >= 100000) throw std::runtime_error("CR 3D solver exceeded max_steps.");
        double dt = compute_dt_cr_3d(rho, e, ux, uy, uz, cell_vol, face_area, face_normal, cell_faces, n_cells, gamma, cfl);
        if (!(dt > 1e-10)) throw std::runtime_error("CR 3D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        step_euler_cr_3d(rho, e, ux, uy, uz, cell_vol, dual_vol, face_area, face_normal, face_cells, cell_faces, cell_face_signs, n_cells, n_faces, dt, gamma);
        t += dt; ++n_steps;
    }
    return n_steps;
}


double compute_dt_imex_cr_3d(
    const double* rho, const double* e,
    const double* ux, const double* uy, const double* uz,
    const double* cell_vol, const double* face_area,
    const double* face_normal, const int32_t* cell_faces,
    std::size_t n_cells, double gamma, double cfl
) {
    (void)rho; (void)e; (void)gamma;
    double dt_min = 1e30;
    #pragma omp parallel for reduction(min:dt_min) schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double sum_flux = 0.0, area_sum = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            const double vn = ux[f] * face_normal[3 * f] + uy[f] * face_normal[3 * f + 1] + uz[f] * face_normal[3 * f + 2];
            sum_flux += face_area[f] * std::abs(vn);
            area_sum += face_area[f];
        }
        dt_min = std::min(dt_min, cell_vol[c] / std::max(sum_flux, 1e-3 * area_sum));
    }
    return (dt_min < 1e29) ? (cfl * dt_min) : 0.0;
}

void step_euler_imex_cr_3d(
    double* rho, double* e, double* ux, double* uy, double* uz,
    const double* cell_vol, const double* dual_vol,
    const double* face_area, const double* face_normal,
    const int32_t* face_cells, const int32_t* cell_faces,
    const double* cell_face_signs, std::size_t n_cells, std::size_t n_faces,
    double dt, double gamma, double* max_cfl_ratio
) {
    const double gm1 = gamma - 1.0, whitham = 1.05;
    std::vector<double> ro(n_cells), eo(n_cells), Pi(n_cells), a_cell(n_cells), asq(n_cells);
    std::vector<double> uxo(ux, ux + n_faces), uyo(uy, uy + n_faces), uzo(uz, uz + n_faces);

    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double r = std::max(rho[c], 1e-8), ei = std::max(e[c], 1e-14);
        const double p = std::max(gm1 * r * ei, 1e-14), cs = std::sqrt(gamma * p / r);
        const double ak = whitham * r * cs;
        ro[c] = r; eo[c] = ei; Pi[c] = p; a_cell[c] = ak; asq[c] = ak * ak;
    }

    std::vector<double> rf_o(n_faces), af(n_faces), g_face(n_faces, 0.0);
    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        if (cR >= 0) {
            const double dKL = 0.25 * cell_vol[cL], dKR = 0.25 * cell_vol[cR], dSig = dual_vol[f];
            rf_o[f] = (dKL * ro[cL] + dKR * ro[cR]) / dSig;
            af[f]   = (dKL * a_cell[cL] + dKR * a_cell[cR]) / dSig;
            g_face[f] = dt * face_area[f] * (0.5 / af[f] + dt / (dSig * rf_o[f]));
        } else {
            rf_o[f] = ro[cL]; af[f] = a_cell[cL];
        }
    }

    std::vector<double> diag(n_cells), rhs(n_cells);
    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double wd = (cell_vol[c] * ro[c]) / asq[c];
        double d_sum = wd, div0 = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            if (face_cells[2 * f + 1] >= 0) {
                const double vn0 = uxo[f] * face_normal[3 * f] + uyo[f] * face_normal[3 * f + 1] + uzo[f] * face_normal[3 * f + 2];
                d_sum += g_face[f];
                div0 += cell_face_signs[4 * c + m] * face_area[f] * vn0;
            }
        }
        diag[c] = d_sum; rhs[c] = wd * Pi[c] - dt * div0;
    }

    std::vector<double> Pit = Pi, r_cg(n_cells), z_cg(n_cells), p_cg(n_cells), Ap(n_cells);
    auto apply_A = [&](const std::vector<double>& xin, std::vector<double>& yout) {
        #pragma omp parallel for schedule(static) if(n_cells >= 2000)
        for (std::size_t c = 0; c < n_cells; ++c) {
            double val = diag[c] * xin[c];
            for (int m = 0; m < 4; ++m) {
                const int32_t f = cell_faces[4 * c + m], cR = face_cells[2 * f + 1];
                if (cR >= 0) {
                    const int32_t c_nb = (face_cells[2 * f] == static_cast<int32_t>(c)) ? cR : face_cells[2 * f];
                    val -= g_face[f] * xin[c_nb];
                }
            }
            yout[c] = val;
        }
    };
    apply_A(Pit, Ap); double rz_old = 0.0, rhs_n2 = 0.0;
    for (std::size_t c = 0; c < n_cells; ++c) { r_cg[c] = rhs[c] - Ap[c]; z_cg[c] = r_cg[c] / diag[c]; p_cg[c] = z_cg[c]; rz_old += r_cg[c] * z_cg[c]; rhs_n2 += rhs[c] * rhs[c]; }
    const double tol2 = 1e-26 * std::max(rhs_n2, 1.0);
    for (int it = 0; it < 1000; ++it) {
        if (rz_old <= tol2) break;
        apply_A(p_cg, Ap); double pAp = 0.0;
        for (std::size_t c = 0; c < n_cells; ++c) pAp += p_cg[c] * Ap[c];
        if (pAp <= 0.0) break;
        const double alpha = rz_old / pAp; double rz_new = 0.0;
        for (std::size_t c = 0; c < n_cells; ++c) { Pit[c] += alpha * p_cg[c]; r_cg[c] -= alpha * Ap[c]; z_cg[c] = r_cg[c] / diag[c]; rz_new += r_cg[c] * z_cg[c]; }
        const double beta = rz_new / rz_old;
        for (std::size_t c = 0; c < n_cells; ++c) p_cg[c] = z_cg[c] + beta * p_cg[c];
        rz_old = rz_new;
    }

    std::vector<double> uxt(n_faces), uyt(n_faces), uzt(n_faces), un_star(n_faces);
    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        const double nx = face_normal[3 * f], ny = face_normal[3 * f + 1], nz = face_normal[3 * f + 2];
        const double vn0 = uxo[f] * nx + uyo[f] * ny + uzo[f] * nz;
        if (cR >= 0) {
            const double dPi = Pit[cR] - Pit[cL];
            const double du_n = -(dt * face_area[f] / (dual_vol[f] * rf_o[f])) * dPi;
            uxt[f] = uxo[f] + du_n * nx; uyt[f] = uyo[f] + du_n * ny; uzt[f] = uzo[f] + du_n * nz;
            un_star[f] = (vn0 + du_n) - (0.5 / af[f]) * dPi;
        } else {
            uxt[f] = uxo[f] - vn0 * nx; uyt[f] = uyo[f] - vn0 * ny; uzt[f] = uzo[f] - vn0 * nz;
            un_star[f] = 0.0;
        }
    }

    std::vector<double> Divu(n_cells), rt(n_cells), et(n_cells);
    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double vol = cell_vol[c], dK = 0.25 * vol;
        double div_u = 0.0, S_tild = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            div_u += cell_face_signs[4 * c + m] * face_area[f] * un_star[f];
            const double dux = uxt[f] - uxo[f], duy = uyt[f] - uyo[f], duz = uzt[f] - uzo[f];
            S_tild += (dK / dt) * 0.5 * ro[c] * (dux * dux + duy * duy + duz * duz);
            const int32_t cR = face_cells[2 * f + 1];
            if (cR >= 0) {
                const int32_t c_nb = (face_cells[2 * f] == static_cast<int32_t>(c)) ? cR : face_cells[2 * f];
                const double dPi = Pit[c_nb] - Pit[c];
                S_tild += (dK / dual_vol[f]) * (0.5 / af[f]) * face_area[f] * dPi * dPi;
            }
        }
        div_u /= vol; Divu[c] = div_u;
        rt[c] = ro[c] / std::max(1.0 + dt * div_u, 1e-8);
        et[c] = eo[c] + (dt / (vol * ro[c])) * (S_tild - vol * Pit[c] * div_u);
    }
    std::vector<double> rft(n_faces), Fmass(n_faces, 0.0);
    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        if (cR >= 0) {
            rft[f] = (0.25 * cell_vol[cL] * rt[cL] + 0.25 * cell_vol[cR] * rt[cR]) / dual_vol[f];
            Fmass[f] = face_area[f] * un_star[f] * ((un_star[f] > 0.0) ? rt[cL] : rt[cR]);
        } else { rft[f] = rt[cL]; }
    }

    std::vector<double> rho_new(n_cells);
    #pragma omp parallel for schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double bm = 0.0;
        for (int m = 0; m < 4; ++m) bm -= cell_face_signs[4 * c + m] * Fmass[cell_faces[4 * c + m]];
        rho_new[c] = std::max(ro[c] + (dt / cell_vol[c]) * bm, 1e-12);
        rho[c] = rho_new[c];
    }

    // Exact anti-symmetric dual fluxes on tetrahedra: F_{sigma,eps} = (F_out[j] - F_out[i]) / 4 (Eq. 123)
    std::vector<double> bal_ux(n_faces, 0.0), bal_uy(n_faces, 0.0), bal_uz(n_faces, 0.0), f_pos_dual(n_faces, 0.0);
    std::vector<double> cell_f_ij(6 * n_cells), cell_ux_up(6 * n_cells), cell_uy_up(6 * n_cells), cell_uz_up(6 * n_cells);
    const int pairs[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};

    for (std::size_t c = 0; c < n_cells; ++c) {
        int32_t fl[4]; double F_out[4];
        for (int m = 0; m < 4; ++m) { fl[m] = cell_faces[4 * c + m]; F_out[m] = cell_face_signs[4 * c + m] * Fmass[fl[m]]; }
        for (int p = 0; p < 6; ++p) {
            const int i = pairs[p][0], j = pairs[p][1];
            const double f_ij = 0.25 * (F_out[j] - F_out[i]);
            const int32_t fi = fl[i], fj = fl[j];
            const double ux_up = (f_ij >= 0.0) ? uxt[fi] : uxt[fj];
            const double uy_up = (f_ij >= 0.0) ? uyt[fi] : uyt[fj];
            const double uz_up = (f_ij >= 0.0) ? uzt[fi] : uzt[fj];
            cell_f_ij[6 * c + p] = f_ij; cell_ux_up[6 * c + p] = ux_up; cell_uy_up[6 * c + p] = uy_up; cell_uz_up[6 * c + p] = uz_up;
            bal_ux[fi] += f_ij * ux_up; bal_uy[fi] += f_ij * uy_up; bal_uz[fi] += f_ij * uz_up;
            bal_ux[fj] -= f_ij * ux_up; bal_uy[fj] -= f_ij * uy_up; bal_uz[fj] -= f_ij * uz_up;
            if (f_ij > 0.0) f_pos_dual[fi] += f_ij; else f_pos_dual[fj] -= f_ij;
        }
    }

    double local_cfl_max = 0.0;
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        if (cR < 0) { ux[f] = uxt[f]; uy[f] = uyt[f]; uz[f] = uzt[f]; continue; }
        const double dKL = 0.25 * cell_vol[cL], dKR = 0.25 * cell_vol[cR], dSig = dual_vol[f];
        local_cfl_max = std::max(local_cfl_max, (dt * f_pos_dual[f]) / (dSig * rf_o[f]));
        const double rho_div_D = dKL * rt[cL] * Divu[cL] + dKR * rt[cR] * Divu[cR];
        const double rfn = std::max((dKL * rho_new[cL] + dKR * rho_new[cR]) / dSig, 1e-12);
        ux[f] = (dSig * rft[f] * uxt[f] - dt * bal_ux[f] + dt * uxt[f] * rho_div_D) / (dSig * rfn);
        uy[f] = (dSig * rft[f] * uyt[f] - dt * bal_uy[f] + dt * uyt[f] * rho_div_D) / (dSig * rfn);
        uz[f] = (dSig * rft[f] * uzt[f] - dt * bal_uz[f] + dt * uzt[f] * rho_div_D) / (dSig * rfn);
    }

    std::vector<double> rhoe_int_t(n_cells), Fe_int(n_faces, 0.0);
    for (std::size_t c = 0; c < n_cells; ++c) rhoe_int_t[c] = rt[c] * et[c];
    #pragma omp parallel for schedule(static) if(n_faces >= 2000)
    for (std::size_t f = 0; f < n_faces; ++f) {
        const int32_t cL = face_cells[2 * f], cR = face_cells[2 * f + 1];
        if (cR >= 0) Fe_int[f] = face_area[f] * un_star[f] * ((un_star[f] > 0.0) ? rhoe_int_t[cL] : rhoe_int_t[cR]);
    }

    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(n_cells >= 2000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double vol = cell_vol[c], dK = 0.25 * vol;
        double be = 0.0, u_in = 0.0, S_kin_K = 0.0;
        for (int m = 0; m < 4; ++m) {
            const int32_t f = cell_faces[4 * c + m];
            const double sgn = cell_face_signs[4 * c + m];
            be -= sgn * Fe_int[f];
            u_in += face_area[f] * std::max(-sgn * un_star[f], 0.0);
            const double dux = ux[f] - uxt[f], duy = uy[f] - uyt[f], duz = uz[f] - uzt[f];
            S_kin_K += (dK / dt) * 0.5 * ro[c] * (dux * dux + duy * duy + duz * duz);
        }
        for (int p = 0; p < 6; ++p) {
            const int i = pairs[p][0], j = pairs[p][1];
            const int32_t fi = cell_faces[4 * c + i], fj = cell_faces[4 * c + j];
            const double f_ij = cell_f_ij[6 * c + p], ux_up = cell_ux_up[6 * c + p], uy_up = cell_uy_up[6 * c + p], uz_up = cell_uz_up[6 * c + p];
            const double duxi = ux[fi] - ux_up, duyi = uy[fi] - uy_up, duzi = uz[fi] - uz_up;
            const double duxj = ux[fj] - ux_up, duyj = uy[fj] - uy_up, duzj = uz[fj] - uz_up;
            S_kin_K -= 0.5 * f_ij * (duxi * duxi + duyi * duyi + duzi * duzi) - 0.5 * f_ij * (duxj * duxj + duyj * duyj + duzj * duzj);
        }
        local_cfl_max = std::max(local_cfl_max, (dt * u_in) / vol);
        const double rhoe_new = rhoe_int_t[c] * (1.0 + dt * Divu[c]) + (dt / vol) * (be + S_kin_K);
        e[c] = std::max(rhoe_new / rho_new[c], 1e-14);
    }
    if (max_cfl_ratio != nullptr) *max_cfl_ratio = local_cfl_max;
}

std::size_t run_euler_imex_cr_3d(
    double* rho, double* e, double* ux, double* uy, double* uz,
    const double* cell_vol, const double* dual_vol,
    const double* face_area, const double* face_normal,
    const int32_t* face_cells, const int32_t* cell_faces,
    const double* cell_face_signs, std::size_t n_cells, std::size_t n_faces,
    double t_end, double gamma, double cfl
) {
    std::vector<double> r_bak(n_cells), e_bak(n_cells), ux_bak(n_faces), uy_bak(n_faces), uz_bak(n_faces);
    double t = 0.0; std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 30000) throw std::runtime_error("IMEX CR-3D solver exceeded max_steps.");
        double dt = compute_dt_imex_cr_3d(rho, e, ux, uy, uz, cell_vol, face_area, face_normal, cell_faces, n_cells, gamma, cfl);
        if (!(dt > 1e-12)) throw std::runtime_error("IMEX CR-3D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        std::copy(rho, rho + n_cells, r_bak.begin()); std::copy(e, e + n_cells, e_bak.begin());
        std::copy(ux, ux + n_faces, ux_bak.begin()); std::copy(uy, uy + n_faces, uy_bak.begin()); std::copy(uz, uz + n_faces, uz_bak.begin());
        while (true) {
            double cfl_used = 0.0;
            step_euler_imex_cr_3d(rho, e, ux, uy, uz, cell_vol, dual_vol, face_area, face_normal, face_cells, cell_faces, cell_face_signs, n_cells, n_faces, dt, gamma, &cfl_used);
            if (cfl_used <= 1.0) break;
            dt *= 0.5;
            if (!(dt > 1e-12)) throw std::runtime_error("IMEX CR-3D CFL halving collapsed.");
            std::copy(r_bak.begin(), r_bak.end(), rho); std::copy(e_bak.begin(), e_bak.end(), e);
            std::copy(ux_bak.begin(), ux_bak.end(), ux); std::copy(uy_bak.begin(), uy_bak.end(), uy); std::copy(uz_bak.begin(), uz_bak.end(), uz);
        }
        t += dt; ++n_steps;
    }
    return n_steps;
}
} // namespace slp

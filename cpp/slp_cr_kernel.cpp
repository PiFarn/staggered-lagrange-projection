#include "slp_cr_kernel.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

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
) {
    const double gm1 = gamma - 1.0;
    std::vector<double> cell_dt(n_cells, 1.0);

    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double r = std::max(rho[c], 1e-8);
        const double p = std::max(gm1 * r * e[c], 1e-14);
        const double cs = std::sqrt(gamma * p / r);

        double sum_flux = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double nx = edge_normal[2 * f];
            const double ny = edge_normal[2 * f + 1];
            const double vn = std::abs(ux[f] * nx + uy[f] * ny);
            sum_flux += edge_length[f] * (vn + cs);
        }
        if (sum_flux > 0.0) {
            cell_dt[c] = cell_area[c] / sum_flux;
        }
    }

    const double dt_min = *std::min_element(cell_dt.begin(), cell_dt.end());
    return cfl * dt_min;
}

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
) {
    const double gm1 = gamma - 1.0;

    std::vector<double> rho_old(n_cells), eint_old(n_cells), etot_old(n_cells);
    std::vector<double> Pi(n_cells), vson(n_cells), asq(n_cells);

    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double r = std::max(rho[c], 1e-8);
        const double ei = std::max(e[c], 1e-14);
        const double p = gm1 * r * ei;
        const double cs = std::sqrt(gamma * p / r);

        double u2_sum = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            u2_sum += ux[f] * ux[f] + uy[f] * uy[f];
        }
        const double ecin = (1.0 / 6.0) * u2_sum;

        rho_old[c] = r;
        eint_old[c] = ei;
        etot_old[c] = ei + ecin;
        Pi[c] = p;
        vson[c] = cs;
        asq[c] = r * r * cs * cs;
    }

    // 1. Acoustic face velocities u_sharp and face impedances
    std::vector<double> rhof_old(n_edges), Df(n_edges), un_sharp(n_edges);
    std::vector<double> ux_sharp(n_edges), uy_sharp(n_edges);

    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f];
        const int32_t cR = edge_cells[2 * f + 1];
        const double nx = edge_normal[2 * f];
        const double ny = edge_normal[2 * f + 1];
        const double un_old = ux[f] * nx + uy[f] * ny;

        if (cR >= 0) {
            const double rf = 0.5 * (rho_old[cL] + rho_old[cR]);
            const double cf = 0.5 * (vson[cL] + vson[cR]);
            const double af = rf * cf;
            rhof_old[f] = rf;
            Df[f] = 1.0 / af;
            const double jump_un = -0.5 * (Pi[cR] - Pi[cL]) / af;
            un_sharp[f] = un_old + jump_un;
            ux_sharp[f] = ux[f] + jump_un * nx;
            uy_sharp[f] = uy[f] + jump_un * ny;
        } else {
            // Neumann / open boundary
            rhof_old[f] = rho_old[cL];
            Df[f] = 1.0 / (rho_old[cL] * vson[cL]);
            un_sharp[f] = un_old;
            ux_sharp[f] = ux[f];
            uy_sharp[f] = uy[f];
        }
    }

    // 2. Lagrangian divergence and intermediate pressure Pi_tild
    std::vector<double> Divu(n_cells), Jr(n_cells), rho_tild(n_cells), Pi_tild(n_cells);

    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double div = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double sgn = cell_edge_signs[3 * c + k];
            div += sgn * edge_length[f] * un_sharp[f];
        }
        div /= cell_area[c];
        Divu[c] = div;
        Jr[c] = std::max(1.0 + dt * div, 0.1);
        rho_tild[c] = rho_old[c] / Jr[c];
        Pi_tild[c] = Pi[c] - asq[c] * div * dt / rho_old[c];
    }

    // 3. Acoustic velocity update (ux_tild, uy_tild) and interface pressure Pif
    std::vector<double> ux_tild(n_edges), uy_tild(n_edges), Pif(n_edges), Jv(n_edges), rhof_tild(n_edges);

    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f];
        const int32_t cR = edge_cells[2 * f + 1];
        const double nx = edge_normal[2 * f];
        const double ny = edge_normal[2 * f + 1];
        const double len = edge_length[f];
        const double volf = dual_volume[f];

        if (cR >= 0) {
            const double dPi = Pi_tild[cR] - Pi_tild[cL];
            const double acc = (len * dPi * dt) / (volf * rhof_old[f]);
            ux_tild[f] = ux[f] - acc * nx;
            uy_tild[f] = uy[f] - acc * ny;

            const double mL = rho_old[cL] * cell_area[cL];
            const double mR = rho_old[cR] * cell_area[cR];
            const double phif = mR / (mL + mR);
            Pif[f] = phif * Pi_tild[cL] + (1.0 - phif) * Pi_tild[cR];

            const double div_f = (cell_area[cL] * Divu[cL] + cell_area[cR] * Divu[cR]) / (3.0 * volf);
            Jv[f] = std::max(1.0 + dt * div_f, 0.1);
            rhof_tild[f] = rhof_old[f] / Jv[f];
        } else {
            ux_tild[f] = ux[f];
            uy_tild[f] = uy[f];
            Pif[f] = Pi_tild[cL];
            Jv[f] = Jr[cL];
            rhof_tild[f] = rhof_old[f] / Jv[f];
        }
    }

    // 4. Primal mass fluxes and updated cell density
    std::vector<double> Fmass(n_edges);

    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f];
        const int32_t cR = edge_cells[2 * f + 1];
        const double us = un_sharp[f];
        const double r_up = (cR < 0) ? rho_tild[cL] : ((us > 0.0) ? rho_tild[cL] : rho_tild[cR]);
        Fmass[f] = edge_length[f] * us * r_up;
    }

    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double bal_mass = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double sgn = cell_edge_signs[3 * c + k];
            bal_mass -= sgn * Fmass[f];
        }
        rho[c] = std::max(rho_tild[c] * Jr[c] + (dt / cell_area[c]) * bal_mass, 1e-6);
    }

    // 5. Dual momentum transport across triangle diamond sub-cells
    std::vector<double> bal_ux(n_edges, 0.0), bal_uy(n_edges, 0.0);

    for (std::size_t c = 0; c < n_cells; ++c) {
        int32_t f_loc[3];
        double F_out[3];
        for (int k = 0; k < 3; ++k) {
            f_loc[k] = cell_edges[3 * c + k];
            F_out[k] = cell_edge_signs[3 * c + k] * Fmass[f_loc[k]];
        }
        // Internal dual flux between sub-cell i and sub-cell j inside triangle K:
        // Mass conservation on sub-cell V_{K,i} = |K|/3 requires:
        // sum_{j != i} F_dual(i -> j) = -F_out[i] + 1/3 * (F_out[0] + F_out[1] + F_out[2])
        // Exact anti-symmetric solution: F_dual(i -> j) = 1/3 * (F_out[j] - F_out[i])
        const int pairs[3][2] = {{0, 1}, {1, 2}, {2, 0}};
        for (int p = 0; p < 3; ++p) {
            const int i = pairs[p][0];
            const int j = pairs[p][1];
            const double f_ij = (F_out[j] - F_out[i]) / 3.0; // flux from i to j
            const int32_t fi = f_loc[i];
            const int32_t fj = f_loc[j];
            const double ux_up = (f_ij >= 0.0) ? ux_tild[fi] : ux_tild[fj];
            const double uy_up = (f_ij >= 0.0) ? uy_tild[fi] : uy_tild[fj];

            bal_ux[fi] -= f_ij * ux_up;
            bal_uy[fi] -= f_ij * uy_up;
            bal_ux[fj] += f_ij * ux_up;
            bal_uy[fj] += f_ij * uy_up;
        }
    }

    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f];
        const int32_t cR = edge_cells[2 * f + 1];
        if (cR < 0) {
            ux[f] = ux_tild[f];
            uy[f] = uy_tild[f];
            continue;
        }
        const double volf = dual_volume[f];
        // Dual mass conservation for uniform velocity preservation:
        // rhof_new * volf = rhof_tild * Jv * volf + dt * sum(F_dual)
        const double mass_f_old = rhof_tild[f] * Jv[f] * volf;
        const double mass_f_new = std::max(
            (cell_area[cL] * rho[cL] + cell_area[cR] * rho[cR]) / 3.0,
            1e-6 * volf
        );
        // Scale dual momentum flux by mass_f_new / (mass_f_old + dt * div_F) so uniform u is exact
        const double sum_f_dual = (
            (cell_area[cL] * (rho[cL] - rho_tild[cL] * Jr[cL]) +
             cell_area[cR] * (rho[cR] - rho_tild[cR] * Jr[cR])) / 3.0
        );
        const double denom = std::max(mass_f_old + sum_f_dual, 1e-6 * volf);
        ux[f] = (mass_f_old * ux_tild[f] + dt * bal_ux[f]) / denom;
        uy[f] = (mass_f_old * uy_tild[f] + dt * bal_uy[f]) / denom;
    }

    // 6. Total energy transport and internal energy recovery
    std::vector<double> rhoe_tild(n_cells), Fenergy(n_edges);

    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double div_pi_u = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double sgn = cell_edge_signs[3 * c + k];
            div_pi_u += sgn * edge_length[f] * Pif[f] * un_sharp[f];
        }
        div_pi_u /= cell_area[c];
        const double etot_tild = (rho_old[c] * etot_old[c] - dt * div_pi_u) / rho_old[c];
        rhoe_tild[c] = rho_tild[c] * etot_tild;
    }

    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f];
        const int32_t cR = edge_cells[2 * f + 1];
        const double us = un_sharp[f];
        const double re_up = (cR < 0) ? rhoe_tild[cL] : ((us > 0.0) ? rhoe_tild[cL] : rhoe_tild[cR]);
        Fenergy[f] = edge_length[f] * us * re_up;
    }

    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double bal_e = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double sgn = cell_edge_signs[3 * c + k];
            bal_e -= sgn * Fenergy[f];
        }
        const double etot_new = (rhoe_tild[c] * Jr[c] + (dt / cell_area[c]) * bal_e) / rho[c];

        double u2_sum = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            u2_sum += ux[f] * ux[f] + uy[f] * uy[f];
        }
        const double ecin_new = (1.0 / 6.0) * u2_sum;

        const double eint_cand = etot_new - ecin_new;
        if (eint_cand <= 1e-8) {
            const double eint_fb = eint_old[c] - (Pi_tild[c] * Divu[c] * dt) / rho_old[c];
            e[c] = std::max(eint_fb, 1e-12);
        } else {
            e[c] = eint_cand;
        }
    }
}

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
) {
    double t = 0.0;
    std::size_t n_steps = 0;
    const std::size_t max_steps = 25000;

    while (t < t_end - 1e-15) {
        if (n_steps >= max_steps) {
            throw std::runtime_error("CR-2D solver exceeded max_steps.");
        }
        double dt = compute_dt_cr_2d(
            rho, e, ux, uy, cell_area, edge_length, edge_normal, cell_edges, n_cells, gamma, cfl
        );
        if (!(dt > 1e-9)) {
            throw std::runtime_error("CR-2D solver stopped: time step collapsed.");
        }
        if (t + dt > t_end) {
            dt = t_end - t;
        }
        step_euler_cr_2d(
            rho, e, ux, uy, cell_area, dual_volume, edge_length, edge_normal,
            edge_cells, cell_edges, cell_edge_signs, n_cells, n_edges, dt, gamma
        );
        t += dt;
        ++n_steps;
    }
    return n_steps;
}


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
) {
    (void)rho; (void)e; (void)gamma;
    std::vector<double> cell_dt(n_cells, 1.0);
    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double sum_flux = 0.0, perim = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double vn = std::abs(ux[f] * edge_normal[2 * f] + uy[f] * edge_normal[2 * f + 1]);
            sum_flux += edge_length[f] * vn;
            perim += edge_length[f];
        }
        cell_dt[c] = cell_area[c] / std::max(sum_flux, 1e-3 * perim);
    }
    return cfl * (*std::min_element(cell_dt.begin(), cell_dt.end()));
}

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
    double* max_cfl_ratio
) {
    const double gm1 = gamma - 1.0, whitham = 1.05;
    std::vector<double> ro(n_cells), eo(n_cells), Pi(n_cells), a_cell(n_cells), asq(n_cells);
    std::vector<double> uxo(ux, ux + n_edges), uyo(uy, uy + n_edges);

    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double r = std::max(rho[c], 1e-8), ei = std::max(e[c], 1e-14);
        const double p = std::max(gm1 * r * ei, 1e-14), cs = std::sqrt(gamma * p / r);
        const double ak = whitham * r * cs;
        ro[c] = r; eo[c] = ei; Pi[c] = p; a_cell[c] = ak; asq[c] = ak * ak;
    }

    // Half-dual cells |D_{K,sigma}| = |K| / 3 (Eq. 17)
    std::vector<double> rf_o(n_edges), af(n_edges), g_edge(n_edges, 0.0);
    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f], cR = edge_cells[2 * f + 1];
        if (cR >= 0) {
            const double dKL = cell_area[cL] / 3.0, dKR = cell_area[cR] / 3.0, dSig = dual_volume[f];
            rf_o[f] = (dKL * ro[cL] + dKR * ro[cR]) / dSig;
            af[f]   = (dKL * a_cell[cL] + dKR * a_cell[cR]) / dSig;
            g_edge[f] = dt * edge_length[f] * (0.5 / af[f] + dt / (dSig * rf_o[f]));
        } else {
            rf_o[f] = ro[cL]; af[f] = a_cell[cL];
        }
    }

    // Symmetrized linear system for relaxation pressure Pi_tild (Eq. 128)
    std::vector<double> diag(n_cells), rhs(n_cells);
    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double wd = (cell_area[c] * ro[c]) / asq[c];
        double d_sum = wd, div0 = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double sgn = cell_edge_signs[3 * c + k];
            const double vn0 = uxo[f] * edge_normal[2 * f] + uyo[f] * edge_normal[2 * f + 1];
            if (edge_cells[2 * f + 1] >= 0) {
                d_sum += g_edge[f];
                div0 += sgn * edge_length[f] * vn0;
            }
        }
        diag[c] = d_sum;
        rhs[c] = wd * Pi[c] - dt * div0;
    }

    std::vector<double> Pit = Pi, r_cg(n_cells), z_cg(n_cells), p_cg(n_cells), Ap(n_cells);
    auto apply_A = [&](const std::vector<double>& xin, std::vector<double>& yout) {
        #pragma omp parallel for schedule(static) if(n_cells >= 5000)
        for (std::size_t c = 0; c < n_cells; ++c) {
            double val = diag[c] * xin[c];
            for (int k = 0; k < 3; ++k) {
                const int32_t f = cell_edges[3 * c + k];
                const int32_t cR = edge_cells[2 * f + 1];
                if (cR >= 0) {
                    const int32_t c_nb = (edge_cells[2 * f] == static_cast<int32_t>(c)) ? cR : edge_cells[2 * f];
                    val -= g_edge[f] * xin[c_nb];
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

    // Acoustic velocities u_tild (Eq. 57b) and interface normal flux velocities u_star (Eq. 20b)
    std::vector<double> uxt(n_edges), uyt(n_edges), un_star(n_edges);
    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f], cR = edge_cells[2 * f + 1];
        const double nx = edge_normal[2 * f], ny = edge_normal[2 * f + 1];
        const double vn0 = uxo[f] * nx + uyo[f] * ny;
        if (cR >= 0) {
            const double dPi = Pit[cR] - Pit[cL];
            const double du_n = -(dt * edge_length[f] / (dual_volume[f] * rf_o[f])) * dPi;
            uxt[f] = uxo[f] + du_n * nx; uyt[f] = uyo[f] + du_n * ny;
            un_star[f] = (vn0 + du_n) - (0.5 / af[f]) * dPi;
        } else {
            // Impermeability condition u.n = 0 on boundary faces (Eq. 13)
            uxt[f] = uxo[f] - vn0 * nx; uyt[f] = uyo[f] - vn0 * ny;
            un_star[f] = 0.0;
        }
    }

    // Divergence, acoustic density, and acoustic internal energy with S_tild_K (Eqs. 57c & 61)
    std::vector<double> Divu(n_cells), rt(n_cells), et(n_cells);
    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double vol = cell_area[c], dK = vol / 3.0;
        double div_u = 0.0, S_tild = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double sgn = cell_edge_signs[3 * c + k];
            div_u += sgn * edge_length[f] * un_star[f];
            const int32_t cR = edge_cells[2 * f + 1];
            const double dux = uxt[f] - uxo[f], duy = uyt[f] - uyo[f];
            S_tild += (dK / dt) * 0.5 * ro[c] * (dux * dux + duy * duy);
            if (cR >= 0) {
                const int32_t c_nb = (edge_cells[2 * f] == static_cast<int32_t>(c)) ? cR : edge_cells[2 * f];
                const double dPi = Pit[c_nb] - Pit[c];
                S_tild += (dK / dual_volume[f]) * (0.5 / af[f]) * edge_length[f] * dPi * dPi;
            }
        }
        div_u /= vol; Divu[c] = div_u;
        rt[c] = ro[c] / std::max(1.0 + dt * div_u, 1e-8);
        et[c] = eo[c] + (dt / (vol * ro[c])) * (S_tild - vol * Pit[c] * div_u);
    }
    std::vector<double> rft(n_edges), Fmass(n_edges, 0.0);
    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f], cR = edge_cells[2 * f + 1];
        if (cR >= 0) {
            rft[f] = ((cell_area[cL] / 3.0) * rt[cL] + (cell_area[cR] / 3.0) * rt[cR]) / dual_volume[f];
            Fmass[f] = edge_length[f] * un_star[f] * ((un_star[f] > 0.0) ? rt[cL] : rt[cR]);
        } else {
            rft[f] = rt[cL];
        }
    }

    std::vector<double> rho_new(n_cells);
    #pragma omp parallel for schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        double bm = 0.0;
        for (int k = 0; k < 3; ++k) bm -= cell_edge_signs[3 * c + k] * Fmass[cell_edges[3 * c + k]];
        rho_new[c] = std::max(ro[c] + (dt / cell_area[c]) * bm, 1e-12);
        rho[c] = rho_new[c];
    }

    // Dual fluxes F_{sigma,eps} = (F_out[j] - F_out[i]) / 3 (Table 5, Appendix A.2)
    std::vector<double> bal_ux(n_edges, 0.0), bal_uy(n_edges, 0.0), f_pos_dual(n_edges, 0.0);
    std::vector<double> cell_f_ij(3 * n_cells), cell_ux_up(3 * n_cells), cell_uy_up(3 * n_cells);
    const int pairs[3][2] = {{0, 1}, {1, 2}, {2, 0}};

    for (std::size_t c = 0; c < n_cells; ++c) {
        int32_t fl[3]; double F_out[3];
        for (int k = 0; k < 3; ++k) {
            fl[k] = cell_edges[3 * c + k];
            F_out[k] = cell_edge_signs[3 * c + k] * Fmass[fl[k]];
        }
        for (int p = 0; p < 3; ++p) {
            const int i = pairs[p][0], j = pairs[p][1];
            const double f_ij = (F_out[j] - F_out[i]) / 3.0;
            const int32_t fi = fl[i], fj = fl[j];
            const double ux_up = (f_ij >= 0.0) ? uxt[fi] : uxt[fj];
            const double uy_up = (f_ij >= 0.0) ? uyt[fi] : uyt[fj];
            cell_f_ij[3 * c + p] = f_ij; cell_ux_up[3 * c + p] = ux_up; cell_uy_up[3 * c + p] = uy_up;
            bal_ux[fi] += f_ij * ux_up; bal_uy[fi] += f_ij * uy_up;
            bal_ux[fj] -= f_ij * ux_up; bal_uy[fj] -= f_ij * uy_up;
            if (f_ij > 0.0) f_pos_dual[fi] += f_ij; else f_pos_dual[fj] -= f_ij;
        }
    }

    double local_cfl_max = 0.0;
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f], cR = edge_cells[2 * f + 1];
        if (cR < 0) { ux[f] = uxt[f]; uy[f] = uyt[f]; continue; }
        const double dKL = cell_area[cL] / 3.0, dKR = cell_area[cR] / 3.0, dSig = dual_volume[f];
        local_cfl_max = std::max(local_cfl_max, (dt * f_pos_dual[f]) / (dSig * rf_o[f]));
        const double rho_div_D = dKL * rt[cL] * Divu[cL] + dKR * rt[cR] * Divu[cR];
        const double rfn = std::max((dKL * rho_new[cL] + dKR * rho_new[cR]) / dSig, 1e-12);
        ux[f] = (dSig * rft[f] * uxt[f] - dt * bal_ux[f] + dt * uxt[f] * rho_div_D) / (dSig * rfn);
        uy[f] = (dSig * rft[f] * uyt[f] - dt * bal_uy[f] + dt * uyt[f] * rho_div_D) / (dSig * rfn);
    }

    // Internal energy fluxes (Eq. 62) and kinetic dissipation source S_K^{n+1} (Eq. 66, alpha=1)
    std::vector<double> rhoe_int_t(n_cells), Fe_int(n_edges, 0.0);
    for (std::size_t c = 0; c < n_cells; ++c) rhoe_int_t[c] = rt[c] * et[c];
    #pragma omp parallel for schedule(static) if(n_edges >= 5000)
    for (std::size_t f = 0; f < n_edges; ++f) {
        const int32_t cL = edge_cells[2 * f], cR = edge_cells[2 * f + 1];
        if (cR >= 0) Fe_int[f] = edge_length[f] * un_star[f] * ((un_star[f] > 0.0) ? rhoe_int_t[cL] : rhoe_int_t[cR]);
    }

    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(n_cells >= 5000)
    for (std::size_t c = 0; c < n_cells; ++c) {
        const double vol = cell_area[c], dK = vol / 3.0;
        double be = 0.0, u_in = 0.0, S_kin_K = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int32_t f = cell_edges[3 * c + k];
            const double sgn = cell_edge_signs[3 * c + k];
            be -= sgn * Fe_int[f];
            u_in += edge_length[f] * std::max(-sgn * un_star[f], 0.0);
            const double dux = ux[f] - uxt[f], duy = uy[f] - uyt[f];
            S_kin_K += (dK / dt) * 0.5 * ro[c] * (dux * dux + duy * duy);
        }
        for (int p = 0; p < 3; ++p) {
            const int i = pairs[p][0], j = pairs[p][1];
            const int32_t fi = cell_edges[3 * c + i], fj = cell_edges[3 * c + j];
            const double f_ij = cell_f_ij[3 * c + p], ux_up = cell_ux_up[3 * c + p], uy_up = cell_uy_up[3 * c + p];
            const double duxi = ux[fi] - ux_up, duyi = uy[fi] - uy_up;
            const double duxj = ux[fj] - ux_up, duyj = uy[fj] - uy_up;
            S_kin_K -= 0.5 * f_ij * (duxi * duxi + duyi * duyi) - 0.5 * f_ij * (duxj * duxj + duyj * duyj);
        }
        local_cfl_max = std::max(local_cfl_max, (dt * u_in) / vol);
        const double rhoe_new = rhoe_int_t[c] * (1.0 + dt * Divu[c]) + (dt / vol) * (be + S_kin_K);
        e[c] = std::max(rhoe_new / rho_new[c], 1e-14);
    }
    if (max_cfl_ratio != nullptr) *max_cfl_ratio = local_cfl_max;
}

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
) {
    std::vector<double> r_bak(n_cells), e_bak(n_cells), ux_bak(n_edges), uy_bak(n_edges);
    double t = 0.0; std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 50000) throw std::runtime_error("IMEX CR-2D solver exceeded max_steps.");
        double dt = compute_dt_imex_cr_2d(rho, e, ux, uy, cell_area, edge_length, edge_normal, cell_edges, n_cells, gamma, cfl);
        if (!(dt > 1e-12)) throw std::runtime_error("IMEX CR-2D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        std::copy(rho, rho + n_cells, r_bak.begin()); std::copy(e, e + n_cells, e_bak.begin());
        std::copy(ux, ux + n_edges, ux_bak.begin()); std::copy(uy, uy + n_edges, uy_bak.begin());
        while (true) {
            double cfl_used = 0.0;
            step_euler_imex_cr_2d(rho, e, ux, uy, cell_area, dual_volume, edge_length, edge_normal, edge_cells, cell_edges, cell_edge_signs, n_cells, n_edges, dt, gamma, &cfl_used);
            if (cfl_used <= 1.0) break;
            dt *= 0.5;
            if (!(dt > 1e-12)) throw std::runtime_error("IMEX CR-2D CFL halving collapsed.");
            std::copy(r_bak.begin(), r_bak.end(), rho); std::copy(e_bak.begin(), e_bak.end(), e);
            std::copy(ux_bak.begin(), ux_bak.end(), ux); std::copy(uy_bak.begin(), uy_bak.end(), uy);
        }
        t += dt; ++n_steps;
    }
    return n_steps;
}
} // namespace slp

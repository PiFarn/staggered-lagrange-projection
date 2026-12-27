#include "slp_kernel.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace slp {

double compute_dt_1d(
    const double* rho, const double* e, const double* u,
    const double* dx, std::size_t nx, double gamma, double cfl
) {
    double dt_min = 1e30;
    const double gm1 = gamma - 1.0;
    for (std::size_t i = 0; i < nx; ++i) {
        const double r = std::max(rho[i], 1e-14);
        const double p = std::max(gm1 * r * e[i], 1e-14);
        const double c = std::sqrt(gamma * p / r);
        const double speed = std::abs(0.5 * (u[i] + u[i + 1])) + c;
        if (speed > 0.0) dt_min = std::min(dt_min, dx[i] / speed);
    }
    return (dt_min < 1e29) ? (cfl * dt_min) : 0.0;
}

void step_euler_1d(
    double* rho, double* e, double* u,
    const double* dx, std::size_t nx, double dt, double gamma, bool periodic
) {
    const double gm1 = gamma - 1.0;
    std::vector<double> volf(nx + 1);
    for (std::size_t i = 1; i < nx; ++i) volf[i] = 0.5 * (dx[i - 1] + dx[i]);
    volf[0]  = periodic ? 0.5 * (dx[nx - 1] + dx[0]) : 0.5 * dx[0];
    volf[nx] = periodic ? volf[0] : 0.5 * dx[nx - 1];

    std::vector<double> rho_old(nx), eint_old(nx), etot_old(nx), vel_old(u, u + nx + 1);
    std::vector<double> Pi(nx), vson(nx), asq(nx);
    for (std::size_t i = 0; i < nx; ++i) {
        rho_old[i] = rho[i];
        eint_old[i] = e[i];
        etot_old[i] = e[i] + 0.25 * (u[i] * u[i] + u[i + 1] * u[i + 1]);
        const double p = std::max(gm1 * rho[i] * e[i], 1e-14);
        const double c = std::sqrt(gamma * p / rho[i]);
        Pi[i] = p; vson[i] = c; asq[i] = rho[i] * rho[i] * c * c;
    }

    std::vector<double> rhof_old(nx + 1), Df(nx + 1), vel_sharp(nx + 1);
    for (std::size_t i = 1; i < nx; ++i) {
        rhof_old[i] = (dx[i - 1] * rho_old[i - 1] + dx[i] * rho_old[i]) / (2.0 * volf[i]);
        Df[i] = 1.0 / (rhof_old[i] * 0.5 * (vson[i - 1] + vson[i]));
        vel_sharp[i] = vel_old[i] - 0.5 * Df[i] * (Pi[i] - Pi[i - 1]);
    }
    if (periodic) {
        rhof_old[0] = (dx[nx - 1] * rho_old[nx - 1] + dx[0] * rho_old[0]) / (2.0 * volf[0]);
        Df[0] = 1.0 / (rhof_old[0] * 0.5 * (vson[nx - 1] + vson[0]));
        vel_sharp[0] = vel_old[0] - 0.5 * Df[0] * (Pi[0] - Pi[nx - 1]);
        rhof_old[nx] = rhof_old[0]; Df[nx] = Df[0]; vel_sharp[nx] = vel_sharp[0];
    } else {
        rhof_old[0] = rho_old[0]; Df[0] = 1.0 / (rho_old[0] * vson[0]); vel_sharp[0] = vel_old[0];
        rhof_old[nx] = rho_old[nx - 1]; Df[nx] = 1.0 / (rho_old[nx - 1] * vson[nx - 1]); vel_sharp[nx] = vel_old[nx];
    }

    std::vector<double> Divu(nx), Jr(nx), rho_tild(nx), Pi_tild(nx);
    for (std::size_t i = 0; i < nx; ++i) {
        const double dtsv = dt / dx[i];
        Divu[i] = vel_sharp[i + 1] - vel_sharp[i];
        Jr[i] = std::max(1.0 + dtsv * Divu[i], 0.1);
        rho_tild[i] = rho_old[i] / Jr[i];
        Pi_tild[i] = Pi[i] - asq[i] * Divu[i] * dtsv / rho_old[i];
    }

    std::vector<double> Jv(nx + 1), rhof_tild(nx + 1), vel_tild(nx + 1), Pif(nx + 1);
    for (std::size_t i = 1; i < nx; ++i) {
        Jv[i] = std::max(1.0 + (dt / volf[i]) * 0.5 * (Divu[i - 1] + Divu[i]), 0.1);
        rhof_tild[i] = rhof_old[i] / Jv[i];
        vel_tild[i] = vel_old[i] - (Pi_tild[i] - Pi_tild[i - 1]) * (dt / volf[i]) / rhof_old[i];
        const double mL = rho_old[i - 1] * dx[i - 1], mR = rho_old[i] * dx[i];
        const double phif = mR / (mL + mR);
        Pif[i] = phif * Pi_tild[i - 1] + (1.0 - phif) * Pi_tild[i];
    }
    if (periodic) {
        Jv[0] = std::max(1.0 + (dt / volf[0]) * 0.5 * (Divu[nx - 1] + Divu[0]), 0.1);
        rhof_tild[0] = rhof_old[0] / Jv[0];
        vel_tild[0] = vel_old[0] - (Pi_tild[0] - Pi_tild[nx - 1]) * (dt / volf[0]) / rhof_old[0];
        const double mL0 = rho_old[nx - 1] * dx[nx - 1], mR0 = rho_old[0] * dx[0];
        const double phif0 = mR0 / (mL0 + mR0);
        Pif[0] = phif0 * Pi_tild[nx - 1] + (1.0 - phif0) * Pi_tild[0];
        Jv[nx] = Jv[0]; rhof_tild[nx] = rhof_tild[0]; vel_tild[nx] = vel_tild[0]; Pif[nx] = Pif[0];
    } else {
        Jv[0] = std::max(1.0 + (dt / dx[0]) * Divu[0], 0.1); rhof_tild[0] = rhof_old[0] / Jv[0];
        Jv[nx] = std::max(1.0 + (dt / dx[nx - 1]) * Divu[nx - 1], 0.1); rhof_tild[nx] = rhof_old[nx] / Jv[nx];
        vel_tild[0] = vel_old[0]; vel_tild[nx] = vel_old[nx];
        Pif[0] = Pi_tild[0]; Pif[nx] = Pi_tild[nx - 1];
    }

    bool entropic = false;
    for (std::size_t i = 0; i < nx; ++i)
        if (Pi[i] < 1e-4 || rho_tild[i] < 1e-2) { entropic = true; break; }

    std::vector<double> Fmass(nx + 1);
    for (std::size_t i = 1; i < nx; ++i)
        Fmass[i] = vel_sharp[i] * ((vel_sharp[i] > 0.0) ? rho_tild[i - 1] : rho_tild[i]);
    if (periodic) {
        Fmass[0] = vel_sharp[0] * ((vel_sharp[0] > 0.0) ? rho_tild[nx - 1] : rho_tild[0]);
        Fmass[nx] = Fmass[0];
    } else {
        Fmass[0] = rho_tild[0] * vel_sharp[0]; Fmass[nx] = rho_tild[nx - 1] * vel_sharp[nx];
    }

    std::vector<double> rho_new(nx), Fvel(nx);
    for (std::size_t i = 0; i < nx; ++i) {
        rho_new[i] = rho_tild[i] * Jr[i] - (dt / dx[i]) * (Fmass[i + 1] - Fmass[i]);
        rho[i] = std::max(rho_new[i], 1e-14);
        const double f = 0.5 * (Fmass[i] + Fmass[i + 1]);
        Fvel[i] = f * ((f > 0.0) ? vel_tild[i] : vel_tild[i + 1]);
    }

    for (std::size_t i = 1; i < nx; ++i) {
        const double rfn = (dx[i - 1] * rho_new[i - 1] + dx[i] * rho_new[i]) / (2.0 * volf[i]);
        u[i] = (rhof_tild[i] * vel_tild[i] * Jv[i] - (dt / volf[i]) * (Fvel[i] - Fvel[i - 1])) / rfn;
    }
    if (periodic) {
        const double rfn0 = (dx[nx - 1] * rho_new[nx - 1] + dx[0] * rho_new[0]) / (2.0 * volf[0]);
        u[0] = (rhof_tild[0] * vel_tild[0] * Jv[0] - (dt / volf[0]) * (Fvel[0] - Fvel[nx - 1])) / rfn0;
        u[nx] = u[0];
    } else {
        u[0] = vel_tild[0]; u[nx] = vel_tild[nx];
    }

    std::vector<double> rhoe_t(nx), Fe(nx + 1);
    for (std::size_t i = 0; i < nx; ++i) {
        const double dtsv = dt / dx[i];
        if (entropic) {
            rhoe_t[i] = rho_tild[i] * (eint_old[i] - (Pi_tild[i] * Divu[i] * dtsv) / rho_old[i]);
        } else {
            const double w = Pif[i + 1] * vel_sharp[i + 1] - Pif[i] * vel_sharp[i];
            rhoe_t[i] = rho_tild[i] * ((rho_old[i] * etot_old[i] - dtsv * w) / rho_old[i]);
        }
    }
    for (std::size_t i = 1; i < nx; ++i)
        Fe[i] = vel_sharp[i] * ((vel_sharp[i] > 0.0) ? rhoe_t[i - 1] : rhoe_t[i]);
    if (periodic) {
        Fe[0] = vel_sharp[0] * ((vel_sharp[0] > 0.0) ? rhoe_t[nx - 1] : rhoe_t[0]);
        Fe[nx] = Fe[0];
    } else {
        Fe[0] = rhoe_t[0] * vel_sharp[0]; Fe[nx] = rhoe_t[nx - 1] * vel_sharp[nx];
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const double ru = (rhoe_t[i] * Jr[i] - (dt / dx[i]) * (Fe[i + 1] - Fe[i])) / rho_new[i];
        const double ec = entropic ? 0.0 : 0.25 * (u[i] * u[i] + u[i + 1] * u[i + 1]);
        e[i] = std::max(ru - ec, 1e-14);
    }
}

std::size_t run_euler_1d(
    double* rho, double* e, double* u,
    const double* dx, std::size_t nx, double t_end, double gamma, double cfl, bool periodic
) {
    double t = 0.0;
    std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 500000) throw std::runtime_error("1D solver exceeded max_steps.");
        double dt = compute_dt_1d(rho, e, u, dx, nx, gamma, cfl);
        if (!(dt > 1e-12)) throw std::runtime_error("1D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        step_euler_1d(rho, e, u, dx, nx, dt, gamma, periodic);
        t += dt; ++n_steps;
    }
    return n_steps;
}

namespace {
inline std::size_t ic(std::size_t j, std::size_t i, std::size_t nx) { return j * nx + i; }
inline std::size_t ifx(std::size_t j, std::size_t i, std::size_t nx) { return j * (nx + 1) + i; }
inline std::size_t ify(std::size_t j, std::size_t i, std::size_t nx) { return j * nx + i; }
} // namespace

double compute_dt_2d(
    const double* rho, const double* e, const double* ux, const double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double gamma, double cfl, bool periodic
) {
    (void)periodic;
    const double gm1 = gamma - 1.0;
    const std::size_t nc = nx * ny;
    std::vector<double> rmin(ny, 1e30);

    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        double lmin = 1e30;
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const std::size_t c = ic(j, i, nx);
            const double r = std::max(rho[c], 1e-8);
            const double p = std::max(gm1 * r * e[c], 1e-14);
            const double cs = std::sqrt(gamma * p / r);
            const double vx = std::max(std::abs(ux[ifx(j, i, nx)]) + cs, std::abs(ux[ifx(j, i + 1, nx)]) + cs);
            const double vy = std::max(std::abs(uy[ify(j, i, nx)]) + cs, std::abs(uy[ify(j + 1, i, nx)]) + cs);
            const double sf = dyj * vx + dxi * vy;
            if (sf > 0.0) lmin = std::min(lmin, (dxi * dyj) / sf);
        }
        rmin[j] = lmin;
    }
    const double dtm = *std::min_element(rmin.begin(), rmin.end());
    return (dtm < 1e29) ? (cfl * dtm) : 0.0;
}

void step_euler_2d(
    double* rho, double* e, double* ux, double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double dt, double gamma, bool periodic
) {
    const double gm1 = gamma - 1.0;
    const std::size_t nc = nx * ny, nfx = ny * (nx + 1), nfy = (ny + 1) * nx;

    std::vector<double> dxf(nx + 1), dyf(ny + 1);
    for (std::size_t i = 1; i < nx; ++i) dxf[i] = 0.5 * (dx[i - 1] + dx[i]);
    dxf[0] = periodic ? 0.5 * (dx[nx - 1] + dx[0]) : 0.5 * dx[0];
    dxf[nx] = periodic ? dxf[0] : 0.5 * dx[nx - 1];

    for (std::size_t j = 1; j < ny; ++j) dyf[j] = 0.5 * (dy[j - 1] + dy[j]);
    dyf[0] = periodic ? 0.5 * (dy[ny - 1] + dy[0]) : 0.5 * dy[0];
    dyf[ny] = periodic ? dyf[0] : 0.5 * dy[ny - 1];

    std::vector<double> ro(nc), eo(nc), eto(nc), Pi(nc), vs(nc), asq(nc);
    std::vector<double> uxo(ux, ux + nfx), uyo(uy, uy + nfy);

    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t c = ic(j, i, nx);
            const double r = std::max(rho[c], 1e-8), ei = std::max(e[c], 1e-14);
            const double p = std::max(gm1 * r * ei, 1e-14), cs = std::sqrt(gamma * p / r);
            const double uL = ux[ifx(j, i, nx)], uR = ux[ifx(j, i + 1, nx)];
            const double vB = uy[ify(j, i, nx)], vT = uy[ify(j + 1, i, nx)];
            ro[c] = r; eo[c] = ei; eto[c] = ei + 0.25 * (uL * uL + uR * uR + vB * vB + vT * vT);
            Pi[c] = p; vs[c] = cs; asq[c] = r * r * cs * cs;
        }
    }

    std::vector<double> rfxo(nfx), uxs(nfx), rfyo(nfy), uys(nfy);
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 1; i < nx; ++i) {
            const std::size_t cL = ic(j, i - 1, nx), cR = ic(j, i, nx), f = ifx(j, i, nx);
            rfxo[f] = (dx[i - 1] * ro[cL] + dx[i] * ro[cR]) / (2.0 * dxf[i]);
            uxs[f] = uxo[f] - 0.5 * (Pi[cR] - Pi[cL]) / (rfxo[f] * 0.5 * (vs[cL] + vs[cR]));
        }
        const std::size_t f0 = ifx(j, 0, nx), fnx = ifx(j, nx, nx), c0 = ic(j, 0, nx), cL = ic(j, nx - 1, nx);
        if (periodic) {
            rfxo[f0] = (dx[nx - 1] * ro[cL] + dx[0] * ro[c0]) / (2.0 * dxf[0]);
            uxs[f0] = uxo[f0] - 0.5 * (Pi[c0] - Pi[cL]) / (rfxo[f0] * 0.5 * (vs[cL] + vs[c0]));
            rfxo[fnx] = rfxo[f0]; uxs[fnx] = uxs[f0];
        } else {
            rfxo[f0] = ro[c0]; uxs[f0] = uxo[f0];
            rfxo[fnx] = ro[cL]; uxs[fnx] = uxo[fnx];
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 1; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t cB = ic(j - 1, i, nx), cT = ic(j, i, nx), f = ify(j, i, nx);
            rfyo[f] = (dy[j - 1] * ro[cB] + dy[j] * ro[cT]) / (2.0 * dyf[j]);
            uys[f] = uyo[f] - 0.5 * (Pi[cT] - Pi[cB]) / (rfyo[f] * 0.5 * (vs[cB] + vs[cT]));
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const std::size_t f0 = ify(0, i, nx), fny = ify(ny, i, nx), c0 = ic(0, i, nx), cT = ic(ny - 1, i, nx);
        if (periodic) {
            rfyo[f0] = (dy[ny - 1] * ro[cT] + dy[0] * ro[c0]) / (2.0 * dyf[0]);
            uys[f0] = uyo[f0] - 0.5 * (Pi[c0] - Pi[cT]) / (rfyo[f0] * 0.5 * (vs[cT] + vs[c0]));
            rfyo[fny] = rfyo[f0]; uys[fny] = uys[f0];
        } else {
            rfyo[f0] = ro[c0]; uys[f0] = uyo[f0];
            rfyo[fny] = ro[cT]; uys[fny] = uyo[fny];
        }
    }

    std::vector<double> Divu(nc), Jr(nc), rt(nc), Pit(nc);
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], dtsv = dt / (dxi * dyj);
            const std::size_t c = ic(j, i, nx);
            Divu[c] = dyj * (uxs[ifx(j, i + 1, nx)] - uxs[ifx(j, i, nx)])
                    + dxi * (uys[ify(j + 1, i, nx)] - uys[ify(j, i, nx)]);
            Jr[c] = std::max(1.0 + dtsv * Divu[c], 0.1);
            rt[c] = ro[c] / Jr[c];
            Pit[c] = Pi[c] - asq[c] * Divu[c] * dtsv / ro[c];
        }
    }

    std::vector<double> Jvx(nfx), rfxt(nfx), uxt(nfx), Pifx(nfx);
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 1; i < nx; ++i) {
            const std::size_t cL = ic(j, i - 1, nx), cR = ic(j, i, nx), f = ifx(j, i, nx);
            const double dtsvf = dt / (dxf[i] * dyj);
            uxt[f] = (rfxo[f] < 1e-3) ? uxo[f] : uxo[f] - dyj * (Pit[cR] - Pit[cL]) * dtsvf / rfxo[f];
            Jvx[f] = std::max(1.0 + dtsvf * 0.5 * (Divu[cL] + Divu[cR]), 0.1);
            rfxt[f] = rfxo[f] / Jvx[f];
            const double mL = ro[cL] * dx[i - 1] * dyj, mR = ro[cR] * dx[i] * dyj;
            const double phif = mR / (mL + mR);
            Pifx[f] = phif * Pit[cL] + (1.0 - phif) * Pit[cR];
        }
        const std::size_t f0 = ifx(j, 0, nx), fnx = ifx(j, nx, nx), c0 = ic(j, 0, nx), cL = ic(j, nx - 1, nx);
        if (periodic) {
            const double dtsvf0 = dt / (dxf[0] * dyj);
            uxt[f0] = uxo[f0] - dyj * (Pit[c0] - Pit[cL]) * dtsvf0 / rfxo[f0];
            Jvx[f0] = std::max(1.0 + dtsvf0 * 0.5 * (Divu[cL] + Divu[c0]), 0.1);
            rfxt[f0] = rfxo[f0] / Jvx[f0];
            const double mL0 = ro[cL] * dx[nx - 1] * dyj, mR0 = ro[c0] * dx[0] * dyj;
            const double phif0 = mR0 / (mL0 + mR0);
            Pifx[f0] = phif0 * Pit[cL] + (1.0 - phif0) * Pit[c0];
            uxt[fnx] = uxt[f0]; Jvx[fnx] = Jvx[f0]; rfxt[fnx] = rfxt[f0]; Pifx[fnx] = Pifx[f0];
        } else {
            uxt[f0] = uxo[f0]; Jvx[f0] = std::max(1.0 + (dt / (dx[0] * dyj)) * Divu[c0], 0.1);
            rfxt[f0] = rfxo[f0] / Jvx[f0]; Pifx[f0] = Pit[c0];
            uxt[fnx] = uxo[fnx]; Jvx[fnx] = std::max(1.0 + (dt / (dx[nx - 1] * dyj)) * Divu[cL], 0.1);
            rfxt[fnx] = rfxo[fnx] / Jvx[fnx]; Pifx[fnx] = Pit[cL];
        }
    }

    std::vector<double> Jvy(nfy), rfyt(nfy), uyt(nfy), Pify(nfy);
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 1; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], dtsvf = dt / (dxi * dyf[j]);
            const std::size_t cB = ic(j - 1, i, nx), cT = ic(j, i, nx), f = ify(j, i, nx);
            uyt[f] = (rfyo[f] < 1e-3) ? uyo[f] : uyo[f] - dxi * (Pit[cT] - Pit[cB]) * dtsvf / rfyo[f];
            Jvy[f] = std::max(1.0 + dtsvf * 0.5 * (Divu[cB] + Divu[cT]), 0.1);
            rfyt[f] = rfyo[f] / Jvy[f];
            const double mB = ro[cB] * dxi * dy[j - 1], mT = ro[cT] * dxi * dy[j];
            const double phif = mT / (mB + mT);
            Pify[f] = phif * Pit[cB] + (1.0 - phif) * Pit[cT];
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const double dxi = dx[i];
        const std::size_t f0 = ify(0, i, nx), fny = ify(ny, i, nx), c0 = ic(0, i, nx), cT = ic(ny - 1, i, nx);
        if (periodic) {
            const double dtsvf0 = dt / (dxi * dyf[0]);
            uyt[f0] = uyo[f0] - dxi * (Pit[c0] - Pit[cT]) * dtsvf0 / rfyo[f0];
            Jvy[f0] = std::max(1.0 + dtsvf0 * 0.5 * (Divu[cT] + Divu[c0]), 0.1);
            rfyt[f0] = rfyo[f0] / Jvy[f0];
            const double mB0 = ro[cT] * dxi * dy[ny - 1], mT0 = ro[c0] * dxi * dy[0];
            const double phif0 = mT0 / (mB0 + mT0);
            Pify[f0] = phif0 * Pit[cT] + (1.0 - phif0) * Pit[c0];
            uyt[fny] = uyt[f0]; Jvy[fny] = Jvy[f0]; rfyt[fny] = rfyt[f0]; Pify[fny] = Pify[f0];
        } else {
            uyt[f0] = uyo[f0]; Jvy[f0] = std::max(1.0 + (dt / (dxi * dy[0])) * Divu[c0], 0.1);
            rfyt[f0] = rfyo[f0] / Jvy[f0]; Pify[f0] = Pit[c0];
            uyt[fny] = uyo[fny]; Jvy[fny] = std::max(1.0 + (dt / (dxi * dy[ny - 1])) * Divu[cT], 0.1);
            rfyt[fny] = rfyo[fny] / Jvy[fny]; Pify[fny] = Pit[cT];
        }
    }
    std::vector<double> Fmx(nfx), Fmy(nfy);
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 1; i < nx; ++i) {
            const std::size_t f = ifx(j, i, nx);
            Fmx[f] = dyj * uxs[f] * ((uxs[f] > 0.0) ? rt[ic(j, i - 1, nx)] : rt[ic(j, i, nx)]);
        }
        const std::size_t f0 = ifx(j, 0, nx), fnx = ifx(j, nx, nx);
        if (periodic) {
            Fmx[f0] = dyj * uxs[f0] * ((uxs[f0] > 0.0) ? rt[ic(j, nx - 1, nx)] : rt[ic(j, 0, nx)]);
            Fmx[fnx] = Fmx[f0];
        } else {
            Fmx[f0] = dyj * uxs[f0] * rt[ic(j, 0, nx)];
            Fmx[fnx] = dyj * uxs[fnx] * rt[ic(j, nx - 1, nx)];
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 1; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f = ify(j, i, nx);
            Fmy[f] = dx[i] * uys[f] * ((uys[f] > 0.0) ? rt[ic(j - 1, i, nx)] : rt[ic(j, i, nx)]);
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const double dxi = dx[i];
        const std::size_t f0 = ify(0, i, nx), fny = ify(ny, i, nx);
        if (periodic) {
            Fmy[f0] = dxi * uys[f0] * ((uys[f0] > 0.0) ? rt[ic(ny - 1, i, nx)] : rt[ic(0, i, nx)]);
            Fmy[fny] = Fmy[f0];
        } else {
            Fmy[f0] = dxi * uys[f0] * rt[ic(0, i, nx)];
            Fmy[fny] = dxi * uys[fny] * rt[ic(ny - 1, i, nx)];
        }
    }
#pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t c = ic(j, i, nx);
            const double bm = -(Fmx[ifx(j, i + 1, nx)] - Fmx[ifx(j, i, nx)])
                              - (Fmy[ify(j + 1, i, nx)] - Fmy[ify(j, i, nx)]);
            rho[c] = std::max(rt[c] * Jr[c] + bm * (dt / (dx[i] * dyj)), 1e-4);
        }
    }
    const std::size_t isx = periodic ? 0 : 1;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
        for (std::size_t i = isx; i < nx; ++i) {
            const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = i, f = ifx(j, i, nx);
            const double fL = 0.5 * (Fmx[ifx(j, iL, nx)] + Fmx[f]), fR = 0.5 * (Fmx[f] + Fmx[ifx(j, iR + 1, nx)]);
            const double uC = uxt[f];
            double bv = -(fR * ((fR > 0.0) ? uC : uxt[ifx(j, iR + 1, nx)]) - fL * ((fL > 0.0) ? uxt[ifx(j, iL, nx)] : uC));
            if (periodic || j > 0) { const double fB = 0.5 * (Fmy[ify(j, iL, nx)] + Fmy[ify(j, iR, nx)]); bv += fB * ((fB > 0.0) ? uxt[ifx(jB, i, nx)] : uC); }
            if (periodic || j + 1 < ny) { const double fT = 0.5 * (Fmy[ify(j + 1, iL, nx)] + Fmy[ify(j + 1, iR, nx)]); bv -= fT * ((fT > 0.0) ? uC : uxt[ifx(jT, i, nx)]); }
            const double rfn = std::max((dx[iL] * rho[ic(j, iL, nx)] + dx[iR] * rho[ic(j, iR, nx)]) / (2.0 * dxf[i]), 1e-8);
            const double uc = (rfxt[f] * uC * Jvx[f] + bv * (dt / (dxf[i] * dyj))) / rfn;
            const double lim = (rfn < 5e-3) ? 20.0 : 1e6;
            ux[f] = (rfn <= 5e-4) ? 0.0 : std::clamp(uc, -lim, lim);
        }
        if (periodic) ux[ifx(j, nx, nx)] = ux[ifx(j, 0, nx)];
        else { ux[ifx(j, 0, nx)] = uxt[ifx(j, 0, nx)]; ux[ifx(j, nx, nx)] = uxt[ifx(j, nx, nx)]; }
    }
    const std::size_t jsy = periodic ? 0 : 1;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = jsy; j < ny; ++j) {
        const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = j;
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, f = ify(j, i, nx);
            const double fB = 0.5 * (Fmy[ify(jB, i, nx)] + Fmy[f]), fT = 0.5 * (Fmy[f] + Fmy[ify(jT + 1, i, nx)]);
            const double vC = uyt[f];
            double bv = -(fT * ((fT > 0.0) ? vC : uyt[ify(jT + 1, i, nx)]) - fB * ((fB > 0.0) ? uyt[ify(jB, i, nx)] : vC));
            if (periodic || i > 0) { const double fL = 0.5 * (Fmx[ifx(jB, i, nx)] + Fmx[ifx(jT, i, nx)]); bv += fL * ((fL > 0.0) ? uyt[ify(j, iL, nx)] : vC); }
            if (periodic || i + 1 < nx) { const double fR = 0.5 * (Fmx[ifx(jB, i + 1, nx)] + Fmx[ifx(jT, i + 1, nx)]); bv -= fR * ((fR > 0.0) ? vC : uyt[ify(j, iR, nx)]); }
            const double rfn = std::max((dy[jB] * rho[ic(jB, i, nx)] + dy[jT] * rho[ic(jT, i, nx)]) / (2.0 * dyf[j]), 1e-8);
            const double vc = (rfyt[f] * vC * Jvy[f] + bv * (dt / (dx[i] * dyf[j]))) / rfn;
            const double lim = (rfn < 5e-3) ? 20.0 : 1e6;
            uy[f] = (rfn <= 5e-4) ? 0.0 : std::clamp(vc, -lim, lim);
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        if (periodic) uy[ify(ny, i, nx)] = uy[ify(0, i, nx)];
        else { uy[ify(0, i, nx)] = uyt[ify(0, i, nx)]; uy[ify(ny, i, nx)] = uyt[ify(ny, i, nx)]; }
    }
    std::vector<double> ret(nc), Fex(nfx), Fey(nfy);
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], dtsv = dt / (dxi * dyj);
            const std::size_t c = ic(j, i, nx);
            const double w = dyj * (Pifx[ifx(j, i + 1, nx)] * uxs[ifx(j, i + 1, nx)] - Pifx[ifx(j, i, nx)] * uxs[ifx(j, i, nx)])
                           + dxi * (Pify[ify(j + 1, i, nx)] * uys[ify(j + 1, i, nx)] - Pify[ify(j, i, nx)] * uys[ify(j, i, nx)]);
            ret[c] = rt[c] * ((ro[c] * eto[c] - w * dtsv) / ro[c]);
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 1; i < nx; ++i) { const std::size_t f = ifx(j, i, nx); Fex[f] = dyj * uxs[f] * ((uxs[f] > 0.0) ? ret[ic(j, i - 1, nx)] : ret[ic(j, i, nx)]); }
        const std::size_t f0 = ifx(j, 0, nx), fnx = ifx(j, nx, nx);
        if (periodic) { Fex[f0] = dyj * uxs[f0] * ((uxs[f0] > 0.0) ? ret[ic(j, nx - 1, nx)] : ret[ic(j, 0, nx)]); Fex[fnx] = Fex[f0]; }
        else { Fex[f0] = dyj * uxs[f0] * ret[ic(j, 0, nx)]; Fex[fnx] = dyj * uxs[fnx] * ret[ic(j, nx - 1, nx)]; }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 1; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) { const std::size_t f = ify(j, i, nx); Fey[f] = dx[i] * uys[f] * ((uys[f] > 0.0) ? ret[ic(j - 1, i, nx)] : ret[ic(j, i, nx)]); }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const double dxi = dx[i], f0 = ify(0, i, nx), fny = ify(ny, i, nx);
        if (periodic) { Fey[f0] = dxi * uys[f0] * ((uys[f0] > 0.0) ? ret[ic(ny - 1, i, nx)] : ret[ic(0, i, nx)]); Fey[fny] = Fey[f0]; }
        else { Fey[f0] = dxi * uys[f0] * ret[ic(0, i, nx)]; Fey[fny] = dxi * uys[fny] * ret[ic(ny - 1, i, nx)]; }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dtsv = dt / (dx[i] * dyj);
            const std::size_t c = ic(j, i, nx);
            const double be = -(Fex[ifx(j, i + 1, nx)] - Fex[ifx(j, i, nx)]) - (Fey[ify(j + 1, i, nx)] - Fey[ify(j, i, nx)]);
            const double eu = (ret[c] * Jr[c] + be * dtsv) / rho[c];
            const double uL = ux[ifx(j, i, nx)], uR = ux[ifx(j, i + 1, nx)], vB = uy[ify(j, i, nx)], vT = uy[ify(j + 1, i, nx)];
            const double ec = eu - 0.25 * (uL * uL + uR * uR + vB * vB + vT * vT);
            if (ec <= 1e-5 || rho[c] <= 2e-3) e[c] = std::clamp(eo[c] - (Pit[c] * Divu[c] * dtsv) / ro[c], 1e-12, 10.0);
            else e[c] = ec;
        }
    }
}

std::size_t run_euler_2d(
    double* rho, double* e, double* ux, double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double t_end, double gamma, double cfl, bool periodic
) {
    double t = 0.0; std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 15000) throw std::runtime_error("2D solver exceeded max_steps.");
        double dt = compute_dt_2d(rho, e, ux, uy, dx, dy, nx, ny, gamma, cfl, periodic);
        if (!(dt > 1e-9)) throw std::runtime_error("2D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        step_euler_2d(rho, e, ux, uy, dx, dy, nx, ny, dt, gamma, periodic);
        t += dt; ++n_steps;
    }
    return n_steps;
}

namespace {
void solve_tridiag_neumann(const std::vector<double>& a, const std::vector<double>& b, const std::vector<double>& c, const std::vector<double>& d, std::vector<double>& x) {
    const std::size_t n = d.size(); std::vector<double> cp(n), dp(n);
    cp[0] = c[0] / b[0]; dp[0] = d[0] / b[0];
    for (std::size_t i = 1; i < n; ++i) { const double m = b[i] - a[i] * cp[i - 1]; cp[i] = (i + 1 < n) ? (c[i] / m) : 0.0; dp[i] = (d[i] - a[i] * dp[i - 1]) / m; }
    x[n - 1] = dp[n - 1];
    for (std::size_t k = n - 1; k > 0; --k) { const std::size_t i = k - 1; x[i] = dp[i] - cp[i] * x[i + 1]; }
}
void solve_tridiag_periodic(const std::vector<double>& a, const std::vector<double>& b, const std::vector<double>& c, const std::vector<double>& d, std::vector<double>& x) {
    const std::size_t n = d.size(); if (n < 3) { solve_tridiag_neumann(a, b, c, d, x); return; }
    const double gamma_sm = -b[0]; std::vector<double> bb = b; bb[0] = b[0] - gamma_sm; bb[n - 1] = b[n - 1] - (a[0] * c[n - 1]) / gamma_sm;
    std::vector<double> u_vec(n, 0.0), y(n), z(n); u_vec[0] = gamma_sm; u_vec[n - 1] = c[n - 1];
    solve_tridiag_neumann(a, bb, c, d, y); solve_tridiag_neumann(a, bb, c, u_vec, z);
    const double factor = (y[0] + (a[0] / gamma_sm) * y[n - 1]) / (1.0 + z[0] + (a[0] / gamma_sm) * z[n - 1]);
    for (std::size_t i = 0; i < n; ++i) x[i] = y[i] - factor * z[i];
}
} // namespace
double compute_dt_imex_1d(
    const double* rho, const double* e, const double* u,
    const double* dx, std::size_t nx, double gamma, double cfl
) {
    (void)rho; (void)e; (void)gamma;
    double dt_min = 1e30;
    for (std::size_t i = 0; i < nx; ++i) {
        const double u_c = std::abs(0.5 * (u[i] + u[i + 1]));
        dt_min = std::min(dt_min, dx[i] / std::max(u_c, 1e-3));
    }
    return (dt_min < 1e29) ? (cfl * dt_min) : 0.0;
}

void step_euler_imex_1d(
    double* rho, double* e, double* u,
    const double* dx, std::size_t nx, double dt, double gamma, bool periodic,
    double* max_cfl_ratio
) {
    const double gm1 = gamma - 1.0, whitham = 1.05;
    std::vector<double> volf(nx + 1);
    for (std::size_t i = 1; i < nx; ++i) volf[i] = 0.5 * (dx[i - 1] + dx[i]);
    volf[0] = periodic ? 0.5 * (dx[nx - 1] + dx[0]) : 0.5 * dx[0];
    volf[nx] = periodic ? volf[0] : 0.5 * dx[nx - 1];

    std::vector<double> ro(nx), eo(nx), uo(u, u + nx + 1), Pi(nx), a_cell(nx), asq(nx);
    for (std::size_t i = 0; i < nx; ++i) {
        const double r = std::max(rho[i], 1e-8), ei = std::max(e[i], 1e-14);
        const double p = std::max(gm1 * r * ei, 1e-14), c = std::sqrt(gamma * p / r);
        const double ak = whitham * r * c;
        ro[i] = r; eo[i] = ei; Pi[i] = p; a_cell[i] = ak; asq[i] = ak * ak;
    }
    std::vector<double> rhof_o(nx + 1), af(nx + 1);
    for (std::size_t i = 1; i < nx; ++i) {
        rhof_o[i] = (0.5 * dx[i - 1] * ro[i - 1] + 0.5 * dx[i] * ro[i]) / volf[i];
        af[i]     = (0.5 * dx[i - 1] * a_cell[i - 1] + 0.5 * dx[i] * a_cell[i]) / volf[i];
    }
    if (periodic) {
        rhof_o[0] = (0.5 * dx[nx - 1] * ro[nx - 1] + 0.5 * dx[0] * ro[0]) / volf[0];
        af[0]     = (0.5 * dx[nx - 1] * a_cell[nx - 1] + 0.5 * dx[0] * a_cell[0]) / volf[0];
        rhof_o[nx] = rhof_o[0]; af[nx] = af[0];
    } else {
        rhof_o[0] = ro[0]; af[0] = a_cell[0]; rhof_o[nx] = ro[nx - 1]; af[nx] = a_cell[nx - 1];
    }

    std::vector<double> a_tri(nx, 0.0), b_tri(nx, 1.0), c_tri(nx, 0.0), rhs(nx, 0.0);
    for (std::size_t i = 0; i < nx; ++i) {
        const double w_diag = (dx[i] * ro[i]) / asq[i];
        const double gL = (!periodic && i == 0) ? 0.0 : dt * (0.5 / af[i] + dt / (volf[i] * rhof_o[i]));
        const double gR = (!periodic && i + 1 == nx) ? 0.0 : dt * (0.5 / af[i + 1] + dt / (volf[i + 1] * rhof_o[i + 1]));
        a_tri[i] = -gL; b_tri[i] = w_diag + gL + gR; c_tri[i] = -gR;
        rhs[i] = w_diag * Pi[i] - dt * (uo[i + 1] - uo[i]);
    }
    std::vector<double> Pit(nx);
    if (periodic) solve_tridiag_periodic(a_tri, b_tri, c_tri, rhs, Pit);
    else solve_tridiag_neumann(a_tri, b_tri, c_tri, rhs, Pit);

    std::vector<double> ut(nx + 1), u_star(nx + 1);
    for (std::size_t i = 1; i < nx; ++i) {
        const double dPi = Pit[i] - Pit[i - 1];
        ut[i] = uo[i] - (dt / (volf[i] * rhof_o[i])) * dPi;
        u_star[i] = ut[i] - (0.5 / af[i]) * dPi;
    }
    if (periodic) {
        const double dPi0 = Pit[0] - Pit[nx - 1];
        ut[0] = uo[0] - (dt / (volf[0] * rhof_o[0])) * dPi0;
        u_star[0] = ut[0] - (0.5 / af[0]) * dPi0;
        ut[nx] = ut[0]; u_star[nx] = u_star[0];
    } else {
        ut[0] = uo[0]; u_star[0] = uo[0]; ut[nx] = uo[nx]; u_star[nx] = uo[nx];
    }

    std::vector<double> Divu(nx), rt(nx), et(nx);
    for (std::size_t i = 0; i < nx; ++i) {
        const double div_u = (u_star[i + 1] - u_star[i]) / dx[i];
        Divu[i] = div_u; rt[i] = ro[i] / std::max(1.0 + dt * div_u, 1e-8);
        double S_tild = 0.0; const double dK = 0.5 * dx[i];
        if (periodic || i > 0) {
            const std::size_t iL = (i > 0) ? i - 1 : nx - 1;
            const double du = ut[i] - uo[i], dPi = Pit[iL] - Pit[i];
            S_tild += (dK / dt) * 0.5 * ro[i] * du * du + (dK / volf[i]) * (0.5 / af[i]) * dPi * dPi;
        }
        if (periodic || i + 1 < nx) {
            const std::size_t iR = (i + 1 < nx) ? i + 1 : 0;
            const double du = ut[i + 1] - uo[i + 1], dPi = Pit[iR] - Pit[i];
            S_tild += (dK / dt) * 0.5 * ro[i] * du * du + (dK / volf[i + 1]) * (0.5 / af[i + 1]) * dPi * dPi;
        }
        et[i] = eo[i] + (dt / (dx[i] * ro[i])) * (S_tild - dx[i] * Pit[i] * div_u);
    }

    std::vector<double> rhof_t(nx + 1), Fmass(nx + 1);
    for (std::size_t i = 1; i < nx; ++i) {
        rhof_t[i] = (0.5 * dx[i - 1] * rt[i - 1] + 0.5 * dx[i] * rt[i]) / volf[i];
        Fmass[i]  = u_star[i] * ((u_star[i] > 0.0) ? rt[i - 1] : rt[i]);
    }
    if (periodic) {
        rhof_t[0] = (0.5 * dx[nx - 1] * rt[nx - 1] + 0.5 * dx[0] * rt[0]) / volf[0];
        Fmass[0]  = u_star[0] * ((u_star[0] > 0.0) ? rt[nx - 1] : rt[0]);
        rhof_t[nx] = rhof_t[0]; Fmass[nx] = Fmass[0];
    } else {
        rhof_t[0] = rt[0]; Fmass[0] = rt[0] * u_star[0]; rhof_t[nx] = rt[nx - 1]; Fmass[nx] = rt[nx - 1] * u_star[nx];
    }

    std::vector<double> rho_new(nx);
    for (std::size_t i = 0; i < nx; ++i) {
        rho_new[i] = std::max(ro[i] - (dt / dx[i]) * (Fmass[i + 1] - Fmass[i]), 1e-12);
        rho[i] = rho_new[i];
    }

    std::vector<double> S_kin_L(nx + 1, 0.0), S_kin_R(nx + 1, 0.0);
    double local_cfl_max = 0.0;
    const std::size_t is = periodic ? 0 : 1;
    for (std::size_t i = is; i < nx; ++i) {
        const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = i, iR_next = (i + 1 < nx) ? i + 1 : 0;
        const double dKL = 0.5 * dx[iL], dKR = 0.5 * dx[iR], dSig = volf[i];
        const double f_R = 0.5 * (Fmass[i] + Fmass[i + 1]), f_L = -0.5 * (Fmass[iL] + Fmass[i]);
        local_cfl_max = std::max(local_cfl_max, (dt * (std::max(f_R, 0.0) + std::max(f_L, 0.0))) / (dSig * rhof_o[i]));
        const double uC = ut[i], u_R = (f_R > 0.0) ? uC : ut[iR_next], u_L = (f_L > 0.0) ? uC : ut[iL];
        const double rho_div_D = dKL * rt[iL] * Divu[iL] + dKR * rt[iR] * Divu[iR];
        const double rfn = std::max((dKL * rho_new[iL] + dKR * rho_new[iR]) / dSig, 1e-12);
        const double u_new = (dSig * rhof_t[i] * uC - dt * (f_R * u_R + f_L * u_L) + dt * uC * rho_div_D) / (dSig * rfn);
        u[i] = u_new;
        const double du_t = u_new - uC;
        S_kin_L[i] = (dKL / dt) * 0.5 * ro[iL] * du_t * du_t - 0.5 * f_L * (u_new - u_L) * (u_new - u_L);
        S_kin_R[i] = (dKR / dt) * 0.5 * ro[iR] * du_t * du_t - 0.5 * f_R * (u_new - u_R) * (u_new - u_R);
    }
    if (periodic) { u[nx] = u[0]; S_kin_L[nx] = S_kin_L[0]; }
    else { u[0] = ut[0]; u[nx] = ut[nx]; }

    std::vector<double> rhoe_int_t(nx), Fe_int(nx + 1);
    for (std::size_t i = 0; i < nx; ++i) rhoe_int_t[i] = rt[i] * et[i];
    for (std::size_t i = 1; i < nx; ++i) Fe_int[i] = u_star[i] * ((u_star[i] > 0.0) ? rhoe_int_t[i - 1] : rhoe_int_t[i]);
    if (periodic) { Fe_int[0] = u_star[0] * ((u_star[0] > 0.0) ? rhoe_int_t[nx - 1] : rhoe_int_t[0]); Fe_int[nx] = Fe_int[0]; }
    else { Fe_int[0] = rhoe_int_t[0] * u_star[0]; Fe_int[nx] = rhoe_int_t[nx - 1] * u_star[nx]; }
    for (std::size_t i = 0; i < nx; ++i) {
        const double u_in = std::max(u_star[i], 0.0) + std::max(-u_star[i + 1], 0.0);
        local_cfl_max = std::max(local_cfl_max, (dt * u_in) / dx[i]);
        const double rhoe_new = rhoe_int_t[i] * (1.0 + dt * Divu[i]) + (dt / dx[i]) * (-(Fe_int[i + 1] - Fe_int[i]) + S_kin_R[i] + S_kin_L[i + 1]);
        e[i] = std::max(rhoe_new / rho_new[i], 1e-14);
    }
    if (max_cfl_ratio != nullptr) *max_cfl_ratio = local_cfl_max;
}

std::size_t run_euler_imex_1d(
    double* rho, double* e, double* u,
    const double* dx, std::size_t nx, double t_end, double gamma, double cfl, bool periodic
) {
    std::vector<double> rho_bak(nx), e_bak(nx), u_bak(nx + 1);
    double t = 0.0; std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 500000) throw std::runtime_error("IMEX 1D solver exceeded max_steps.");
        double dt = compute_dt_imex_1d(rho, e, u, dx, nx, gamma, cfl);
        if (!(dt > 1e-12)) throw std::runtime_error("IMEX 1D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        std::copy(rho, rho + nx, rho_bak.begin()); std::copy(e, e + nx, e_bak.begin()); std::copy(u, u + nx + 1, u_bak.begin());
        while (true) {
            double cfl_used = 0.0;
            step_euler_imex_1d(rho, e, u, dx, nx, dt, gamma, periodic, &cfl_used);
            if (cfl_used <= 1.0) break;
            dt *= 0.5;
            if (!(dt > 1e-12)) throw std::runtime_error("IMEX 1D CFL halving collapsed.");
            std::copy(rho_bak.begin(), rho_bak.end(), rho); std::copy(e_bak.begin(), e_bak.end(), e); std::copy(u_bak.begin(), u_bak.end(), u);
        }
        t += dt; ++n_steps;
    }
    return n_steps;
}
double compute_dt_imex_2d(
    const double* rho, const double* e, const double* ux, const double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double gamma, double cfl
) {
    (void)rho; (void)e; (void)gamma;
    const std::size_t nc = nx * ny;
    std::vector<double> rmin(ny, 1e30);
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        double lmin = 1e30; const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const double vx = std::max(std::abs(ux[ifx(j, i, nx)]), std::abs(ux[ifx(j, i + 1, nx)]));
            const double vy = std::max(std::abs(uy[ify(j, i, nx)]), std::abs(uy[ify(j + 1, i, nx)]));
            const double sf = std::max(dyj * vx + dxi * vy, 1e-3 * (dxi + dyj));
            lmin = std::min(lmin, (dxi * dyj) / sf);
        }
        rmin[j] = lmin;
    }
    const double dtm = *std::min_element(rmin.begin(), rmin.end());
    return (dtm < 1e29) ? (cfl * dtm) : 0.0;
}

namespace {
struct Imex2DWorkspace {
    std::vector<double> dxf, dyf, ro, eo, Pi, a_cell, asq, uxo, uyo;
    std::vector<double> rfxo, afx, rfyo, afy, diag, cx_L, cx_R, cy_B, cy_T, rhs;
    std::vector<double> Pit, r_cg, z_cg, p_cg, Ap, uxt, ux_star, uyt, uy_star;
    std::vector<double> Divu, rt, et, rfxt, rfyt, Fmx, Fmy, rho_new;
    std::vector<double> S_kin_xL, S_kin_xR, S_kin_yB, S_kin_yT, rhoe_int_t, Fe_int_x, Fe_int_y;

    void prepare(std::size_t nx, std::size_t ny) {
        const std::size_t nc = nx * ny, nfx = ny * (nx + 1), nfy = (ny + 1) * nx;
        dxf.resize(nx + 1); dyf.resize(ny + 1);
        for (auto* v : {&ro, &eo, &Pi, &a_cell, &asq, &diag, &rhs, &Pit, &r_cg, &z_cg, &p_cg, &Ap, &Divu, &rt, &et, &rho_new, &rhoe_int_t}) v->resize(nc);
        cx_L.assign(nc, 0.0); cx_R.assign(nc, 0.0); cy_B.assign(nc, 0.0); cy_T.assign(nc, 0.0);
        for (auto* v : {&uxo, &rfxo, &afx, &uxt, &ux_star, &rfxt, &Fmx, &Fe_int_x}) v->resize(nfx);
        for (auto* v : {&uyo, &rfyo, &afy, &uyt, &uy_star, &rfyt, &Fmy, &Fe_int_y}) v->resize(nfy);
        S_kin_xL.assign(nfx, 0.0); S_kin_xR.assign(nfx, 0.0);
        S_kin_yB.assign(nfy, 0.0); S_kin_yT.assign(nfy, 0.0);
    }
};
} // namespace

void step_euler_imex_2d(
    double* rho, double* e, double* ux, double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double dt, double gamma, bool periodic, double* max_cfl_ratio
) {
    const double gm1 = gamma - 1.0, whitham = 1.05;
    const std::size_t nc = nx * ny, nfx = ny * (nx + 1), nfy = (ny + 1) * nx;
    static thread_local Imex2DWorkspace ws; ws.prepare(nx, ny);
    auto& dxf = ws.dxf; auto& dyf = ws.dyf;
    for (std::size_t i = 1; i < nx; ++i) dxf[i] = 0.5 * (dx[i - 1] + dx[i]);
    dxf[0] = periodic ? 0.5 * (dx[nx - 1] + dx[0]) : 0.5 * dx[0]; dxf[nx] = periodic ? dxf[0] : 0.5 * dx[nx - 1];
    for (std::size_t j = 1; j < ny; ++j) dyf[j] = 0.5 * (dy[j - 1] + dy[j]);
    dyf[0] = periodic ? 0.5 * (dy[ny - 1] + dy[0]) : 0.5 * dy[0]; dyf[ny] = periodic ? dyf[0] : 0.5 * dy[ny - 1];

    auto& ro = ws.ro; auto& eo = ws.eo; auto& Pi = ws.Pi; auto& a_cell = ws.a_cell; auto& asq = ws.asq;
    auto& uxo = ws.uxo; auto& uyo = ws.uyo;
    std::copy(ux, ux + nfx, uxo.begin()); std::copy(uy, uy + nfy, uyo.begin());
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t c = ic(j, i, nx);
            const double r = std::max(rho[c], 1e-8), ei = std::max(e[c], 1e-14);
            const double p = std::max(gm1 * r * ei, 1e-14), cs = std::sqrt(gamma * p / r);
            const double ak = whitham * r * cs;
            ro[c] = r; eo[c] = ei; Pi[c] = p; a_cell[c] = ak; asq[c] = ak * ak;
        }
    }
    auto& rfxo = ws.rfxo; auto& afx = ws.afx; auto& rfyo = ws.rfyo; auto& afy = ws.afy;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 1; i < nx; ++i) {
            const std::size_t cL = ic(j, i - 1, nx), cR = ic(j, i, nx), f = ifx(j, i, nx);
            rfxo[f] = (0.5 * dx[i - 1] * ro[cL] + 0.5 * dx[i] * ro[cR]) / dxf[i];
            afx[f]  = (0.5 * dx[i - 1] * a_cell[cL] + 0.5 * dx[i] * a_cell[cR]) / dxf[i];
        }
        const std::size_t f0 = ifx(j, 0, nx), fnx = ifx(j, nx, nx), c0 = ic(j, 0, nx), cL = ic(j, nx - 1, nx);
        if (periodic) { rfxo[f0] = (0.5 * dx[nx - 1] * ro[cL] + 0.5 * dx[0] * ro[c0]) / dxf[0]; afx[f0] = (0.5 * dx[nx - 1] * a_cell[cL] + 0.5 * dx[0] * a_cell[c0]) / dxf[0]; rfxo[fnx] = rfxo[f0]; afx[fnx] = afx[f0]; }
        else { rfxo[f0] = ro[c0]; afx[f0] = a_cell[c0]; rfxo[fnx] = ro[cL]; afx[fnx] = a_cell[cL]; }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 1; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t cB = ic(j - 1, i, nx), cT = ic(j, i, nx), f = ify(j, i, nx);
            rfyo[f] = (0.5 * dy[j - 1] * ro[cB] + 0.5 * dy[j] * ro[cT]) / dyf[j];
            afy[f]  = (0.5 * dy[j - 1] * a_cell[cB] + 0.5 * dy[j] * a_cell[cT]) / dyf[j];
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const std::size_t f0 = ify(0, i, nx), fny = ify(ny, i, nx), c0 = ic(0, i, nx), cT = ic(ny - 1, i, nx);
        if (periodic) { rfyo[f0] = (0.5 * dy[ny - 1] * ro[cT] + 0.5 * dy[0] * ro[c0]) / dyf[0]; afy[f0] = (0.5 * dy[ny - 1] * a_cell[cT] + 0.5 * dy[0] * a_cell[c0]) / dyf[0]; rfyo[fny] = rfyo[f0]; afy[fny] = afy[f0]; }
        else { rfyo[f0] = ro[c0]; afy[f0] = a_cell[c0]; rfyo[fny] = ro[cT]; afy[fny] = a_cell[cT]; }
    }
    auto& diag = ws.diag; auto& cx_L = ws.cx_L; auto& cx_R = ws.cx_R; auto& cy_B = ws.cy_B; auto& cy_T = ws.cy_T; auto& rhs = ws.rhs;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], vol = dxi * dyj; const std::size_t c = ic(j, i, nx);
            const double w_diag = (vol * ro[c]) / asq[c];
            const std::size_t fL = ifx(j, i, nx), fR = ifx(j, i + 1, nx), fB = ify(j, i, nx), fT = ify(j + 1, i, nx);
            const double gL = (!periodic && i == 0) ? 0.0 : dt * dyj * (0.5 / afx[fL] + dt / (dxf[i] * rfxo[fL]));
            const double gR = (!periodic && i + 1 == nx) ? 0.0 : dt * dyj * (0.5 / afx[fR] + dt / (dxf[i + 1] * rfxo[fR]));
            const double gB = (!periodic && j == 0) ? 0.0 : dt * dxi * (0.5 / afy[fB] + dt / (dyf[j] * rfyo[fB]));
            const double gT = (!periodic && j + 1 == ny) ? 0.0 : dt * dxi * (0.5 / afy[fT] + dt / (dyf[j + 1] * rfyo[fT]));
            cx_L[c] = gL; cx_R[c] = gR; cy_B[c] = gB; cy_T[c] = gT; diag[c] = w_diag + gL + gR + gB + gT;
            rhs[c] = w_diag * Pi[c] - dt * (dyj * (uxo[fR] - uxo[fL]) + dxi * (uyo[fT] - uyo[fB]));
        }
    }
    auto& Pit = ws.Pit; Pit = Pi; auto& r_cg = ws.r_cg; auto& z_cg = ws.z_cg; auto& p_cg = ws.p_cg; auto& Ap = ws.Ap;
    auto apply_A = [&](const std::vector<double>& x_in, std::vector<double>& y_out) {
        #pragma omp parallel for schedule(static) if(nc >= 10000)
        for (std::size_t j = 0; j < ny; ++j) {
            const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, c = ic(j, i, nx);
                double val = diag[c] * x_in[c];
                if (cx_L[c] > 0.0) val -= cx_L[c] * x_in[ic(j, iL, nx)];
                if (cx_R[c] > 0.0) val -= cx_R[c] * x_in[ic(j, iR, nx)];
                if (cy_B[c] > 0.0) val -= cy_B[c] * x_in[ic(jB, i, nx)];
                if (cy_T[c] > 0.0) val -= cy_T[c] * x_in[ic(jT, i, nx)];
                y_out[c] = val;
            }
        }
    };
    apply_A(Pit, Ap); double rz_old = 0.0, rhs_norm2 = 0.0;
    for (std::size_t c = 0; c < nc; ++c) { r_cg[c] = rhs[c] - Ap[c]; z_cg[c] = r_cg[c] / diag[c]; p_cg[c] = z_cg[c]; rz_old += r_cg[c] * z_cg[c]; rhs_norm2 += rhs[c] * rhs[c]; }
    const double tol2 = 1e-26 * std::max(rhs_norm2, 1.0);
    for (int it = 0; it < 1000; ++it) {
        if (rz_old <= tol2) break;
        apply_A(p_cg, Ap); double pAp = 0.0;
        for (std::size_t c = 0; c < nc; ++c) pAp += p_cg[c] * Ap[c];
        if (pAp <= 0.0) break;
        const double alpha = rz_old / pAp; double rz_new = 0.0;
        for (std::size_t c = 0; c < nc; ++c) { Pit[c] += alpha * p_cg[c]; r_cg[c] -= alpha * Ap[c]; z_cg[c] = r_cg[c] / diag[c]; rz_new += r_cg[c] * z_cg[c]; }
        const double beta = rz_new / rz_old;
        for (std::size_t c = 0; c < nc; ++c) p_cg[c] = z_cg[c] + beta * p_cg[c];
        rz_old = rz_new;
    }
auto& uxt = ws.uxt; auto& ux_star = ws.ux_star; auto& uyt = ws.uyt; auto& uy_star = ws.uy_star;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 1; i < nx; ++i) {
            const std::size_t cL = ic(j, i - 1, nx), cR = ic(j, i, nx), f = ifx(j, i, nx);
            const double dPi = Pit[cR] - Pit[cL]; uxt[f] = uxo[f] - (dt / (dxf[i] * rfxo[f])) * dPi; ux_star[f] = uxt[f] - (0.5 / afx[f]) * dPi;
        }
        const std::size_t f0 = ifx(j, 0, nx), fnx = ifx(j, nx, nx), c0 = ic(j, 0, nx), cL = ic(j, nx - 1, nx);
        if (periodic) { const double dPi0 = Pit[c0] - Pit[cL]; uxt[f0] = uxo[f0] - (dt / (dxf[0] * rfxo[f0])) * dPi0; ux_star[f0] = uxt[f0] - (0.5 / afx[f0]) * dPi0; uxt[fnx] = uxt[f0]; ux_star[fnx] = ux_star[f0]; }
        else { uxt[f0] = uxo[f0]; ux_star[f0] = uxo[f0]; uxt[fnx] = uxo[fnx]; ux_star[fnx] = uxo[fnx]; }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 1; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t cB = ic(j - 1, i, nx), cT = ic(j, i, nx), f = ify(j, i, nx);
            const double dPi = Pit[cT] - Pit[cB]; uyt[f] = uyo[f] - (dt / (dyf[j] * rfyo[f])) * dPi; uy_star[f] = uyt[f] - (0.5 / afy[f]) * dPi;
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const std::size_t f0 = ify(0, i, nx), fny = ify(ny, i, nx), c0 = ic(0, i, nx), cT = ic(ny - 1, i, nx);
        if (periodic) { const double dPi0 = Pit[c0] - Pit[cT]; uyt[f0] = uyo[f0] - (dt / (dyf[0] * rfyo[f0])) * dPi0; uy_star[f0] = uyt[f0] - (0.5 / afy[f0]) * dPi0; uyt[fny] = uyt[f0]; uy_star[fny] = uy_star[f0]; }
        else { uyt[f0] = uyo[f0]; uy_star[f0] = uyo[f0]; uyt[fny] = uyo[fny]; uy_star[fny] = uyo[fny]; }
    }
    auto& Divu = ws.Divu; auto& rt = ws.rt; auto& et = ws.et;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], vol = dxi * dyj; const std::size_t c = ic(j, i, nx);
            const std::size_t fL = ifx(j, i, nx), fR = ifx(j, i + 1, nx), fB = ify(j, i, nx), fT = ify(j + 1, i, nx);
            const double div_u = (dyj * (ux_star[fR] - ux_star[fL]) + dxi * (uy_star[fT] - uy_star[fB])) / vol;
            Divu[c] = div_u; rt[c] = ro[c] / std::max(1.0 + dt * div_u, 1e-8);
            double S_tild = 0.0;
            if (periodic || i > 0) { const std::size_t cW = ic(j, (i > 0) ? i - 1 : nx - 1, nx); const double dK = 0.5 * dxi * dyj, dSig = dxf[i] * dyj, du = uxt[fL] - uxo[fL], dPi = Pit[cW] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * du * du + (dK / dSig) * (0.5 / afx[fL]) * dyj * dPi * dPi; }
            if (periodic || i + 1 < nx) { const std::size_t cE = ic(j, (i + 1 < nx) ? i + 1 : 0, nx); const double dK = 0.5 * dxi * dyj, dSig = dxf[i + 1] * dyj, du = uxt[fR] - uxo[fR], dPi = Pit[cE] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * du * du + (dK / dSig) * (0.5 / afx[fR]) * dyj * dPi * dPi; }
            if (periodic || j > 0) { const std::size_t cS = ic((j > 0) ? j - 1 : ny - 1, i, nx); const double dK = 0.5 * dxi * dyj, dSig = dxi * dyf[j], dv = uyt[fB] - uyo[fB], dPi = Pit[cS] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * dv * dv + (dK / dSig) * (0.5 / afy[fB]) * dxi * dPi * dPi; }
            if (periodic || j + 1 < ny) { const std::size_t cN = ic((j + 1 < ny) ? j + 1 : 0, i, nx); const double dK = 0.5 * dxi * dyj, dSig = dxi * dyf[j + 1], dv = uyt[fT] - uyo[fT], dPi = Pit[cN] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * dv * dv + (dK / dSig) * (0.5 / afy[fT]) * dxi * dPi * dPi; }
            et[c] = eo[c] + (dt / (vol * ro[c])) * (S_tild - vol * Pit[c] * div_u);
        }
    }
    // Dual intermediate densities (Eq. 28c) and primal mass fluxes (Eq. 28a)
    auto& rfxt = ws.rfxt; auto& rfyt = ws.rfyt; auto& Fmx = ws.Fmx; auto& Fmy = ws.Fmy;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 1; i < nx; ++i) {
            const std::size_t cL = ic(j, i - 1, nx), cR = ic(j, i, nx), f = ifx(j, i, nx);
            rfxt[f] = (0.5 * dx[i - 1] * rt[cL] + 0.5 * dx[i] * rt[cR]) / dxf[i];
            Fmx[f]  = dyj * ux_star[f] * ((ux_star[f] > 0.0) ? rt[cL] : rt[cR]);
        }
        const std::size_t f0 = ifx(j, 0, nx), fnx = ifx(j, nx, nx), c0 = ic(j, 0, nx), cL = ic(j, nx - 1, nx);
        if (periodic) {
            rfxt[f0] = (0.5 * dx[nx - 1] * rt[cL] + 0.5 * dx[0] * rt[c0]) / dxf[0];
            Fmx[f0]  = dyj * ux_star[f0] * ((ux_star[f0] > 0.0) ? rt[cL] : rt[c0]);
            rfxt[fnx] = rfxt[f0]; Fmx[fnx] = Fmx[f0];
        } else {
            rfxt[f0] = rt[c0]; Fmx[f0] = dyj * ux_star[f0] * rt[c0];
            rfxt[fnx] = rt[cL]; Fmx[fnx] = dyj * ux_star[fnx] * rt[cL];
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 1; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t cB = ic(j - 1, i, nx), cT = ic(j, i, nx), f = ify(j, i, nx);
            rfyt[f] = (0.5 * dy[j - 1] * rt[cB] + 0.5 * dy[j] * rt[cT]) / dyf[j];
            Fmy[f]  = dx[i] * uy_star[f] * ((uy_star[f] > 0.0) ? rt[cB] : rt[cT]);
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const double dxi = dx[i], f0 = ify(0, i, nx), fny = ify(ny, i, nx), c0 = ic(0, i, nx), cT = ic(ny - 1, i, nx);
        if (periodic) {
            rfyt[f0] = (0.5 * dy[ny - 1] * rt[cT] + 0.5 * dy[0] * rt[c0]) / dyf[0];
            Fmy[f0]  = dxi * uy_star[f0] * ((uy_star[f0] > 0.0) ? rt[cT] : rt[c0]);
            rfyt[fny] = rfyt[f0]; Fmy[fny] = Fmy[f0];
        } else {
            rfyt[f0] = rt[c0]; Fmy[f0] = dxi * uy_star[f0] * rt[c0];
            rfyt[fny] = rt[cT]; Fmy[fny] = dxi * uy_star[fny] * rt[cT];
        }
    }

    // Conservative mass update (Eq. 35a)
    auto& rho_new = ws.rho_new;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t c = ic(j, i, nx);
            const double bm = -(Fmx[ifx(j, i + 1, nx)] - Fmx[ifx(j, i, nx)]) - (Fmy[ify(j + 1, i, nx)] - Fmy[ify(j, i, nx)]);
            rho_new[c] = std::max(ro[c] + bm * (dt / (dx[i] * dyj)), 1e-12);
            rho[c] = rho_new[c];
        }
    }

    // Momentum transport (Eq. 27b) and kinetic dissipation source S_{K,sigma}^{n+1} (Eqs. 66-67)
    auto& S_kin_xL = ws.S_kin_xL; auto& S_kin_xR = ws.S_kin_xR; auto& S_kin_yB = ws.S_kin_yB; auto& S_kin_yT = ws.S_kin_yT;
    double local_cfl_max = 0.0;
    const std::size_t isx = periodic ? 0 : 1;
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
        for (std::size_t i = isx; i < nx; ++i) {
            const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = i, f = ifx(j, i, nx);
            const std::size_t iR_next = (i + 1 < nx) ? i + 1 : 0;
            const std::size_t cL = ic(j, iL, nx), cR = ic(j, iR, nx);
            const double dKL = 0.5 * dx[iL] * dyj, dKR = 0.5 * dx[iR] * dyj, dSig = dxf[i] * dyj;
            const double f_R =  0.5 * (Fmx[f] + Fmx[ifx(j, iR_next, nx)]);
            const double f_L = -0.5 * (Fmx[ifx(j, iL, nx)] + Fmx[f]);
            const double f_T = (periodic || j + 1 < ny) ?  0.5 * (Fmy[ify(j + 1, iL, nx)] + Fmy[ify(j + 1, iR, nx)]) : 0.0;
            const double f_B = (periodic || j > 0)      ? -0.5 * (Fmy[ify(j, iL, nx)] + Fmy[ify(j, iR, nx)])     : 0.0;
            const double f_pos = std::max(f_R, 0.0) + std::max(f_L, 0.0) + std::max(f_T, 0.0) + std::max(f_B, 0.0);
            local_cfl_max = std::max(local_cfl_max, (dt * f_pos) / (dSig * rfxo[f]));
            const double uC = uxt[f];
            const double u_R = (f_R > 0.0) ? uC : uxt[ifx(j, iR_next, nx)];
            const double u_L = (f_L > 0.0) ? uC : uxt[ifx(j, iL, nx)];
            const double u_T = (f_T > 0.0) ? uC : uxt[ifx(jT, i, nx)];
            const double u_B = (f_B > 0.0) ? uC : uxt[ifx(jB, i, nx)];
            const double rho_div_D = dKL * rt[cL] * Divu[cL] + dKR * rt[cR] * Divu[cR];
            const double bal_mom = f_R * u_R + f_L * u_L + f_T * u_T + f_B * u_B;
            const double rfn = std::max((dKL * rho_new[cL] + dKR * rho_new[cR]) / dSig, 1e-12);
            const double u_new = (dSig * rfxt[f] * uC - dt * bal_mom + dt * uC * rho_div_D) / (dSig * rfn);
            ux[f] = u_new;
            const double du_t = u_new - uC, alpha_L = dKL / dSig, alpha_R = dKR / dSig;
            S_kin_xL[f] = (dKL / dt) * 0.5 * ro[cL] * du_t * du_t
                - 0.5 * f_L * (u_new - u_L) * (u_new - u_L)
                - 0.5 * alpha_L * f_T * (u_new - u_T) * (u_new - u_T)
                - 0.5 * alpha_L * f_B * (u_new - u_B) * (u_new - u_B);
            S_kin_xR[f] = (dKR / dt) * 0.5 * ro[cR] * du_t * du_t
                - 0.5 * f_R * (u_new - u_R) * (u_new - u_R)
                - 0.5 * alpha_R * f_T * (u_new - u_T) * (u_new - u_T)
                - 0.5 * alpha_R * f_B * (u_new - u_B) * (u_new - u_B);
        }
        if (periodic) {
            ux[ifx(j, nx, nx)] = ux[ifx(j, 0, nx)];
            S_kin_xL[ifx(j, nx, nx)] = S_kin_xL[ifx(j, 0, nx)];
        } else {
            ux[ifx(j, 0, nx)] = uxt[ifx(j, 0, nx)]; ux[ifx(j, nx, nx)] = uxt[ifx(j, nx, nx)];
        }
    }

    const std::size_t jsy = periodic ? 0 : 1;
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(nc >= 10000)
    for (std::size_t j = jsy; j < ny; ++j) {
        const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = j;
        const std::size_t jT_next = (j + 1 < ny) ? j + 1 : 0;
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, f = ify(j, i, nx);
            const std::size_t cB = ic(jB, i, nx), cT = ic(jT, i, nx);
            const double dKB = 0.5 * dxi * dy[jB], dKT = 0.5 * dxi * dy[jT], dSig = dxi * dyf[j];
            const double f_T =  0.5 * (Fmy[f] + Fmy[ify(jT_next, i, nx)]);
            const double f_B = -0.5 * (Fmy[ify(jB, i, nx)] + Fmy[f]);
            const double f_R = (periodic || i + 1 < nx) ?  0.5 * (Fmx[ifx(jB, i + 1, nx)] + Fmx[ifx(jT, i + 1, nx)]) : 0.0;
            const double f_L = (periodic || i > 0)      ? -0.5 * (Fmx[ifx(jB, i, nx)] + Fmx[ifx(jT, i, nx)])         : 0.0;
            const double f_pos = std::max(f_T, 0.0) + std::max(f_B, 0.0) + std::max(f_R, 0.0) + std::max(f_L, 0.0);
            local_cfl_max = std::max(local_cfl_max, (dt * f_pos) / (dSig * rfyo[f]));
            const double vC = uyt[f];
            const double v_T = (f_T > 0.0) ? vC : uyt[ify(jT_next, i, nx)];
            const double v_B = (f_B > 0.0) ? vC : uyt[ify(jB, i, nx)];
            const double v_R = (f_R > 0.0) ? vC : uyt[ify(j, iR, nx)];
            const double v_L = (f_L > 0.0) ? vC : uyt[ify(j, iL, nx)];
            const double rho_div_D = dKB * rt[cB] * Divu[cB] + dKT * rt[cT] * Divu[cT];
            const double bal_mom = f_T * v_T + f_B * v_B + f_R * v_R + f_L * v_L;
            const double rfn = std::max((dKB * rho_new[cB] + dKT * rho_new[cT]) / dSig, 1e-12);
            const double v_new = (dSig * rfyt[f] * vC - dt * bal_mom + dt * vC * rho_div_D) / (dSig * rfn);
            uy[f] = v_new;
            const double dv_t = v_new - vC, alpha_B = dKB / dSig, alpha_T = dKT / dSig;
            S_kin_yB[f] = (dKB / dt) * 0.5 * ro[cB] * dv_t * dv_t
                - 0.5 * f_B * (v_new - v_B) * (v_new - v_B)
                - 0.5 * alpha_B * f_R * (v_new - v_R) * (v_new - v_R)
                - 0.5 * alpha_B * f_L * (v_new - v_L) * (v_new - v_L);
            S_kin_yT[f] = (dKT / dt) * 0.5 * ro[cT] * dv_t * dv_t
                - 0.5 * f_T * (v_new - v_T) * (v_new - v_T)
                - 0.5 * alpha_T * f_R * (v_new - v_R) * (v_new - v_R)
                - 0.5 * alpha_T * f_L * (v_new - v_L) * (v_new - v_L);
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        if (periodic) {
            uy[ify(ny, i, nx)] = uy[ify(0, i, nx)];
            S_kin_yB[ify(ny, i, nx)] = S_kin_yB[ify(0, i, nx)];
        } else {
            uy[ify(0, i, nx)] = uyt[ify(0, i, nx)]; uy[ify(ny, i, nx)] = uyt[ify(ny, i, nx)];
        }
    }

    // Internal energy transport fluxes (Eq. 62) and final internal energy update (Eq. 63c)
    auto& rhoe_int_t = ws.rhoe_int_t; auto& Fe_int_x = ws.Fe_int_x; auto& Fe_int_y = ws.Fe_int_y;
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t c = 0; c < nc; ++c) rhoe_int_t[c] = rt[c] * et[c];

    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 1; i < nx; ++i) {
            const std::size_t f = ifx(j, i, nx);
            Fe_int_x[f] = dyj * ux_star[f] * ((ux_star[f] > 0.0) ? rhoe_int_t[ic(j, i - 1, nx)] : rhoe_int_t[ic(j, i, nx)]);
        }
        const std::size_t f0 = ifx(j, 0, nx), fnx = ifx(j, nx, nx);
        if (periodic) {
            Fe_int_x[f0] = dyj * ux_star[f0] * ((ux_star[f0] > 0.0) ? rhoe_int_t[ic(j, nx - 1, nx)] : rhoe_int_t[ic(j, 0, nx)]);
            Fe_int_x[fnx] = Fe_int_x[f0];
        } else {
            Fe_int_x[f0] = dyj * ux_star[f0] * rhoe_int_t[ic(j, 0, nx)];
            Fe_int_x[fnx] = dyj * ux_star[fnx] * rhoe_int_t[ic(j, nx - 1, nx)];
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 10000)
    for (std::size_t j = 1; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f = ify(j, i, nx);
            Fe_int_y[f] = dx[i] * uy_star[f] * ((uy_star[f] > 0.0) ? rhoe_int_t[ic(j - 1, i, nx)] : rhoe_int_t[ic(j, i, nx)]);
        }
    }
    for (std::size_t i = 0; i < nx; ++i) {
        const double dxi = dx[i], f0 = ify(0, i, nx), fny = ify(ny, i, nx);
        if (periodic) {
            Fe_int_y[f0] = dxi * uy_star[f0] * ((uy_star[f0] > 0.0) ? rhoe_int_t[ic(ny - 1, i, nx)] : rhoe_int_t[ic(0, i, nx)]);
            Fe_int_y[fny] = Fe_int_y[f0];
        } else {
            Fe_int_y[f0] = dxi * uy_star[f0] * rhoe_int_t[ic(0, i, nx)];
            Fe_int_y[fny] = dxi * uy_star[fny] * rhoe_int_t[ic(ny - 1, i, nx)];
        }
    }
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(nc >= 10000)
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], vol = dxi * dyj, dtsv = dt / vol;
            const std::size_t c = ic(j, i, nx);
            const std::size_t fL = ifx(j, i, nx), fR = ifx(j, i + 1, nx);
            const std::size_t fB = ify(j, i, nx), fT = ify(j + 1, i, nx);
            const double u_in = dyj * (std::max(ux_star[fL], 0.0) + std::max(-ux_star[fR], 0.0))
                              + dxi * (std::max(uy_star[fB], 0.0) + std::max(-uy_star[fT], 0.0));
            local_cfl_max = std::max(local_cfl_max, (dt * u_in) / vol);
            const double S_kin_K = S_kin_xR[fL] + S_kin_xL[fR] + S_kin_yT[fB] + S_kin_yB[fT];
            const double be = -(Fe_int_x[fR] - Fe_int_x[fL]) - (Fe_int_y[fT] - Fe_int_y[fB]);
            const double rhoe_new = rhoe_int_t[c] * (1.0 + dt * Divu[c]) + dtsv * (be + S_kin_K);
            e[c] = std::max(rhoe_new / rho_new[c], 1e-14);
        }
    }
    if (max_cfl_ratio != nullptr) *max_cfl_ratio = local_cfl_max;
}

std::size_t run_euler_imex_2d(
    double* rho, double* e, double* ux, double* uy,
    const double* dx, const double* dy, std::size_t nx, std::size_t ny,
    double t_end, double gamma, double cfl, bool periodic
) {
    const std::size_t nc = nx * ny, nfx = ny * (nx + 1), nfy = (ny + 1) * nx;
    std::vector<double> rho_bak(nc), e_bak(nc), ux_bak(nfx), uy_bak(nfy);
    double t = 0.0;
    std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 50000) throw std::runtime_error("IMEX 2D solver exceeded max_steps.");
        double dt = compute_dt_imex_2d(rho, e, ux, uy, dx, dy, nx, ny, gamma, cfl);
        if (!(dt > 1e-12)) throw std::runtime_error("IMEX 2D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        std::copy(rho, rho + nc, rho_bak.begin());
        std::copy(e, e + nc, e_bak.begin());
        std::copy(ux, ux + nfx, ux_bak.begin());
        std::copy(uy, uy + nfy, uy_bak.begin());
        while (true) {
            double cfl_used = 0.0;
            step_euler_imex_2d(rho, e, ux, uy, dx, dy, nx, ny, dt, gamma, periodic, &cfl_used);
            if (cfl_used <= 1.0) break;
            dt *= 0.5;
            if (!(dt > 1e-12)) throw std::runtime_error("IMEX 2D CFL halving collapsed.");
            std::copy(rho_bak.begin(), rho_bak.end(), rho);
            std::copy(e_bak.begin(), e_bak.end(), e);
            std::copy(ux_bak.begin(), ux_bak.end(), ux);
            std::copy(uy_bak.begin(), uy_bak.end(), uy);
        }
        t += dt; ++n_steps;
    }
    return n_steps;
}

} // namespace slp

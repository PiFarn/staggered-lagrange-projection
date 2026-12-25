#include "slp_kernel_3d.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace slp {

namespace {
inline std::size_t ic(std::size_t k, std::size_t j, std::size_t i, std::size_t ny, std::size_t nx) {
    return (k * ny + j) * nx + i;
}
inline std::size_t ifx(std::size_t k, std::size_t j, std::size_t i, std::size_t ny, std::size_t nx) {
    return (k * ny + j) * (nx + 1) + i;
}
inline std::size_t ify(std::size_t k, std::size_t j, std::size_t i, std::size_t ny, std::size_t nx) {
    return (k * (ny + 1) + j) * nx + i;
}
inline std::size_t ifz(std::size_t k, std::size_t j, std::size_t i, std::size_t ny, std::size_t nx) {
    return (k * ny + j) * nx + i;
}
} // namespace

double compute_dt_3d(
    const double* rho, const double* e,
    const double* ux, const double* uy, const double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double gamma, double cfl
) {
    const double gm1 = gamma - 1.0;
    std::vector<double> kmin(nz, 1e30);

    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        double lmin = 1e30;
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i];
                const std::size_t c = ic(k, j, i, ny, nx);
                const double r = std::max(rho[c], 1e-8);
                const double p = std::max(gm1 * r * e[c], 1e-14);
                const double cs = std::sqrt(gamma * p / r);
                const double vx = std::max(std::abs(ux[ifx(k, j, i, ny, nx)]) + cs,
                                           std::abs(ux[ifx(k, j, i + 1, ny, nx)]) + cs);
                const double vy = std::max(std::abs(uy[ify(k, j, i, ny, nx)]) + cs,
                                           std::abs(uy[ify(k, j + 1, i, ny, nx)]) + cs);
                const double vz = std::max(std::abs(uz[ifz(k, j, i, ny, nx)]) + cs,
                                           std::abs(uz[ifz(k + 1, j, i, ny, nx)]) + cs);
                const double sf = dyj * dzk * vx + dxi * dzk * vy + dxi * dyj * vz;
                if (sf > 0.0) lmin = std::min(lmin, (dxi * dyj * dzk) / sf);
            }
        }
        kmin[k] = lmin;
    }
    const double dtm = *std::min_element(kmin.begin(), kmin.end());
    return (dtm < 1e29) ? (cfl * dtm) : 0.0;
}

void step_euler_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double dt, double gamma, bool periodic
) {
    const double gm1 = gamma - 1.0;
    const std::size_t nc = nz * ny * nx;
    const std::size_t nfx = nz * ny * (nx + 1);
    const std::size_t nfy = nz * (ny + 1) * nx;
    const std::size_t nfz = (nz + 1) * ny * nx;

    std::vector<double> dxf(nx + 1), dyf(ny + 1), dzf(nz + 1);
    for (std::size_t i = 1; i < nx; ++i) dxf[i] = 0.5 * (dx[i - 1] + dx[i]);
    dxf[0] = periodic ? 0.5 * (dx[nx - 1] + dx[0]) : 0.5 * dx[0];
    dxf[nx] = periodic ? dxf[0] : 0.5 * dx[nx - 1];

    for (std::size_t j = 1; j < ny; ++j) dyf[j] = 0.5 * (dy[j - 1] + dy[j]);
    dyf[0] = periodic ? 0.5 * (dy[ny - 1] + dy[0]) : 0.5 * dy[0];
    dyf[ny] = periodic ? dyf[0] : 0.5 * dy[ny - 1];

    for (std::size_t k = 1; k < nz; ++k) dzf[k] = 0.5 * (dz[k - 1] + dz[k]);
    dzf[0] = periodic ? 0.5 * (dz[nz - 1] + dz[0]) : 0.5 * dz[0];
    dzf[nz] = periodic ? dzf[0] : 0.5 * dz[nz - 1];

    std::vector<double> ro(nc), eo(nc), eto(nc), Pi(nc), vs(nc), asq(nc);
    std::vector<double> uxo(ux, ux + nfx), uyo(uy, uy + nfy), uzo(uz, uz + nfz);

    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t c = ic(k, j, i, ny, nx);
                const double r = std::max(rho[c], 1e-8), ei = std::max(e[c], 1e-14);
                const double p = std::max(gm1 * r * ei, 1e-14), cs = std::sqrt(gamma * p / r);
                const double uL = ux[ifx(k, j, i, ny, nx)], uR = ux[ifx(k, j, i + 1, ny, nx)];
                const double vB = uy[ify(k, j, i, ny, nx)], vT = uy[ify(k, j + 1, i, ny, nx)];
                const double wD = uz[ifz(k, j, i, ny, nx)], wU = uz[ifz(k + 1, j, i, ny, nx)];
                ro[c] = r; eo[c] = ei;
                eto[c] = ei + 0.25 * (uL * uL + uR * uR + vB * vB + vT * vT + wD * wD + wU * wU);
                Pi[c] = p; vs[c] = cs; asq[c] = r * r * cs * cs;
            }
        }
    }

    std::vector<double> rfxo(nfx), uxs(nfx), rfyo(nfy), uys(nfy), rfzo(nfz), uzs(nfz);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t cL = ic(k, j, i - 1, ny, nx), cR = ic(k, j, i, ny, nx), f = ifx(k, j, i, ny, nx);
                rfxo[f] = (dx[i - 1] * ro[cL] + dx[i] * ro[cR]) / (2.0 * dxf[i]);
                uxs[f] = uxo[f] - 0.5 * (Pi[cR] - Pi[cL]) / (rfxo[f] * 0.5 * (vs[cL] + vs[cR]));
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx);
            const std::size_t c0 = ic(k, j, 0, ny, nx), cL = ic(k, j, nx - 1, ny, nx);
            if (periodic) {
                rfxo[f0] = (dx[nx - 1] * ro[cL] + dx[0] * ro[c0]) / (2.0 * dxf[0]);
                uxs[f0] = uxo[f0] - 0.5 * (Pi[c0] - Pi[cL]) / (rfxo[f0] * 0.5 * (vs[cL] + vs[c0]));
                rfxo[fnx] = rfxo[f0]; uxs[fnx] = uxs[f0];
            } else {
                rfxo[f0] = ro[c0]; uxs[f0] = uxo[f0]; rfxo[fnx] = ro[cL]; uxs[fnx] = uxo[fnx];
            }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cB = ic(k, j - 1, i, ny, nx), cT = ic(k, j, i, ny, nx), f = ify(k, j, i, ny, nx);
                rfyo[f] = (dy[j - 1] * ro[cB] + dy[j] * ro[cT]) / (2.0 * dyf[j]);
                uys[f] = uyo[f] - 0.5 * (Pi[cT] - Pi[cB]) / (rfyo[f] * 0.5 * (vs[cB] + vs[cT]));
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx);
            const std::size_t c0 = ic(k, 0, i, ny, nx), cT = ic(k, ny - 1, i, ny, nx);
            if (periodic) {
                rfyo[f0] = (dy[ny - 1] * ro[cT] + dy[0] * ro[c0]) / (2.0 * dyf[0]);
                uys[f0] = uyo[f0] - 0.5 * (Pi[c0] - Pi[cT]) / (rfyo[f0] * 0.5 * (vs[cT] + vs[c0]));
                rfyo[fny] = rfyo[f0]; uys[fny] = uys[f0];
            } else {
                rfyo[f0] = ro[c0]; uys[f0] = uyo[f0]; rfyo[fny] = ro[cT]; uys[fny] = uyo[fny];
            }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cD = ic(k - 1, j, i, ny, nx), cU = ic(k, j, i, ny, nx), f = ifz(k, j, i, ny, nx);
                rfzo[f] = (dz[k - 1] * ro[cD] + dz[k] * ro[cU]) / (2.0 * dzf[k]);
                uzs[f] = uzo[f] - 0.5 * (Pi[cU] - Pi[cD]) / (rfzo[f] * 0.5 * (vs[cD] + vs[cU]));
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx);
            const std::size_t c0 = ic(0, j, i, ny, nx), cU = ic(nz - 1, j, i, ny, nx);
            if (periodic) {
                rfzo[f0] = (dz[nz - 1] * ro[cU] + dz[0] * ro[c0]) / (2.0 * dzf[0]);
                uzs[f0] = uzo[f0] - 0.5 * (Pi[c0] - Pi[cU]) / (rfzo[f0] * 0.5 * (vs[cU] + vs[c0]));
                rfzo[fnz] = rfzo[f0]; uzs[fnz] = uzs[f0];
            } else {
                rfzo[f0] = ro[c0]; uzs[f0] = uzo[f0]; rfzo[fnz] = ro[cU]; uzs[fnz] = uzo[fnz];
            }
        }
    }

    std::vector<double> Divu(nc), Jr(nc), rt(nc), Pit(nc);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], dtsv = dt / (dxi * dyj * dzk);
                const std::size_t c = ic(k, j, i, ny, nx);
                Divu[c] = dyj * dzk * (uxs[ifx(k, j, i + 1, ny, nx)] - uxs[ifx(k, j, i, ny, nx)])
                        + dxi * dzk * (uys[ify(k, j + 1, i, ny, nx)] - uys[ify(k, j, i, ny, nx)])
                        + dxi * dyj * (uzs[ifz(k + 1, j, i, ny, nx)] - uzs[ifz(k, j, i, ny, nx)]);
                Jr[c] = std::max(1.0 + dtsv * Divu[c], 0.1);
                rt[c] = ro[c] / Jr[c];
                Pit[c] = Pi[c] - asq[c] * Divu[c] * dtsv / ro[c];
            }
        }
    }

    std::vector<double> Jvx(nfx), rfxt(nfx), uxt(nfx), Pifx(nfx);
    std::vector<double> Jvy(nfy), rfyt(nfy), uyt(nfy), Pify(nfy);
    std::vector<double> Jvz(nfz), rfzt(nfz), uzt(nfz), Pifz(nfz);

    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t cL = ic(k, j, i - 1, ny, nx), cR = ic(k, j, i, ny, nx), f = ifx(k, j, i, ny, nx);
                const double dtsvf = dt / (dxf[i] * dyj * dzk);
                uxt[f] = (rfxo[f] < 1e-3) ? uxo[f] : uxo[f] - dyj * dzk * (Pit[cR] - Pit[cL]) * dtsvf / rfxo[f];
                Jvx[f] = std::max(1.0 + dtsvf * 0.5 * (Divu[cL] + Divu[cR]), 0.1);
                rfxt[f] = rfxo[f] / Jvx[f];
                const double mL = ro[cL] * dx[i - 1], mR = ro[cR] * dx[i], ph = mR / (mL + mR);
                Pifx[f] = ph * Pit[cL] + (1.0 - ph) * Pit[cR];
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx);
            const std::size_t c0 = ic(k, j, 0, ny, nx), cL = ic(k, j, nx - 1, ny, nx);
            if (periodic) {
                const double dtsvf0 = dt / (dxf[0] * dyj * dzk);
                uxt[f0] = uxo[f0] - dyj * dzk * (Pit[c0] - Pit[cL]) * dtsvf0 / rfxo[f0];
                Jvx[f0] = std::max(1.0 + dtsvf0 * 0.5 * (Divu[cL] + Divu[c0]), 0.1);
                rfxt[f0] = rfxo[f0] / Jvx[f0];
                const double mL = ro[cL] * dx[nx - 1], mR = ro[c0] * dx[0], ph = mR / (mL + mR);
                Pifx[f0] = ph * Pit[cL] + (1.0 - ph) * Pit[c0];
                uxt[fnx] = uxt[f0]; Jvx[fnx] = Jvx[f0]; rfxt[fnx] = rfxt[f0]; Pifx[fnx] = Pifx[f0];
            } else {
                uxt[f0] = uxo[f0]; Jvx[f0] = std::max(1.0 + (dt / (dx[0] * dyj * dzk)) * Divu[c0], 0.1);
                rfxt[f0] = rfxo[f0] / Jvx[f0]; Pifx[f0] = Pit[c0];
                uxt[fnx] = uxo[fnx]; Jvx[fnx] = std::max(1.0 + (dt / (dx[nx - 1] * dyj * dzk)) * Divu[cL], 0.1);
                rfxt[fnx] = rfxo[fnx] / Jvx[fnx]; Pifx[fnx] = Pit[cL];
            }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], dtsvf = dt / (dxi * dyf[j] * dzk);
                const std::size_t cB = ic(k, j - 1, i, ny, nx), cT = ic(k, j, i, ny, nx), f = ify(k, j, i, ny, nx);
                uyt[f] = (rfyo[f] < 1e-3) ? uyo[f] : uyo[f] - dxi * dzk * (Pit[cT] - Pit[cB]) * dtsvf / rfyo[f];
                Jvy[f] = std::max(1.0 + dtsvf * 0.5 * (Divu[cB] + Divu[cT]), 0.1);
                rfyt[f] = rfyo[f] / Jvy[f];
                const double mB = ro[cB] * dy[j - 1], mT = ro[cT] * dy[j], ph = mT / (mB + mT);
                Pify[f] = ph * Pit[cB] + (1.0 - ph) * Pit[cT];
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx);
            const std::size_t c0 = ic(k, 0, i, ny, nx), cT = ic(k, ny - 1, i, ny, nx);
            if (periodic) {
                const double dtsvf0 = dt / (dxi * dyf[0] * dzk);
                uyt[f0] = uyo[f0] - dxi * dzk * (Pit[c0] - Pit[cT]) * dtsvf0 / rfyo[f0];
                Jvy[f0] = std::max(1.0 + dtsvf0 * 0.5 * (Divu[cT] + Divu[c0]), 0.1);
                rfyt[f0] = rfyo[f0] / Jvy[f0];
                const double mB = ro[cT] * dy[ny - 1], mT = ro[c0] * dy[0], ph = mT / (mB + mT);
                Pify[f0] = ph * Pit[cT] + (1.0 - ph) * Pit[c0];
                uyt[fny] = uyt[f0]; Jvy[fny] = Jvy[f0]; rfyt[fny] = rfyt[f0]; Pify[fny] = Pify[f0];
            } else {
                uyt[f0] = uyo[f0]; Jvy[f0] = std::max(1.0 + (dt / (dxi * dy[0] * dzk)) * Divu[c0], 0.1);
                rfyt[f0] = rfyo[f0] / Jvy[f0]; Pify[f0] = Pit[c0];
                uyt[fny] = uyo[fny]; Jvy[fny] = std::max(1.0 + (dt / (dxi * dy[ny - 1] * dzk)) * Divu[cT], 0.1);
                rfyt[fny] = rfyo[fny] / Jvy[fny]; Pify[fny] = Pit[cT];
            }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], dtsvf = dt / (dxi * dyj * dzf[k]);
                const std::size_t cD = ic(k - 1, j, i, ny, nx), cU = ic(k, j, i, ny, nx), f = ifz(k, j, i, ny, nx);
                uzt[f] = (rfzo[f] < 1e-3) ? uzo[f] : uzo[f] - dxi * dyj * (Pit[cU] - Pit[cD]) * dtsvf / rfzo[f];
                Jvz[f] = std::max(1.0 + dtsvf * 0.5 * (Divu[cD] + Divu[cU]), 0.1);
                rfzt[f] = rfzo[f] / Jvz[f];
                const double mD = ro[cD] * dz[k - 1], mU = ro[cU] * dz[k], ph = mU / (mD + mU);
                Pifz[f] = ph * Pit[cD] + (1.0 - ph) * Pit[cU];
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx);
            const std::size_t c0 = ic(0, j, i, ny, nx), cU = ic(nz - 1, j, i, ny, nx);
            if (periodic) {
                const double dtsvf0 = dt / (dxi * dyj * dzf[0]);
                uzt[f0] = uzo[f0] - dxi * dyj * (Pit[c0] - Pit[cU]) * dtsvf0 / rfzo[f0];
                Jvz[f0] = std::max(1.0 + dtsvf0 * 0.5 * (Divu[cU] + Divu[c0]), 0.1);
                rfzt[f0] = rfzo[f0] / Jvz[f0];
                const double mD = ro[cU] * dz[nz - 1], mU = ro[c0] * dz[0], ph = mU / (mD + mU);
                Pifz[f0] = ph * Pit[cU] + (1.0 - ph) * Pit[c0];
                uzt[fnz] = uzt[f0]; Jvz[fnz] = Jvz[f0]; rfzt[fnz] = rfzt[f0]; Pifz[fnz] = Pifz[f0];
            } else {
                uzt[f0] = uzo[f0]; Jvz[f0] = std::max(1.0 + (dt / (dxi * dyj * dz[0])) * Divu[c0], 0.1);
                rfzt[f0] = rfzo[f0] / Jvz[f0]; Pifz[f0] = Pit[c0];
                uzt[fnz] = uzo[fnz]; Jvz[fnz] = std::max(1.0 + (dt / (dxi * dyj * dz[nz - 1])) * Divu[cU], 0.1);
                rfzt[fnz] = rfzo[fnz] / Jvz[fnz]; Pifz[fnz] = Pit[cU];
            }
        }
    }

    std::vector<double> Fmx(nfx), Fmy(nfy), Fmz(nfz);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t f = ifx(k, j, i, ny, nx);
                Fmx[f] = dyj * dzk * uxs[f] * ((uxs[f] > 0.0) ? rt[ic(k, j, i - 1, ny, nx)] : rt[ic(k, j, i, ny, nx)]);
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx);
            if (periodic) {
                Fmx[f0] = dyj * dzk * uxs[f0] * ((uxs[f0] > 0.0) ? rt[ic(k, j, nx - 1, ny, nx)] : rt[ic(k, j, 0, ny, nx)]);
                Fmx[fnx] = Fmx[f0];
            } else {
                Fmx[f0] = dyj * dzk * uxs[f0] * rt[ic(k, j, 0, ny, nx)];
                Fmx[fnx] = dyj * dzk * uxs[fnx] * rt[ic(k, j, nx - 1, ny, nx)];
            }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t f = ify(k, j, i, ny, nx);
                Fmy[f] = dx[i] * dzk * uys[f] * ((uys[f] > 0.0) ? rt[ic(k, j - 1, i, ny, nx)] : rt[ic(k, j, i, ny, nx)]);
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx);
            if (periodic) {
                Fmy[f0] = dxi * dzk * uys[f0] * ((uys[f0] > 0.0) ? rt[ic(k, ny - 1, i, ny, nx)] : rt[ic(k, 0, i, ny, nx)]);
                Fmy[fny] = Fmy[f0];
            } else {
                Fmy[f0] = dxi * dzk * uys[f0] * rt[ic(k, 0, i, ny, nx)];
                Fmy[fny] = dxi * dzk * uys[fny] * rt[ic(k, ny - 1, i, ny, nx)];
            }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t f = ifz(k, j, i, ny, nx);
                Fmz[f] = dx[i] * dyj * uzs[f] * ((uzs[f] > 0.0) ? rt[ic(k - 1, j, i, ny, nx)] : rt[ic(k, j, i, ny, nx)]);
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx);
            if (periodic) {
                Fmz[f0] = dxi * dyj * uzs[f0] * ((uzs[f0] > 0.0) ? rt[ic(nz - 1, j, i, ny, nx)] : rt[ic(0, j, i, ny, nx)]);
                Fmz[fnz] = Fmz[f0];
            } else {
                Fmz[f0] = dxi * dyj * uzs[f0] * rt[ic(0, j, i, ny, nx)];
                Fmz[fnz] = dxi * dyj * uzs[fnz] * rt[ic(nz - 1, j, i, ny, nx)];
            }
        }
    }

    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t c = ic(k, j, i, ny, nx);
                const double bm = -(Fmx[ifx(k, j, i + 1, ny, nx)] - Fmx[ifx(k, j, i, ny, nx)])
                                  - (Fmy[ify(k, j + 1, i, ny, nx)] - Fmy[ify(k, j, i, ny, nx)])
                                  - (Fmz[ifz(k + 1, j, i, ny, nx)] - Fmz[ifz(k, j, i, ny, nx)]);
                rho[c] = std::max(rt[c] * Jr[c] + bm * (dt / (dx[i] * dyj * dzk)), 1e-4);
            }
        }
    }

    const std::size_t isx = periodic ? 0 : 1;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = (k + 1 < nz) ? k + 1 : 0;
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
            for (std::size_t i = isx; i < nx; ++i) {
                const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = i, f = ifx(k, j, i, ny, nx);
                const double fL = 0.5 * (Fmx[ifx(k, j, iL, ny, nx)] + Fmx[f]);
                const double fR = 0.5 * (Fmx[f] + Fmx[ifx(k, j, iR + 1, ny, nx)]);
                const double uC = uxt[f];
                double bv = -(fR * ((fR > 0.0) ? uC : uxt[ifx(k, j, iR + 1, ny, nx)])
                            - fL * ((fL > 0.0) ? uxt[ifx(k, j, iL, ny, nx)] : uC));
                if (periodic || j > 0) {
                    const double fB = 0.5 * (Fmy[ify(k, j, iL, ny, nx)] + Fmy[ify(k, j, iR, ny, nx)]);
                    bv += fB * ((fB > 0.0) ? uxt[ifx(k, jB, i, ny, nx)] : uC);
                }
                if (periodic || j + 1 < ny) {
                    const double fT = 0.5 * (Fmy[ify(k, j + 1, iL, ny, nx)] + Fmy[ify(k, j + 1, iR, ny, nx)]);
                    bv -= fT * ((fT > 0.0) ? uC : uxt[ifx(k, jT, i, ny, nx)]);
                }
                if (periodic || k > 0) {
                    const double fD = 0.5 * (Fmz[ifz(k, j, iL, ny, nx)] + Fmz[ifz(k, j, iR, ny, nx)]);
                    bv += fD * ((fD > 0.0) ? uxt[ifx(kD, j, i, ny, nx)] : uC);
                }
                if (periodic || k + 1 < nz) {
                    const double fU = 0.5 * (Fmz[ifz(k + 1, j, iL, ny, nx)] + Fmz[ifz(k + 1, j, iR, ny, nx)]);
                    bv -= fU * ((fU > 0.0) ? uC : uxt[ifx(kU, j, i, ny, nx)]);
                }
                const double rfn = std::max((dx[iL] * rho[ic(k, j, iL, ny, nx)] + dx[iR] * rho[ic(k, j, iR, ny, nx)]) / (2.0 * dxf[i]), 1e-8);
                const double uc = (rfxt[f] * uC * Jvx[f] + bv * (dt / (dxf[i] * dyj * dzk))) / rfn;
                const double lim = (rfn < 5e-3) ? 20.0 : 1e6;
                ux[f] = (rfn <= 5e-4) ? 0.0 : std::clamp(uc, -lim, lim);
            }
            if (periodic) ux[ifx(k, j, nx, ny, nx)] = ux[ifx(k, j, 0, ny, nx)];
            else { ux[ifx(k, j, 0, ny, nx)] = uxt[ifx(k, j, 0, ny, nx)]; ux[ifx(k, j, nx, ny, nx)] = uxt[ifx(k, j, nx, ny, nx)]; }
        }
    }

    const std::size_t jsy = periodic ? 0 : 1;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = (k + 1 < nz) ? k + 1 : 0;
        for (std::size_t j = jsy; j < ny; ++j) {
            const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = j;
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, f = ify(k, j, i, ny, nx);
                const double fB = 0.5 * (Fmy[ify(k, jB, i, ny, nx)] + Fmy[f]);
                const double fT = 0.5 * (Fmy[f] + Fmy[ify(k, jT + 1, i, ny, nx)]);
                const double vC = uyt[f];
                double bv = -(fT * ((fT > 0.0) ? vC : uyt[ify(k, jT + 1, i, ny, nx)])
                            - fB * ((fB > 0.0) ? uyt[ify(k, jB, i, ny, nx)] : vC));
                if (periodic || i > 0) {
                    const double fL = 0.5 * (Fmx[ifx(k, jB, i, ny, nx)] + Fmx[ifx(k, jT, i, ny, nx)]);
                    bv += fL * ((fL > 0.0) ? uyt[ify(k, j, iL, ny, nx)] : vC);
                }
                if (periodic || i + 1 < nx) {
                    const double fR = 0.5 * (Fmx[ifx(k, jB, i + 1, ny, nx)] + Fmx[ifx(k, jT, i + 1, ny, nx)]);
                    bv -= fR * ((fR > 0.0) ? vC : uyt[ify(k, j, iR, ny, nx)]);
                }
                if (periodic || k > 0) {
                    const double fD = 0.5 * (Fmz[ifz(k, jB, i, ny, nx)] + Fmz[ifz(k, jT, i, ny, nx)]);
                    bv += fD * ((fD > 0.0) ? uyt[ify(kD, j, i, ny, nx)] : vC);
                }
                if (periodic || k + 1 < nz) {
                    const double fU = 0.5 * (Fmz[ifz(k + 1, jB, i, ny, nx)] + Fmz[ifz(k + 1, jT, i, ny, nx)]);
                    bv -= fU * ((fU > 0.0) ? vC : uyt[ify(kU, j, i, ny, nx)]);
                }
                const double rfn = std::max((dy[jB] * rho[ic(k, jB, i, ny, nx)] + dy[jT] * rho[ic(k, jT, i, ny, nx)]) / (2.0 * dyf[j]), 1e-8);
                const double vc = (rfyt[f] * vC * Jvy[f] + bv * (dt / (dx[i] * dyf[j] * dzk))) / rfn;
                const double lim = (rfn < 5e-3) ? 20.0 : 1e6;
                uy[f] = (rfn <= 5e-4) ? 0.0 : std::clamp(vc, -lim, lim);
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            if (periodic) uy[ify(k, ny, i, ny, nx)] = uy[ify(k, 0, i, ny, nx)];
            else { uy[ify(k, 0, i, ny, nx)] = uyt[ify(k, 0, i, ny, nx)]; uy[ify(k, ny, i, ny, nx)] = uyt[ify(k, ny, i, ny, nx)]; }
        }
    }

    const std::size_t ksz = periodic ? 0 : 1;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = ksz; k < nz; ++k) {
        const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = k;
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, f = ifz(k, j, i, ny, nx);
                const double fD = 0.5 * (Fmz[ifz(kD, j, i, ny, nx)] + Fmz[f]);
                const double fU = 0.5 * (Fmz[f] + Fmz[ifz(kU + 1, j, i, ny, nx)]);
                const double wC = uzt[f];
                double bv = -(fU * ((fU > 0.0) ? wC : uzt[ifz(kU + 1, j, i, ny, nx)])
                            - fD * ((fD > 0.0) ? uzt[ifz(kD, j, i, ny, nx)] : wC));
                if (periodic || i > 0) {
                    const double fL = 0.5 * (Fmx[ifx(kD, j, i, ny, nx)] + Fmx[ifx(kU, j, i, ny, nx)]);
                    bv += fL * ((fL > 0.0) ? uzt[ifz(k, j, iL, ny, nx)] : wC);
                }
                if (periodic || i + 1 < nx) {
                    const double fR = 0.5 * (Fmx[ifx(kD, j, i + 1, ny, nx)] + Fmx[ifx(kU, j, i + 1, ny, nx)]);
                    bv -= fR * ((fR > 0.0) ? wC : uzt[ifz(k, j, iR, ny, nx)]);
                }
                if (periodic || j > 0) {
                    const double fB = 0.5 * (Fmy[ify(kD, j, i, ny, nx)] + Fmy[ify(kU, j, i, ny, nx)]);
                    bv += fB * ((fB > 0.0) ? uzt[ifz(k, jB, i, ny, nx)] : wC);
                }
                if (periodic || j + 1 < ny) {
                    const double fT = 0.5 * (Fmy[ify(kD, j + 1, i, ny, nx)] + Fmy[ify(kU, j + 1, i, ny, nx)]);
                    bv -= fT * ((fT > 0.0) ? wC : uzt[ifz(k, jT, i, ny, nx)]);
                }
                const double rfn = std::max((dz[kD] * rho[ic(kD, j, i, ny, nx)] + dz[kU] * rho[ic(kU, j, i, ny, nx)]) / (2.0 * dzf[k]), 1e-8);
                const double wc = (rfzt[f] * wC * Jvz[f] + bv * (dt / (dx[i] * dyj * dzf[k]))) / rfn;
                const double lim = (rfn < 5e-3) ? 20.0 : 1e6;
                uz[f] = (rfn <= 5e-4) ? 0.0 : std::clamp(wc, -lim, lim);
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            if (periodic) uz[ifz(nz, j, i, ny, nx)] = uz[ifz(0, j, i, ny, nx)];
            else { uz[ifz(0, j, i, ny, nx)] = uzt[ifz(0, j, i, ny, nx)]; uz[ifz(nz, j, i, ny, nx)] = uzt[ifz(nz, j, i, ny, nx)]; }
        }
    }

    std::vector<double> ret(nc), Fex(nfx), Fey(nfy), Fez(nfz);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], dtsv = dt / (dxi * dyj * dzk);
                const std::size_t c = ic(k, j, i, ny, nx);
                const double w = dyj * dzk * (Pifx[ifx(k, j, i + 1, ny, nx)] * uxs[ifx(k, j, i + 1, ny, nx)] - Pifx[ifx(k, j, i, ny, nx)] * uxs[ifx(k, j, i, ny, nx)])
                               + dxi * dzk * (Pify[ify(k, j + 1, i, ny, nx)] * uys[ify(k, j + 1, i, ny, nx)] - Pify[ify(k, j, i, ny, nx)] * uys[ify(k, j, i, ny, nx)])
                               + dxi * dyj * (Pifz[ifz(k + 1, j, i, ny, nx)] * uzs[ifz(k + 1, j, i, ny, nx)] - Pifz[ifz(k, j, i, ny, nx)] * uzs[ifz(k, j, i, ny, nx)]);
                ret[c] = rt[c] * ((ro[c] * eto[c] - w * dtsv) / ro[c]);
            }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t f = ifx(k, j, i, ny, nx);
                Fex[f] = dyj * dzk * uxs[f] * ((uxs[f] > 0.0) ? ret[ic(k, j, i - 1, ny, nx)] : ret[ic(k, j, i, ny, nx)]);
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx);
            if (periodic) {
                Fex[f0] = dyj * dzk * uxs[f0] * ((uxs[f0] > 0.0) ? ret[ic(k, j, nx - 1, ny, nx)] : ret[ic(k, j, 0, ny, nx)]);
                Fex[fnx] = Fex[f0];
            } else {
                Fex[f0] = dyj * dzk * uxs[f0] * ret[ic(k, j, 0, ny, nx)];
                Fex[fnx] = dyj * dzk * uxs[fnx] * ret[ic(k, j, nx - 1, ny, nx)];
            }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t f = ify(k, j, i, ny, nx);
                Fey[f] = dx[i] * dzk * uys[f] * ((uys[f] > 0.0) ? ret[ic(k, j - 1, i, ny, nx)] : ret[ic(k, j, i, ny, nx)]);
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx);
            if (periodic) {
                Fey[f0] = dxi * dzk * uys[f0] * ((uys[f0] > 0.0) ? ret[ic(k, ny - 1, i, ny, nx)] : ret[ic(k, 0, i, ny, nx)]);
                Fey[fny] = Fey[f0];
            } else {
                Fey[f0] = dxi * dzk * uys[f0] * ret[ic(k, 0, i, ny, nx)];
                Fey[fny] = dxi * dzk * uys[fny] * ret[ic(k, ny - 1, i, ny, nx)];
            }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t f = ifz(k, j, i, ny, nx);
                Fez[f] = dx[i] * dyj * uzs[f] * ((uzs[f] > 0.0) ? ret[ic(k - 1, j, i, ny, nx)] : ret[ic(k, j, i, ny, nx)]);
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i];
            const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx);
            if (periodic) {
                Fez[f0] = dxi * dyj * uzs[f0] * ((uzs[f0] > 0.0) ? ret[ic(nz - 1, j, i, ny, nx)] : ret[ic(0, j, i, ny, nx)]);
                Fez[fnz] = Fez[f0];
            } else {
                Fez[f0] = dxi * dyj * uzs[f0] * ret[ic(0, j, i, ny, nx)];
                Fez[fnz] = dxi * dyj * uzs[fnz] * ret[ic(nz - 1, j, i, ny, nx)];
            }
        }
    }

    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dtsv = dt / (dx[i] * dyj * dzk);
                const std::size_t c = ic(k, j, i, ny, nx);
                const double be = -(Fex[ifx(k, j, i + 1, ny, nx)] - Fex[ifx(k, j, i, ny, nx)])
                                  - (Fey[ify(k, j + 1, i, ny, nx)] - Fey[ify(k, j, i, ny, nx)])
                                  - (Fez[ifz(k + 1, j, i, ny, nx)] - Fez[ifz(k, j, i, ny, nx)]);
                const double eu = (ret[c] * Jr[c] + be * dtsv) / rho[c];
                const double uL = ux[ifx(k, j, i, ny, nx)], uR = ux[ifx(k, j, i + 1, ny, nx)];
                const double vB = uy[ify(k, j, i, ny, nx)], vT = uy[ify(k, j + 1, i, ny, nx)];
                const double wD = uz[ifz(k, j, i, ny, nx)], wU = uz[ifz(k + 1, j, i, ny, nx)];
                const double ec = eu - 0.25 * (uL * uL + uR * uR + vB * vB + vT * vT + wD * wD + wU * wU);
                if (ec <= 1e-5 || rho[c] <= 2e-3) {
                    e[c] = std::clamp(eo[c] - (Pit[c] * Divu[c] * dtsv) / ro[c], 1e-12, 10.0);
                } else {
                    e[c] = ec;
                }
            }
        }
    }
}

std::size_t run_euler_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double t_end, double gamma, double cfl, bool periodic
) {
    double t = 0.0;
    std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 15000) throw std::runtime_error("3D solver exceeded max_steps.");
        double dt = compute_dt_3d(rho, e, ux, uy, uz, dx, dy, dz, nx, ny, nz, gamma, cfl);
        if (!(dt > 1e-9)) throw std::runtime_error("3D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        step_euler_3d(rho, e, ux, uy, uz, dx, dy, dz, nx, ny, nz, dt, gamma, periodic);
        t += dt; ++n_steps;
    }
    return n_steps;
}


double compute_dt_imex_3d(
    const double* rho, const double* e,
    const double* ux, const double* uy, const double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double gamma, double cfl
) {
    (void)rho; (void)e; (void)gamma;
    std::vector<double> kmin(nz, 1e30);

    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        double lmin = 1e30;
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i];
                const double vx = std::max(std::abs(ux[ifx(k, j, i, ny, nx)]), std::abs(ux[ifx(k, j, i + 1, ny, nx)]));
                const double vy = std::max(std::abs(uy[ify(k, j, i, ny, nx)]), std::abs(uy[ify(k, j + 1, i, ny, nx)]));
                const double vz = std::max(std::abs(uz[ifz(k, j, i, ny, nx)]), std::abs(uz[ifz(k + 1, j, i, ny, nx)]));
                const double sf = std::max(dyj * dzk * vx + dxi * dzk * vy + dxi * dyj * vz,
                                           1e-3 * (dyj * dzk + dxi * dzk + dxi * dyj));
                lmin = std::min(lmin, (dxi * dyj * dzk) / sf);
            }
        }
        kmin[k] = lmin;
    }
    const double dtm = *std::min_element(kmin.begin(), kmin.end());
    return (dtm < 1e29) ? (cfl * dtm) : 0.0;
}

void step_euler_imex_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double dt, double gamma, bool periodic
) {
    const double gm1 = gamma - 1.0;
    const std::size_t nc = nz * ny * nx;
    const std::size_t nfx = nz * ny * (nx + 1);
    const std::size_t nfy = nz * (ny + 1) * nx;
    const std::size_t nfz = (nz + 1) * ny * nx;

    std::vector<double> dxf(nx + 1), dyf(ny + 1), dzf(nz + 1);
    for (std::size_t i = 1; i < nx; ++i) dxf[i] = 0.5 * (dx[i - 1] + dx[i]);
    dxf[0] = periodic ? 0.5 * (dx[nx - 1] + dx[0]) : 0.5 * dx[0];
    dxf[nx] = periodic ? dxf[0] : 0.5 * dx[nx - 1];

    for (std::size_t j = 1; j < ny; ++j) dyf[j] = 0.5 * (dy[j - 1] + dy[j]);
    dyf[0] = periodic ? 0.5 * (dy[ny - 1] + dy[0]) : 0.5 * dy[0];
    dyf[ny] = periodic ? dyf[0] : 0.5 * dy[ny - 1];

    for (std::size_t k = 1; k < nz; ++k) dzf[k] = 0.5 * (dz[k - 1] + dz[k]);
    dzf[0] = periodic ? 0.5 * (dz[nz - 1] + dz[0]) : 0.5 * dz[0];
    dzf[nz] = periodic ? dzf[0] : 0.5 * dz[nz - 1];

    std::vector<double> ro(nc), eo(nc), eto(nc), Pi(nc), asq(nc);
    std::vector<double> uxo(ux, ux + nfx), uyo(uy, uy + nfy), uzo(uz, uz + nfz);

    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t c = ic(k, j, i, ny, nx);
                const double r = std::max(rho[c], 1e-8), ei = std::max(e[c], 1e-14);
                const double p = std::max(gm1 * r * ei, 1e-14), cs = std::sqrt(gamma * p / r);
                const double uL = ux[ifx(k, j, i, ny, nx)], uR = ux[ifx(k, j, i + 1, ny, nx)];
                const double vB = uy[ify(k, j, i, ny, nx)], vT = uy[ify(k, j + 1, i, ny, nx)];
                const double wD = uz[ifz(k, j, i, ny, nx)], wU = uz[ifz(k + 1, j, i, ny, nx)];
                ro[c] = r; eo[c] = ei;
                eto[c] = ei + 0.25 * (uL * uL + uR * uR + vB * vB + vT * vT + wD * wD + wU * wU);
                Pi[c] = p; asq[c] = r * r * cs * cs;
            }
        }
    }

    std::vector<double> rfxo(nfx), rfyo(nfy), rfzo(nfz);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t cL = ic(k, j, i - 1, ny, nx), cR = ic(k, j, i, ny, nx);
                rfxo[ifx(k, j, i, ny, nx)] = (dx[i - 1] * ro[cL] + dx[i] * ro[cR]) / (2.0 * dxf[i]);
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx);
            const std::size_t c0 = ic(k, j, 0, ny, nx), cL = ic(k, j, nx - 1, ny, nx);
            if (periodic) { rfxo[f0] = (dx[nx - 1] * ro[cL] + dx[0] * ro[c0]) / (2.0 * dxf[0]); rfxo[fnx] = rfxo[f0]; }
            else { rfxo[f0] = ro[c0]; rfxo[fnx] = ro[cL]; }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cB = ic(k, j - 1, i, ny, nx), cT = ic(k, j, i, ny, nx);
                rfyo[ify(k, j, i, ny, nx)] = (dy[j - 1] * ro[cB] + dy[j] * ro[cT]) / (2.0 * dyf[j]);
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx);
            const std::size_t c0 = ic(k, 0, i, ny, nx), cT = ic(k, ny - 1, i, ny, nx);
            if (periodic) { rfyo[f0] = (dy[ny - 1] * ro[cT] + dy[0] * ro[c0]) / (2.0 * dyf[0]); rfyo[fny] = rfyo[f0]; }
            else { rfyo[f0] = ro[c0]; rfyo[fny] = ro[cT]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cD = ic(k - 1, j, i, ny, nx), cU = ic(k, j, i, ny, nx);
                rfzo[ifz(k, j, i, ny, nx)] = (dz[k - 1] * ro[cD] + dz[k] * ro[cU]) / (2.0 * dzf[k]);
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx);
            const std::size_t c0 = ic(0, j, i, ny, nx), cU = ic(nz - 1, j, i, ny, nx);
            if (periodic) { rfzo[f0] = (dz[nz - 1] * ro[cU] + dz[0] * ro[c0]) / (2.0 * dzf[0]); rfzo[fnz] = rfzo[f0]; }
            else { rfzo[f0] = ro[c0]; rfzo[fnz] = ro[cU]; }
        }
    }

    std::vector<double> diag(nc), cxL(nc, 0.0), cxR(nc, 0.0), cyB(nc, 0.0), cyT(nc, 0.0), czD(nc, 0.0), czU(nc, 0.0), rhs(nc);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], vol = dxi * dyj * dzk;
                const std::size_t c = ic(k, j, i, ny, nx);
                const double wd = (vol * ro[c]) / asq[c];
                const double gL = (!periodic && i == 0) ? 0.0 : (dt * dt * dyj * dzk) / (dxf[i] * rfxo[ifx(k, j, i, ny, nx)]);
                const double gR = (!periodic && i + 1 == nx) ? 0.0 : (dt * dt * dyj * dzk) / (dxf[i + 1] * rfxo[ifx(k, j, i + 1, ny, nx)]);
                const double gB = (!periodic && j == 0) ? 0.0 : (dt * dt * dxi * dzk) / (dyf[j] * rfyo[ify(k, j, i, ny, nx)]);
                const double gT = (!periodic && j + 1 == ny) ? 0.0 : (dt * dt * dxi * dzk) / (dyf[j + 1] * rfyo[ify(k, j + 1, i, ny, nx)]);
                const double gD = (!periodic && k == 0) ? 0.0 : (dt * dt * dxi * dyj) / (dzf[k] * rfzo[ifz(k, j, i, ny, nx)]);
                const double gU = (!periodic && k + 1 == nz) ? 0.0 : (dt * dt * dxi * dyj) / (dzf[k + 1] * rfzo[ifz(k + 1, j, i, ny, nx)]);
                cxL[c] = gL; cxR[c] = gR; cyB[c] = gB; cyT[c] = gT; czD[c] = gD; czU[c] = gU;
                diag[c] = wd + gL + gR + gB + gT + gD + gU;
                const double div0 = dyj * dzk * (uxo[ifx(k, j, i + 1, ny, nx)] - uxo[ifx(k, j, i, ny, nx)])
                                  + dxi * dzk * (uyo[ify(k, j + 1, i, ny, nx)] - uyo[ify(k, j, i, ny, nx)])
                                  + dxi * dyj * (uzo[ifz(k + 1, j, i, ny, nx)] - uzo[ifz(k, j, i, ny, nx)]);
                rhs[c] = wd * Pi[c] - dt * div0;
            }
        }
    }

    std::vector<double> Pit = Pi, r_cg(nc), z_cg(nc), p_cg(nc), Ap(nc);
    auto apply_A = [&](const std::vector<double>& xin, std::vector<double>& yout) {
        #pragma omp parallel for schedule(static) if(nz >= 8)
        for (std::size_t k = 0; k < nz; ++k) {
            const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = (k + 1 < nz) ? k + 1 : 0;
            for (std::size_t j = 0; j < ny; ++j) {
                const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
                for (std::size_t i = 0; i < nx; ++i) {
                    const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0;
                    const std::size_t c = ic(k, j, i, ny, nx);
                    double v = diag[c] * xin[c];
                    if (cxL[c] > 0.0) v -= cxL[c] * xin[ic(k, j, iL, ny, nx)];
                    if (cxR[c] > 0.0) v -= cxR[c] * xin[ic(k, j, iR, ny, nx)];
                    if (cyB[c] > 0.0) v -= cyB[c] * xin[ic(k, jB, i, ny, nx)];
                    if (cyT[c] > 0.0) v -= cyT[c] * xin[ic(k, jT, i, ny, nx)];
                    if (czD[c] > 0.0) v -= czD[c] * xin[ic(kD, j, i, ny, nx)];
                    if (czU[c] > 0.0) v -= czU[c] * xin[ic(kU, j, i, ny, nx)];
                    yout[c] = v;
                }
            }
        }
    };

    apply_A(Pit, Ap);
    double rz_old = 0.0, rhs_n2 = 0.0;
    for (std::size_t c = 0; c < nc; ++c) {
        r_cg[c] = rhs[c] - Ap[c]; z_cg[c] = r_cg[c] / diag[c]; p_cg[c] = z_cg[c];
        rz_old += r_cg[c] * z_cg[c]; rhs_n2 += rhs[c] * rhs[c];
    }
    const double tol2 = 1e-24 * std::max(rhs_n2, 1.0);
    for (int it = 0; it < 500; ++it) {
        if (rz_old <= tol2) break;
        apply_A(p_cg, Ap);
        double pAp = 0.0;
        for (std::size_t c = 0; c < nc; ++c) pAp += p_cg[c] * Ap[c];
        if (pAp <= 0.0) break;
        const double alpha = rz_old / pAp;
        double rz_new = 0.0;
        for (std::size_t c = 0; c < nc; ++c) {
            Pit[c] += alpha * p_cg[c]; r_cg[c] -= alpha * Ap[c];
            z_cg[c] = r_cg[c] / diag[c]; rz_new += r_cg[c] * z_cg[c];
        }
        const double beta = rz_new / rz_old;
        for (std::size_t c = 0; c < nc; ++c) p_cg[c] = z_cg[c] + beta * p_cg[c];
        rz_old = rz_new;
    }

    std::vector<double> uxs(nfx), uys(nfy), uzs(nfz);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t cL = ic(k, j, i - 1, ny, nx), cR = ic(k, j, i, ny, nx), f = ifx(k, j, i, ny, nx);
                uxs[f] = uxo[f] - (dt / (dxf[i] * rfxo[f])) * (Pit[cR] - Pit[cL]);
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx), c0 = ic(k, j, 0, ny, nx), cL = ic(k, j, nx - 1, ny, nx);
            if (periodic) { uxs[f0] = uxo[f0] - (dt / (dxf[0] * rfxo[f0])) * (Pit[c0] - Pit[cL]); uxs[fnx] = uxs[f0]; }
            else { uxs[f0] = uxo[f0]; uxs[fnx] = uxo[fnx]; }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cB = ic(k, j - 1, i, ny, nx), cT = ic(k, j, i, ny, nx), f = ify(k, j, i, ny, nx);
                uys[f] = uyo[f] - (dt / (dyf[j] * rfyo[f])) * (Pit[cT] - Pit[cB]);
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx), c0 = ic(k, 0, i, ny, nx), cT = ic(k, ny - 1, i, ny, nx);
            if (periodic) { uys[f0] = uyo[f0] - (dt / (dyf[0] * rfyo[f0])) * (Pit[c0] - Pit[cT]); uys[fny] = uys[f0]; }
            else { uys[f0] = uyo[f0]; uys[fny] = uyo[fny]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cD = ic(k - 1, j, i, ny, nx), cU = ic(k, j, i, ny, nx), f = ifz(k, j, i, ny, nx);
                uzs[f] = uzo[f] - (dt / (dzf[k] * rfzo[f])) * (Pit[cU] - Pit[cD]);
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx), c0 = ic(0, j, i, ny, nx), cU = ic(nz - 1, j, i, ny, nx);
            if (periodic) { uzs[f0] = uzo[f0] - (dt / (dzf[0] * rfzo[f0])) * (Pit[c0] - Pit[cU]); uzs[fnz] = uzs[f0]; }
            else { uzs[f0] = uzo[f0]; uzs[fnz] = uzo[fnz]; }
        }
    }

    std::vector<double> Divu(nc), Jr(nc), rt(nc);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], dtsv = dt / (dxi * dyj * dzk);
                const std::size_t c = ic(k, j, i, ny, nx);
                Divu[c] = dyj * dzk * (uxs[ifx(k, j, i + 1, ny, nx)] - uxs[ifx(k, j, i, ny, nx)])
                        + dxi * dzk * (uys[ify(k, j + 1, i, ny, nx)] - uys[ify(k, j, i, ny, nx)])
                        + dxi * dyj * (uzs[ifz(k + 1, j, i, ny, nx)] - uzs[ifz(k, j, i, ny, nx)]);
                Jr[c] = std::max(1.0 + dtsv * Divu[c], 0.1);
                rt[c] = ro[c] / Jr[c];
            }
        }
    }

    std::vector<double> Jvx(nfx), rfxt(nfx), Pifx(nfx), Jvy(nfy), rfyt(nfy), Pify(nfy), Jvz(nfz), rfzt(nfz), Pifz(nfz);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t cL = ic(k, j, i - 1, ny, nx), cR = ic(k, j, i, ny, nx), f = ifx(k, j, i, ny, nx);
                Jvx[f] = std::max(1.0 + (dt / (dxf[i] * dyj * dzk)) * 0.5 * (Divu[cL] + Divu[cR]), 0.1);
                rfxt[f] = rfxo[f] / Jvx[f];
                const double ph = (ro[cR] * dx[i]) / (ro[cL] * dx[i - 1] + ro[cR] * dx[i]);
                Pifx[f] = ph * Pit[cL] + (1.0 - ph) * Pit[cR];
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx), c0 = ic(k, j, 0, ny, nx), cL = ic(k, j, nx - 1, ny, nx);
            if (periodic) {
                Jvx[f0] = std::max(1.0 + (dt / (dxf[0] * dyj * dzk)) * 0.5 * (Divu[cL] + Divu[c0]), 0.1);
                rfxt[f0] = rfxo[f0] / Jvx[f0];
                const double ph = (ro[c0] * dx[0]) / (ro[cL] * dx[nx - 1] + ro[c0] * dx[0]);
                Pifx[f0] = ph * Pit[cL] + (1.0 - ph) * Pit[c0];
                Jvx[fnx] = Jvx[f0]; rfxt[fnx] = rfxt[f0]; Pifx[fnx] = Pifx[f0];
            } else {
                Jvx[f0] = std::max(1.0 + (dt / (dx[0] * dyj * dzk)) * Divu[c0], 0.1); rfxt[f0] = rfxo[f0] / Jvx[f0]; Pifx[f0] = Pit[c0];
                Jvx[fnx] = std::max(1.0 + (dt / (dx[nx - 1] * dyj * dzk)) * Divu[cL], 0.1); rfxt[fnx] = rfxo[fnx] / Jvx[fnx]; Pifx[fnx] = Pit[cL];
            }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i];
                const std::size_t cB = ic(k, j - 1, i, ny, nx), cT = ic(k, j, i, ny, nx), f = ify(k, j, i, ny, nx);
                Jvy[f] = std::max(1.0 + (dt / (dxi * dyf[j] * dzk)) * 0.5 * (Divu[cB] + Divu[cT]), 0.1);
                rfyt[f] = rfyo[f] / Jvy[f];
                const double ph = (ro[cT] * dy[j]) / (ro[cB] * dy[j - 1] + ro[cT] * dy[j]);
                Pify[f] = ph * Pit[cB] + (1.0 - ph) * Pit[cT];
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx), c0 = ic(k, 0, i, ny, nx), cT = ic(k, ny - 1, i, ny, nx);
            if (periodic) {
                Jvy[f0] = std::max(1.0 + (dt / (dxi * dyf[0] * dzk)) * 0.5 * (Divu[cT] + Divu[c0]), 0.1);
                rfyt[f0] = rfyo[f0] / Jvy[f0];
                const double ph = (ro[c0] * dy[0]) / (ro[cT] * dy[ny - 1] + ro[c0] * dy[0]);
                Pify[f0] = ph * Pit[cT] + (1.0 - ph) * Pit[c0];
                Jvy[fny] = Jvy[f0]; rfyt[fny] = rfyt[f0]; Pify[fny] = Pify[f0];
            } else {
                Jvy[f0] = std::max(1.0 + (dt / (dxi * dy[0] * dzk)) * Divu[c0], 0.1); rfyt[f0] = rfyo[f0] / Jvy[f0]; Pify[f0] = Pit[c0];
                Jvy[fny] = std::max(1.0 + (dt / (dxi * dy[ny - 1] * dzk)) * Divu[cT], 0.1); rfyt[fny] = rfyo[fny] / Jvy[fny]; Pify[fny] = Pit[cT];
            }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i];
                const std::size_t cD = ic(k - 1, j, i, ny, nx), cU = ic(k, j, i, ny, nx), f = ifz(k, j, i, ny, nx);
                Jvz[f] = std::max(1.0 + (dt / (dxi * dyj * dzf[k])) * 0.5 * (Divu[cD] + Divu[cU]), 0.1);
                rfzt[f] = rfzo[f] / Jvz[f];
                const double ph = (ro[cU] * dz[k]) / (ro[cD] * dz[k - 1] + ro[cU] * dz[k]);
                Pifz[f] = ph * Pit[cD] + (1.0 - ph) * Pit[cU];
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx), c0 = ic(0, j, i, ny, nx), cU = ic(nz - 1, j, i, ny, nx);
            if (periodic) {
                Jvz[f0] = std::max(1.0 + (dt / (dxi * dyj * dzf[0])) * 0.5 * (Divu[cU] + Divu[c0]), 0.1);
                rfzt[f0] = rfzo[f0] / Jvz[f0];
                const double ph = (ro[c0] * dz[0]) / (ro[cU] * dz[nz - 1] + ro[c0] * dz[0]);
                Pifz[f0] = ph * Pit[cU] + (1.0 - ph) * Pit[c0];
                Jvz[fnz] = Jvz[f0]; rfzt[fnz] = rfzt[f0]; Pifz[fnz] = Pifz[f0];
            } else {
                Jvz[f0] = std::max(1.0 + (dt / (dxi * dyj * dz[0])) * Divu[c0], 0.1); rfzt[f0] = rfzo[f0] / Jvz[f0]; Pifz[f0] = Pit[c0];
                Jvz[fnz] = std::max(1.0 + (dt / (dxi * dyj * dz[nz - 1])) * Divu[cU], 0.1); rfzt[fnz] = rfzo[fnz] / Jvz[fnz]; Pifz[fnz] = Pit[cU];
            }
        }
    }

    std::vector<double> Fmx(nfx), Fmy(nfy), Fmz(nfz);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t f = ifx(k, j, i, ny, nx);
                Fmx[f] = dyj * dzk * uxs[f] * ((uxs[f] > 0.0) ? rt[ic(k, j, i - 1, ny, nx)] : rt[ic(k, j, i, ny, nx)]);
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx);
            if (periodic) { Fmx[f0] = dyj * dzk * uxs[f0] * ((uxs[f0] > 0.0) ? rt[ic(k, j, nx - 1, ny, nx)] : rt[ic(k, j, 0, ny, nx)]); Fmx[fnx] = Fmx[f0]; }
            else { Fmx[f0] = dyj * dzk * uxs[f0] * rt[ic(k, j, 0, ny, nx)]; Fmx[fnx] = dyj * dzk * uxs[fnx] * rt[ic(k, j, nx - 1, ny, nx)]; }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t f = ify(k, j, i, ny, nx);
                Fmy[f] = dx[i] * dzk * uys[f] * ((uys[f] > 0.0) ? rt[ic(k, j - 1, i, ny, nx)] : rt[ic(k, j, i, ny, nx)]);
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx);
            if (periodic) { Fmy[f0] = dxi * dzk * uys[f0] * ((uys[f0] > 0.0) ? rt[ic(k, ny - 1, i, ny, nx)] : rt[ic(k, 0, i, ny, nx)]); Fmy[fny] = Fmy[f0]; }
            else { Fmy[f0] = dxi * dzk * uys[f0] * rt[ic(k, 0, i, ny, nx)]; Fmy[fny] = dxi * dzk * uys[fny] * rt[ic(k, ny - 1, i, ny, nx)]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t f = ifz(k, j, i, ny, nx);
                Fmz[f] = dx[i] * dyj * uzs[f] * ((uzs[f] > 0.0) ? rt[ic(k - 1, j, i, ny, nx)] : rt[ic(k, j, i, ny, nx)]);
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx);
            if (periodic) { Fmz[f0] = dxi * dyj * uzs[f0] * ((uzs[f0] > 0.0) ? rt[ic(nz - 1, j, i, ny, nx)] : rt[ic(0, j, i, ny, nx)]); Fmz[fnz] = Fmz[f0]; }
            else { Fmz[f0] = dxi * dyj * uzs[f0] * rt[ic(0, j, i, ny, nx)]; Fmz[fnz] = dxi * dyj * uzs[fnz] * rt[ic(nz - 1, j, i, ny, nx)]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t c = ic(k, j, i, ny, nx);
                const double bm = -(Fmx[ifx(k, j, i + 1, ny, nx)] - Fmx[ifx(k, j, i, ny, nx)])
                                  - (Fmy[ify(k, j + 1, i, ny, nx)] - Fmy[ify(k, j, i, ny, nx)])
                                  - (Fmz[ifz(k + 1, j, i, ny, nx)] - Fmz[ifz(k, j, i, ny, nx)]);
                rho[c] = std::max(rt[c] * Jr[c] + bm * (dt / (dx[i] * dyj * dzk)), 1e-4);
            }
        }
    }

    const std::size_t isx = periodic ? 0 : 1;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = (k + 1 < nz) ? k + 1 : 0;
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
            for (std::size_t i = isx; i < nx; ++i) {
                const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = i, f = ifx(k, j, i, ny, nx);
                const double fL = 0.5 * (Fmx[ifx(k, j, iL, ny, nx)] + Fmx[f]), fR = 0.5 * (Fmx[f] + Fmx[ifx(k, j, iR + 1, ny, nx)]);
                const double uC = uxs[f];
                double bv = -(fR * ((fR > 0.0) ? uC : uxs[ifx(k, j, iR + 1, ny, nx)]) - fL * ((fL > 0.0) ? uxs[ifx(k, j, iL, ny, nx)] : uC));
                if (periodic || j > 0) { const double fB = 0.5 * (Fmy[ify(k, j, iL, ny, nx)] + Fmy[ify(k, j, iR, ny, nx)]); bv += fB * ((fB > 0.0) ? uxs[ifx(k, jB, i, ny, nx)] : uC); }
                if (periodic || j + 1 < ny) { const double fT = 0.5 * (Fmy[ify(k, j + 1, iL, ny, nx)] + Fmy[ify(k, j + 1, iR, ny, nx)]); bv -= fT * ((fT > 0.0) ? uC : uxs[ifx(k, jT, i, ny, nx)]); }
                if (periodic || k > 0) { const double fD = 0.5 * (Fmz[ifz(k, j, iL, ny, nx)] + Fmz[ifz(k, j, iR, ny, nx)]); bv += fD * ((fD > 0.0) ? uxs[ifx(kD, j, i, ny, nx)] : uC); }
                if (periodic || k + 1 < nz) { const double fU = 0.5 * (Fmz[ifz(k + 1, j, iL, ny, nx)] + Fmz[ifz(k + 1, j, iR, ny, nx)]); bv -= fU * ((fU > 0.0) ? uC : uxs[ifx(kU, j, i, ny, nx)]); }
                const double rfn = std::max((dx[iL] * rho[ic(k, j, iL, ny, nx)] + dx[iR] * rho[ic(k, j, iR, ny, nx)]) / (2.0 * dxf[i]), 1e-8);
                ux[f] = (rfxt[f] * uC * Jvx[f] + bv * (dt / (dxf[i] * dyj * dzk))) / rfn;
            }
            if (periodic) ux[ifx(k, j, nx, ny, nx)] = ux[ifx(k, j, 0, ny, nx)];
            else { ux[ifx(k, j, 0, ny, nx)] = uxs[ifx(k, j, 0, ny, nx)]; ux[ifx(k, j, nx, ny, nx)] = uxs[ifx(k, j, nx, ny, nx)]; }
        }
    }
    const std::size_t jsy = periodic ? 0 : 1;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = (k + 1 < nz) ? k + 1 : 0;
        for (std::size_t j = jsy; j < ny; ++j) {
            const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = j;
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, f = ify(k, j, i, ny, nx);
                const double fB = 0.5 * (Fmy[ify(k, jB, i, ny, nx)] + Fmy[f]), fT = 0.5 * (Fmy[f] + Fmy[ify(k, jT + 1, i, ny, nx)]);
                const double vC = uys[f];
                double bv = -(fT * ((fT > 0.0) ? vC : uys[ify(k, jT + 1, i, ny, nx)]) - fB * ((fB > 0.0) ? uys[ify(k, jB, i, ny, nx)] : vC));
                if (periodic || i > 0) { const double fL = 0.5 * (Fmx[ifx(k, jB, i, ny, nx)] + Fmx[ifx(k, jT, i, ny, nx)]); bv += fL * ((fL > 0.0) ? uys[ify(k, j, iL, ny, nx)] : vC); }
                if (periodic || i + 1 < nx) { const double fR = 0.5 * (Fmx[ifx(k, jB, i + 1, ny, nx)] + Fmx[ifx(k, jT, i + 1, ny, nx)]); bv -= fR * ((fR > 0.0) ? vC : uys[ify(k, j, iR, ny, nx)]); }
                if (periodic || k > 0) { const double fD = 0.5 * (Fmz[ifz(k, jB, i, ny, nx)] + Fmz[ifz(k, jT, i, ny, nx)]); bv += fD * ((fD > 0.0) ? uys[ify(kD, j, i, ny, nx)] : vC); }
                if (periodic || k + 1 < nz) { const double fU = 0.5 * (Fmz[ifz(k + 1, jB, i, ny, nx)] + Fmz[ifz(k + 1, jT, i, ny, nx)]); bv -= fU * ((fU > 0.0) ? vC : uys[ify(kU, j, i, ny, nx)]); }
                const double rfn = std::max((dy[jB] * rho[ic(k, jB, i, ny, nx)] + dy[jT] * rho[ic(k, jT, i, ny, nx)]) / (2.0 * dyf[j]), 1e-8);
                uy[f] = (rfyt[f] * vC * Jvy[f] + bv * (dt / (dx[i] * dyf[j] * dzk))) / rfn;
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            if (periodic) uy[ify(k, ny, i, ny, nx)] = uy[ify(k, 0, i, ny, nx)];
            else { uy[ify(k, 0, i, ny, nx)] = uys[ify(k, 0, i, ny, nx)]; uy[ify(k, ny, i, ny, nx)] = uys[ify(k, ny, i, ny, nx)]; }
        }
    }
    const std::size_t ksz = periodic ? 0 : 1;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = ksz; k < nz; ++k) {
        const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = k;
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, f = ifz(k, j, i, ny, nx);
                const double fD = 0.5 * (Fmz[ifz(kD, j, i, ny, nx)] + Fmz[f]), fU = 0.5 * (Fmz[f] + Fmz[ifz(kU + 1, j, i, ny, nx)]);
                const double wC = uzs[f];
                double bv = -(fU * ((fU > 0.0) ? wC : uzs[ifz(kU + 1, j, i, ny, nx)]) - fD * ((fD > 0.0) ? uzs[ifz(kD, j, i, ny, nx)] : wC));
                if (periodic || i > 0) { const double fL = 0.5 * (Fmx[ifx(kD, j, i, ny, nx)] + Fmx[ifx(kU, j, i, ny, nx)]); bv += fL * ((fL > 0.0) ? uzs[ifz(k, j, iL, ny, nx)] : wC); }
                if (periodic || i + 1 < nx) { const double fR = 0.5 * (Fmx[ifx(kD, j, i + 1, ny, nx)] + Fmx[ifx(kU, j, i + 1, ny, nx)]); bv -= fR * ((fR > 0.0) ? wC : uzs[ifz(k, j, iR, ny, nx)]); }
                if (periodic || j > 0) { const double fB = 0.5 * (Fmy[ify(kD, j, i, ny, nx)] + Fmy[ify(kU, j, i, ny, nx)]); bv += fB * ((fB > 0.0) ? uzs[ifz(k, jB, i, ny, nx)] : wC); }
                if (periodic || j + 1 < ny) { const double fT = 0.5 * (Fmy[ify(kD, j + 1, i, ny, nx)] + Fmy[ify(kU, j + 1, i, ny, nx)]); bv -= fT * ((fT > 0.0) ? wC : uzs[ifz(k, jT, i, ny, nx)]); }
                const double rfn = std::max((dz[kD] * rho[ic(kD, j, i, ny, nx)] + dz[kU] * rho[ic(kU, j, i, ny, nx)]) / (2.0 * dzf[k]), 1e-8);
                uz[f] = (rfzt[f] * wC * Jvz[f] + bv * (dt / (dx[i] * dyj * dzf[k]))) / rfn;
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            if (periodic) uz[ifz(nz, j, i, ny, nx)] = uz[ifz(0, j, i, ny, nx)];
            else { uz[ifz(0, j, i, ny, nx)] = uzs[ifz(0, j, i, ny, nx)]; uz[ifz(nz, j, i, ny, nx)] = uzs[ifz(nz, j, i, ny, nx)]; }
        }
    }

    std::vector<double> ret(nc), Fex(nfx), Fey(nfy), Fez(nfz);
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], dtsv = dt / (dxi * dyj * dzk);
                const std::size_t c = ic(k, j, i, ny, nx);
                const double w = dyj * dzk * (Pifx[ifx(k, j, i + 1, ny, nx)] * uxs[ifx(k, j, i + 1, ny, nx)] - Pifx[ifx(k, j, i, ny, nx)] * uxs[ifx(k, j, i, ny, nx)])
                               + dxi * dzk * (Pify[ify(k, j + 1, i, ny, nx)] * uys[ify(k, j + 1, i, ny, nx)] - Pify[ify(k, j, i, ny, nx)] * uys[ify(k, j, i, ny, nx)])
                               + dxi * dyj * (Pifz[ifz(k + 1, j, i, ny, nx)] * uzs[ifz(k + 1, j, i, ny, nx)] - Pifz[ifz(k, j, i, ny, nx)] * uzs[ifz(k, j, i, ny, nx)]);
                ret[c] = rt[c] * ((ro[c] * eto[c] - w * dtsv) / ro[c]);
            }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t f = ifx(k, j, i, ny, nx);
                Fex[f] = dyj * dzk * uxs[f] * ((uxs[f] > 0.0) ? ret[ic(k, j, i - 1, ny, nx)] : ret[ic(k, j, i, ny, nx)]);
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx);
            if (periodic) { Fex[f0] = dyj * dzk * uxs[f0] * ((uxs[f0] > 0.0) ? ret[ic(k, j, nx - 1, ny, nx)] : ret[ic(k, j, 0, ny, nx)]); Fex[fnx] = Fex[f0]; }
            else { Fex[f0] = dyj * dzk * uxs[f0] * ret[ic(k, j, 0, ny, nx)]; Fex[fnx] = dyj * dzk * uxs[fnx] * ret[ic(k, j, nx - 1, ny, nx)]; }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t f = ify(k, j, i, ny, nx);
                Fey[f] = dx[i] * dzk * uys[f] * ((uys[f] > 0.0) ? ret[ic(k, j - 1, i, ny, nx)] : ret[ic(k, j, i, ny, nx)]);
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx);
            if (periodic) { Fey[f0] = dxi * dzk * uys[f0] * ((uys[f0] > 0.0) ? ret[ic(k, ny - 1, i, ny, nx)] : ret[ic(k, 0, i, ny, nx)]); Fey[fny] = Fey[f0]; }
            else { Fey[f0] = dxi * dzk * uys[f0] * ret[ic(k, 0, i, ny, nx)]; Fey[fny] = dxi * dzk * uys[fny] * ret[ic(k, ny - 1, i, ny, nx)]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t f = ifz(k, j, i, ny, nx);
                Fez[f] = dx[i] * dyj * uzs[f] * ((uzs[f] > 0.0) ? ret[ic(k - 1, j, i, ny, nx)] : ret[ic(k, j, i, ny, nx)]);
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i], f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx);
            if (periodic) { Fez[f0] = dxi * dyj * uzs[f0] * ((uzs[f0] > 0.0) ? ret[ic(nz - 1, j, i, ny, nx)] : ret[ic(0, j, i, ny, nx)]); Fez[fnz] = Fez[f0]; }
            else { Fez[f0] = dxi * dyj * uzs[f0] * ret[ic(0, j, i, ny, nx)]; Fez[fnz] = dxi * dyj * uzs[fnz] * ret[ic(nz - 1, j, i, ny, nx)]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dtsv = dt / (dx[i] * dyj * dzk);
                const std::size_t c = ic(k, j, i, ny, nx);
                const double be = -(Fex[ifx(k, j, i + 1, ny, nx)] - Fex[ifx(k, j, i, ny, nx)])
                                  - (Fey[ify(k, j + 1, i, ny, nx)] - Fey[ify(k, j, i, ny, nx)])
                                  - (Fez[ifz(k + 1, j, i, ny, nx)] - Fez[ifz(k, j, i, ny, nx)]);
                const double eu = (ret[c] * Jr[c] + be * dtsv) / rho[c];
                const double uL = ux[ifx(k, j, i, ny, nx)], uR = ux[ifx(k, j, i + 1, ny, nx)];
                const double vB = uy[ify(k, j, i, ny, nx)], vT = uy[ify(k, j + 1, i, ny, nx)];
                const double wD = uz[ifz(k, j, i, ny, nx)], wU = uz[ifz(k + 1, j, i, ny, nx)];
                e[c] = std::max(eu - 0.25 * (uL * uL + uR * uR + vB * vB + vT * vT + wD * wD + wU * wU), 1e-14);
            }
        }
    }
}

std::size_t run_euler_imex_3d(
    double* rho, double* e, double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double t_end, double gamma, double cfl, bool periodic
) {
    double t = 0.0;
    std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 50000) throw std::runtime_error("IMEX 3D solver exceeded max_steps.");
        double dt = compute_dt_imex_3d(rho, e, ux, uy, uz, dx, dy, dz, nx, ny, nz, gamma, cfl);
        if (!(dt > 1e-12)) throw std::runtime_error("IMEX 3D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        step_euler_imex_3d(rho, e, ux, uy, uz, dx, dy, dz, nx, ny, nz, dt, gamma, periodic);
        t += dt; ++n_steps;
    }
    return n_steps;
}

} // namespace slp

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

namespace {
struct Imex3DWorkspace {
    std::vector<double> dxf, dyf, dzf, ro, eo, Pi, a_cell, asq, uxo, uyo, uzo;
    std::vector<double> rfxo, afx, rfyo, afy, rfzo, afz, diag, cxL, cxR, cyB, cyT, czD, czU, rhs;
    std::vector<double> Pit, r_cg, z_cg, p_cg, Ap, uxt, ux_star, uyt, uy_star, uzt, uz_star;
    std::vector<double> Divu, rt, et, rfxt, rfyt, rfzt, Fmx, Fmy, Fmz, rho_new;
    std::vector<double> S_kin_xL, S_kin_xR, S_kin_yB, S_kin_yT, S_kin_zD, S_kin_zU, rhoe_int_t, Fex, Fey, Fez;

    void prepare(std::size_t nx, std::size_t ny, std::size_t nz) {
        const std::size_t nc = nz * ny * nx, nfx = nz * ny * (nx + 1), nfy = nz * (ny + 1) * nx, nfz = (nz + 1) * ny * nx;
        dxf.resize(nx + 1); dyf.resize(ny + 1); dzf.resize(nz + 1);
        for (auto* v : {&ro, &eo, &Pi, &a_cell, &asq, &diag, &rhs, &Pit, &r_cg, &z_cg, &p_cg, &Ap, &Divu, &rt, &et, &rho_new, &rhoe_int_t}) v->resize(nc);
        cxL.assign(nc, 0.0); cxR.assign(nc, 0.0); cyB.assign(nc, 0.0); cyT.assign(nc, 0.0); czD.assign(nc, 0.0); czU.assign(nc, 0.0);
        for (auto* v : {&uxo, &rfxo, &afx, &uxt, &ux_star, &rfxt, &Fmx, &Fex}) v->resize(nfx);
        for (auto* v : {&uyo, &rfyo, &afy, &uyt, &uy_star, &rfyt, &Fmy, &Fey}) v->resize(nfy);
        for (auto* v : {&uzo, &rfzo, &afz, &uzt, &uz_star, &rfzt, &Fmz, &Fez}) v->resize(nfz);
        S_kin_xL.assign(nfx, 0.0); S_kin_xR.assign(nfx, 0.0);
        S_kin_yB.assign(nfy, 0.0); S_kin_yT.assign(nfy, 0.0);
        S_kin_zD.assign(nfz, 0.0); S_kin_zU.assign(nfz, 0.0);
    }
};
} // namespace

void step_euler_imex_3d(
    double* rho, double* e,
    double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double dt, double gamma, bool periodic,
    double* max_cfl_ratio
) {
    const double gm1 = gamma - 1.0, whitham = 1.05;
    const std::size_t nc = nz * ny * nx, nfx = nz * ny * (nx + 1), nfy = nz * (ny + 1) * nx, nfz = (nz + 1) * ny * nx;
    static thread_local Imex3DWorkspace ws; ws.prepare(nx, ny, nz);
    auto& dxf = ws.dxf; auto& dyf = ws.dyf; auto& dzf = ws.dzf;
    for (std::size_t i = 1; i < nx; ++i) dxf[i] = 0.5 * (dx[i - 1] + dx[i]);
    dxf[0] = periodic ? 0.5 * (dx[nx - 1] + dx[0]) : 0.5 * dx[0]; dxf[nx] = periodic ? dxf[0] : 0.5 * dx[nx - 1];
    for (std::size_t j = 1; j < ny; ++j) dyf[j] = 0.5 * (dy[j - 1] + dy[j]);
    dyf[0] = periodic ? 0.5 * (dy[ny - 1] + dy[0]) : 0.5 * dy[0]; dyf[ny] = periodic ? dyf[0] : 0.5 * dy[ny - 1];
    for (std::size_t k = 1; k < nz; ++k) dzf[k] = 0.5 * (dz[k - 1] + dz[k]);
    dzf[0] = periodic ? 0.5 * (dz[nz - 1] + dz[0]) : 0.5 * dz[0]; dzf[nz] = periodic ? dzf[0] : 0.5 * dz[nz - 1];

    auto& ro = ws.ro; auto& eo = ws.eo; auto& Pi = ws.Pi; auto& a_cell = ws.a_cell; auto& asq = ws.asq;
    auto& uxo = ws.uxo; auto& uyo = ws.uyo; auto& uzo = ws.uzo;
    std::copy(ux, ux + nfx, uxo.begin()); std::copy(uy, uy + nfy, uyo.begin()); std::copy(uz, uz + nfz, uzo.begin());
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t c = ic(k, j, i, ny, nx);
                const double r = std::max(rho[c], 1e-8), ei = std::max(e[c], 1e-14);
                const double p = std::max(gm1 * r * ei, 1e-14), cs = std::sqrt(gamma * p / r);
                const double ak = whitham * r * cs;
                ro[c] = r; eo[c] = ei; Pi[c] = p; a_cell[c] = ak; asq[c] = ak * ak;
            }
        }
    }
    auto& rfxo = ws.rfxo; auto& afx = ws.afx; auto& rfyo = ws.rfyo; auto& afy = ws.afy; auto& rfzo = ws.rfzo; auto& afz = ws.afz;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t cL = ic(k, j, i - 1, ny, nx), cR = ic(k, j, i, ny, nx), f = ifx(k, j, i, ny, nx);
                rfxo[f] = (0.5 * dx[i - 1] * ro[cL] + 0.5 * dx[i] * ro[cR]) / dxf[i];
                afx[f]  = (0.5 * dx[i - 1] * a_cell[cL] + 0.5 * dx[i] * a_cell[cR]) / dxf[i];
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx), c0 = ic(k, j, 0, ny, nx), cL = ic(k, j, nx - 1, ny, nx);
            if (periodic) { rfxo[f0] = (0.5 * dx[nx - 1] * ro[cL] + 0.5 * dx[0] * ro[c0]) / dxf[0]; afx[f0] = (0.5 * dx[nx - 1] * a_cell[cL] + 0.5 * dx[0] * a_cell[c0]) / dxf[0]; rfxo[fnx] = rfxo[f0]; afx[fnx] = afx[f0]; }
            else { rfxo[f0] = ro[c0]; afx[f0] = a_cell[c0]; rfxo[fnx] = ro[cL]; afx[fnx] = a_cell[cL]; }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cB = ic(k, j - 1, i, ny, nx), cT = ic(k, j, i, ny, nx), f = ify(k, j, i, ny, nx);
                rfyo[f] = (0.5 * dy[j - 1] * ro[cB] + 0.5 * dy[j] * ro[cT]) / dyf[j];
                afy[f]  = (0.5 * dy[j - 1] * a_cell[cB] + 0.5 * dy[j] * a_cell[cT]) / dyf[j];
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx), c0 = ic(k, 0, i, ny, nx), cT = ic(k, ny - 1, i, ny, nx);
            if (periodic) { rfyo[f0] = (0.5 * dy[ny - 1] * ro[cT] + 0.5 * dy[0] * ro[c0]) / dyf[0]; afy[f0] = (0.5 * dy[ny - 1] * a_cell[cT] + 0.5 * dy[0] * a_cell[c0]) / dyf[0]; rfyo[fny] = rfyo[f0]; afy[fny] = afy[f0]; }
            else { rfyo[f0] = ro[c0]; afy[f0] = a_cell[c0]; rfyo[fny] = ro[cT]; afy[fny] = a_cell[cT]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cD = ic(k - 1, j, i, ny, nx), cU = ic(k, j, i, ny, nx), f = ifz(k, j, i, ny, nx);
                rfzo[f] = (0.5 * dz[k - 1] * ro[cD] + 0.5 * dz[k] * ro[cU]) / dzf[k];
                afz[f]  = (0.5 * dz[k - 1] * a_cell[cD] + 0.5 * dz[k] * a_cell[cU]) / dzf[k];
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx), c0 = ic(0, j, i, ny, nx), cU = ic(nz - 1, j, i, ny, nx);
            if (periodic) { rfzo[f0] = (0.5 * dz[nz - 1] * ro[cU] + 0.5 * dz[0] * ro[c0]) / dzf[0]; afz[f0] = (0.5 * dz[nz - 1] * a_cell[cU] + 0.5 * dz[0] * a_cell[c0]) / dzf[0]; rfzo[fnz] = rfzo[f0]; afz[fnz] = afz[f0]; }
            else { rfzo[f0] = ro[c0]; afz[f0] = a_cell[c0]; rfzo[fnz] = ro[cU]; afz[fnz] = a_cell[cU]; }
        }
    }
    auto& diag = ws.diag; auto& cxL = ws.cxL; auto& cxR = ws.cxR; auto& cyB = ws.cyB; auto& cyT = ws.cyT; auto& czD = ws.czD; auto& czU = ws.czU; auto& rhs = ws.rhs;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], vol = dxi * dyj * dzk; const std::size_t c = ic(k, j, i, ny, nx);
                const double wd = (vol * ro[c]) / asq[c];
                const std::size_t fL = ifx(k, j, i, ny, nx), fR = ifx(k, j, i + 1, ny, nx);
                const std::size_t fB = ify(k, j, i, ny, nx), fT = ify(k, j + 1, i, ny, nx);
                const std::size_t fD = ifz(k, j, i, ny, nx), fU = ifz(k + 1, j, i, ny, nx);
                const double gL = (!periodic && i == 0) ? 0.0 : dt * dyj * dzk * (0.5 / afx[fL] + dt / (dxf[i] * rfxo[fL]));
                const double gR = (!periodic && i + 1 == nx) ? 0.0 : dt * dyj * dzk * (0.5 / afx[fR] + dt / (dxf[i + 1] * rfxo[fR]));
                const double gB = (!periodic && j == 0) ? 0.0 : dt * dxi * dzk * (0.5 / afy[fB] + dt / (dyf[j] * rfyo[fB]));
                const double gT = (!periodic && j + 1 == ny) ? 0.0 : dt * dxi * dzk * (0.5 / afy[fT] + dt / (dyf[j + 1] * rfyo[fT]));
                const double gD = (!periodic && k == 0) ? 0.0 : dt * dxi * dyj * (0.5 / afz[fD] + dt / (dzf[k] * rfzo[fD]));
                const double gU = (!periodic && k + 1 == nz) ? 0.0 : dt * dxi * dyj * (0.5 / afz[fU] + dt / (dzf[k + 1] * rfzo[fU]));
                cxL[c] = gL; cxR[c] = gR; cyB[c] = gB; cyT[c] = gT; czD[c] = gD; czU[c] = gU;
                diag[c] = wd + gL + gR + gB + gT + gD + gU;
                rhs[c] = wd * Pi[c] - dt * (dyj * dzk * (uxo[fR] - uxo[fL]) + dxi * dzk * (uyo[fT] - uyo[fB]) + dxi * dyj * (uzo[fU] - uzo[fD]));
            }
        }
    }
    auto& Pit = ws.Pit; Pit = Pi; auto& r_cg = ws.r_cg; auto& z_cg = ws.z_cg; auto& p_cg = ws.p_cg; auto& Ap = ws.Ap;
    auto apply_A = [&](const std::vector<double>& xin, std::vector<double>& yout) {
        #pragma omp parallel for schedule(static) if(nz >= 8)
        for (std::size_t k = 0; k < nz; ++k) {
            const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = (k + 1 < nz) ? k + 1 : 0;
            for (std::size_t j = 0; j < ny; ++j) {
                const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
                for (std::size_t i = 0; i < nx; ++i) {
                    const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, c = ic(k, j, i, ny, nx);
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
    // Symmetric SOR (SSOR) preconditioner for 7-point 3D Helmholtz operator (omega = 1.2)
    auto apply_M_inv = [&](const std::vector<double>& r_in, std::vector<double>& z_out) {
        constexpr double omega = 1.2;
        std::fill(z_out.begin(), z_out.end(), 0.0);
        // Forward sweep (L + D/omega)
        for (std::size_t k = 0; k < nz; ++k) {
            for (std::size_t j = 0; j < ny; ++j) {
                for (std::size_t i = 0; i < nx; ++i) {
                    const std::size_t c = ic(k, j, i, ny, nx);
                    double s = r_in[c];
                    if (i > 0 && cxL[c] > 0.0) s += omega * cxL[c] * z_out[ic(k, j, i - 1, ny, nx)];
                    if (j > 0 && cyB[c] > 0.0) s += omega * cyB[c] * z_out[ic(k, j - 1, i, ny, nx)];
                    if (k > 0 && czD[c] > 0.0) s += omega * czD[c] * z_out[ic(k - 1, j, i, ny, nx)];
                    z_out[c] = s / diag[c];
                }
            }
        }
        for (std::size_t c = 0; c < nc; ++c) z_out[c] *= diag[c];
        // Backward sweep (U + D/omega)
        for (std::size_t kk = nz; kk > 0; --kk) {
            const std::size_t k = kk - 1;
            for (std::size_t jj = ny; jj > 0; --jj) {
                const std::size_t j = jj - 1;
                for (std::size_t ii = nx; ii > 0; --ii) {
                    const std::size_t i = ii - 1, c = ic(k, j, i, ny, nx);
                    double s = z_out[c];
                    if (i + 1 < nx && cxR[c] > 0.0) s += omega * cxR[c] * z_out[ic(k, j, i + 1, ny, nx)];
                    if (j + 1 < ny && cyT[c] > 0.0) s += omega * cyT[c] * z_out[ic(k, j + 1, i, ny, nx)];
                    if (k + 1 < nz && czU[c] > 0.0) s += omega * czU[c] * z_out[ic(k + 1, j, i, ny, nx)];
                    z_out[c] = s / diag[c];
                }
            }
        }
    };

    apply_A(Pit, Ap); double rz_old = 0.0, rhs_n2 = 0.0;
    for (std::size_t c = 0; c < nc; ++c) { r_cg[c] = rhs[c] - Ap[c]; rhs_n2 += rhs[c] * rhs[c]; }
    apply_M_inv(r_cg, z_cg);
    for (std::size_t c = 0; c < nc; ++c) { p_cg[c] = z_cg[c]; rz_old += r_cg[c] * z_cg[c]; }
    const double tol2 = 1e-26 * std::max(rhs_n2, 1.0);
    for (int it = 0; it < 1000; ++it) {
        if (rz_old <= tol2) break;
        apply_A(p_cg, Ap); double pAp = 0.0;
        #pragma omp parallel for reduction(+:pAp) schedule(static) if(nc >= 16384)
        for (std::size_t c = 0; c < nc; ++c) pAp += p_cg[c] * Ap[c];
        if (pAp <= 0.0) break;
        const double alpha = rz_old / pAp;
        #pragma omp parallel for schedule(static) if(nc >= 16384)
        for (std::size_t c = 0; c < nc; ++c) { Pit[c] += alpha * p_cg[c]; r_cg[c] -= alpha * Ap[c]; }
        apply_M_inv(r_cg, z_cg);
        double rz_new = 0.0;
        #pragma omp parallel for reduction(+:rz_new) schedule(static) if(nc >= 16384)
        for (std::size_t c = 0; c < nc; ++c) rz_new += r_cg[c] * z_cg[c];
        const double beta = rz_new / rz_old;
        #pragma omp parallel for schedule(static) if(nc >= 16384)
        for (std::size_t c = 0; c < nc; ++c) p_cg[c] = z_cg[c] + beta * p_cg[c];
        rz_old = rz_new;
    }
    auto& uxt = ws.uxt; auto& ux_star = ws.ux_star; auto& uyt = ws.uyt; auto& uy_star = ws.uy_star; auto& uzt = ws.uzt; auto& uz_star = ws.uz_star;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t cL = ic(k, j, i - 1, ny, nx), cR = ic(k, j, i, ny, nx), f = ifx(k, j, i, ny, nx);
                const double dPi = Pit[cR] - Pit[cL]; uxt[f] = uxo[f] - (dt / (dxf[i] * rfxo[f])) * dPi; ux_star[f] = uxt[f] - (0.5 / afx[f]) * dPi;
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx), c0 = ic(k, j, 0, ny, nx), cL = ic(k, j, nx - 1, ny, nx);
            if (periodic) { const double dPi0 = Pit[c0] - Pit[cL]; uxt[f0] = uxo[f0] - (dt / (dxf[0] * rfxo[f0])) * dPi0; ux_star[f0] = uxt[f0] - (0.5 / afx[f0]) * dPi0; uxt[fnx] = uxt[f0]; ux_star[fnx] = ux_star[f0]; }
            else { uxt[f0] = uxo[f0]; ux_star[f0] = uxo[f0]; uxt[fnx] = uxo[fnx]; ux_star[fnx] = uxo[fnx]; }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cB = ic(k, j - 1, i, ny, nx), cT = ic(k, j, i, ny, nx), f = ify(k, j, i, ny, nx);
                const double dPi = Pit[cT] - Pit[cB]; uyt[f] = uyo[f] - (dt / (dyf[j] * rfyo[f])) * dPi; uy_star[f] = uyt[f] - (0.5 / afy[f]) * dPi;
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx), c0 = ic(k, 0, i, ny, nx), cT = ic(k, ny - 1, i, ny, nx);
            if (periodic) { const double dPi0 = Pit[c0] - Pit[cT]; uyt[f0] = uyo[f0] - (dt / (dyf[0] * rfyo[f0])) * dPi0; uy_star[f0] = uyt[f0] - (0.5 / afy[f0]) * dPi0; uyt[fny] = uyt[f0]; uy_star[fny] = uy_star[f0]; }
            else { uyt[f0] = uyo[f0]; uy_star[f0] = uyo[f0]; uyt[fny] = uyo[fny]; uy_star[fny] = uyo[fny]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cD = ic(k - 1, j, i, ny, nx), cU = ic(k, j, i, ny, nx), f = ifz(k, j, i, ny, nx);
                const double dPi = Pit[cU] - Pit[cD]; uzt[f] = uzo[f] - (dt / (dzf[k] * rfzo[f])) * dPi; uz_star[f] = uzt[f] - (0.5 / afz[f]) * dPi;
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx), c0 = ic(0, j, i, ny, nx), cU = ic(nz - 1, j, i, ny, nx);
            if (periodic) { const double dPi0 = Pit[c0] - Pit[cU]; uzt[f0] = uzo[f0] - (dt / (dzf[0] * rfzo[f0])) * dPi0; uz_star[f0] = uzt[f0] - (0.5 / afz[f0]) * dPi0; uzt[fnz] = uzt[f0]; uz_star[fnz] = uz_star[f0]; }
            else { uzt[f0] = uzo[f0]; uz_star[f0] = uzo[f0]; uzt[fnz] = uzo[fnz]; uz_star[fnz] = uzo[fnz]; }
        }
    }
    auto& Divu = ws.Divu; auto& rt = ws.rt; auto& et = ws.et;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], vol = dxi * dyj * dzk, dK = 0.5 * vol; const std::size_t c = ic(k, j, i, ny, nx);
                const std::size_t fL = ifx(k, j, i, ny, nx), fR = ifx(k, j, i + 1, ny, nx);
                const std::size_t fB = ify(k, j, i, ny, nx), fT = ify(k, j + 1, i, ny, nx);
                const std::size_t fD = ifz(k, j, i, ny, nx), fU = ifz(k + 1, j, i, ny, nx);
                const double div_u = (dyj * dzk * (ux_star[fR] - ux_star[fL]) + dxi * dzk * (uy_star[fT] - uy_star[fB]) + dxi * dyj * (uz_star[fU] - uz_star[fD])) / vol;
                Divu[c] = div_u; rt[c] = ro[c] / std::max(1.0 + dt * div_u, 1e-8);
                double S_tild = 0.0;
                if (periodic || i > 0) { const double du = uxt[fL] - uxo[fL], dPi = Pit[ic(k, j, (i > 0) ? i - 1 : nx - 1, ny, nx)] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * du * du + (dK / (dxf[i] * dyj * dzk)) * (0.5 / afx[fL]) * dyj * dzk * dPi * dPi; }
                if (periodic || i + 1 < nx) { const double du = uxt[fR] - uxo[fR], dPi = Pit[ic(k, j, (i + 1 < nx) ? i + 1 : 0, ny, nx)] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * du * du + (dK / (dxf[i + 1] * dyj * dzk)) * (0.5 / afx[fR]) * dyj * dzk * dPi * dPi; }
                if (periodic || j > 0) { const double dv = uyt[fB] - uyo[fB], dPi = Pit[ic(k, (j > 0) ? j - 1 : ny - 1, i, ny, nx)] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * dv * dv + (dK / (dxi * dyf[j] * dzk)) * (0.5 / afy[fB]) * dxi * dzk * dPi * dPi; }
                if (periodic || j + 1 < ny) { const double dv = uyt[fT] - uyo[fT], dPi = Pit[ic(k, (j + 1 < ny) ? j + 1 : 0, i, ny, nx)] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * dv * dv + (dK / (dxi * dyf[j + 1] * dzk)) * (0.5 / afy[fT]) * dxi * dzk * dPi * dPi; }
                if (periodic || k > 0) { const double dw = uzt[fD] - uzo[fD], dPi = Pit[ic((k > 0) ? k - 1 : nz - 1, j, i, ny, nx)] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * dw * dw + (dK / (dxi * dyj * dzf[k])) * (0.5 / afz[fD]) * dxi * dyj * dPi * dPi; }
                if (periodic || k + 1 < nz) { const double dw = uzt[fU] - uzo[fU], dPi = Pit[ic((k + 1 < nz) ? k + 1 : 0, j, i, ny, nx)] - Pit[c]; S_tild += (dK / dt) * 0.5 * ro[c] * dw * dw + (dK / (dxi * dyj * dzf[k + 1])) * (0.5 / afz[fU]) * dxi * dyj * dPi * dPi; }
                et[c] = eo[c] + (dt / (vol * ro[c])) * (S_tild - vol * Pit[c] * div_u);
            }
        }
    }
    auto& rfxt = ws.rfxt; auto& rfyt = ws.rfyt; auto& rfzt = ws.rfzt; auto& Fmx = ws.Fmx; auto& Fmy = ws.Fmy; auto& Fmz = ws.Fmz;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 1; i < nx; ++i) {
                const std::size_t cL = ic(k, j, i - 1, ny, nx), cR = ic(k, j, i, ny, nx), f = ifx(k, j, i, ny, nx);
                rfxt[f] = (0.5 * dx[i - 1] * rt[cL] + 0.5 * dx[i] * rt[cR]) / dxf[i];
                Fmx[f] = dyj * dzk * ux_star[f] * ((ux_star[f] > 0.0) ? rt[cL] : rt[cR]);
            }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx), c0 = ic(k, j, 0, ny, nx), cL = ic(k, j, nx - 1, ny, nx);
            if (periodic) { rfxt[f0] = (0.5 * dx[nx - 1] * rt[cL] + 0.5 * dx[0] * rt[c0]) / dxf[0]; Fmx[f0] = dyj * dzk * ux_star[f0] * ((ux_star[f0] > 0.0) ? rt[cL] : rt[c0]); rfxt[fnx] = rfxt[f0]; Fmx[fnx] = Fmx[f0]; }
            else { rfxt[f0] = rt[c0]; Fmx[f0] = dyj * dzk * ux_star[f0] * rt[c0]; rfxt[fnx] = rt[cL]; Fmx[fnx] = dyj * dzk * ux_star[fnx] * rt[cL]; }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cB = ic(k, j - 1, i, ny, nx), cT = ic(k, j, i, ny, nx), f = ify(k, j, i, ny, nx);
                rfyt[f] = (0.5 * dy[j - 1] * rt[cB] + 0.5 * dy[j] * rt[cT]) / dyf[j];
                Fmy[f] = dx[i] * dzk * uy_star[f] * ((uy_star[f] > 0.0) ? rt[cB] : rt[cT]);
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i]; const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx), c0 = ic(k, 0, i, ny, nx), cT = ic(k, ny - 1, i, ny, nx);
            if (periodic) { rfyt[f0] = (0.5 * dy[ny - 1] * rt[cT] + 0.5 * dy[0] * rt[c0]) / dyf[0]; Fmy[f0] = dxi * dzk * uy_star[f0] * ((uy_star[f0] > 0.0) ? rt[cT] : rt[c0]); rfyt[fny] = rfyt[f0]; Fmy[fny] = Fmy[f0]; }
            else { rfyt[f0] = rt[c0]; Fmy[f0] = dxi * dzk * uy_star[f0] * rt[c0]; rfyt[fny] = rt[cT]; Fmy[fny] = dxi * dzk * uy_star[fny] * rt[cT]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t cD = ic(k - 1, j, i, ny, nx), cU = ic(k, j, i, ny, nx), f = ifz(k, j, i, ny, nx);
                rfzt[f] = (0.5 * dz[k - 1] * rt[cD] + 0.5 * dz[k] * rt[cU]) / dzf[k];
                Fmz[f] = dx[i] * dyj * uz_star[f] * ((uz_star[f] > 0.0) ? rt[cD] : rt[cU]);
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i]; const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx), c0 = ic(0, j, i, ny, nx), cU = ic(nz - 1, j, i, ny, nx);
            if (periodic) { rfzt[f0] = (0.5 * dz[nz - 1] * rt[cU] + 0.5 * dz[0] * rt[c0]) / dzf[0]; Fmz[f0] = dxi * dyj * uz_star[f0] * ((uz_star[f0] > 0.0) ? rt[cU] : rt[c0]); rfzt[fnz] = rfzt[f0]; Fmz[fnz] = Fmz[f0]; }
            else { rfzt[f0] = rt[c0]; Fmz[f0] = dxi * dyj * uz_star[f0] * rt[c0]; rfzt[fnz] = rt[cU]; Fmz[fnz] = dxi * dyj * uz_star[fnz] * rt[cU]; }
        }
    }
    auto& rho_new = ws.rho_new;
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t c = ic(k, j, i, ny, nx);
                const double bm = -(Fmx[ifx(k, j, i + 1, ny, nx)] - Fmx[ifx(k, j, i, ny, nx)]) - (Fmy[ify(k, j + 1, i, ny, nx)] - Fmy[ify(k, j, i, ny, nx)]) - (Fmz[ifz(k + 1, j, i, ny, nx)] - Fmz[ifz(k, j, i, ny, nx)]);
                rho_new[c] = std::max(ro[c] + bm * (dt / (dx[i] * dyj * dzk)), 1e-12); rho[c] = rho_new[c];
            }
        }
    }
    auto& S_kin_xL = ws.S_kin_xL; auto& S_kin_xR = ws.S_kin_xR; auto& S_kin_yB = ws.S_kin_yB; auto& S_kin_yT = ws.S_kin_yT; auto& S_kin_zD = ws.S_kin_zD; auto& S_kin_zU = ws.S_kin_zU;
    double local_cfl_max = 0.0;
    const std::size_t isx = periodic ? 0 : 1;
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k]; const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = (k + 1 < nz) ? k + 1 : 0;
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j]; const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
            for (std::size_t i = isx; i < nx; ++i) {
                const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = i, iR_n = (i + 1 < nx) ? i + 1 : 0, f = ifx(k, j, i, ny, nx);
                const std::size_t cL = ic(k, j, iL, ny, nx), cR = ic(k, j, iR, ny, nx);
                const double dKL = 0.5 * dx[iL] * dyj * dzk, dKR = 0.5 * dx[iR] * dyj * dzk, dSig = dxf[i] * dyj * dzk;
                const double f_R = 0.5 * (Fmx[f] + Fmx[ifx(k, j, iR_n, ny, nx)]), f_L = -0.5 * (Fmx[ifx(k, j, iL, ny, nx)] + Fmx[f]);
                const double f_T = (periodic || j + 1 < ny) ? 0.5 * (Fmy[ify(k, j + 1, iL, ny, nx)] + Fmy[ify(k, j + 1, iR, ny, nx)]) : 0.0;
                const double f_B = (periodic || j > 0) ? -0.5 * (Fmy[ify(k, j, iL, ny, nx)] + Fmy[ify(k, j, iR, ny, nx)]) : 0.0;
                const double f_U = (periodic || k + 1 < nz) ? 0.5 * (Fmz[ifz(k + 1, j, iL, ny, nx)] + Fmz[ifz(k + 1, j, iR, ny, nx)]) : 0.0;
                const double f_D = (periodic || k > 0) ? -0.5 * (Fmz[ifz(k, j, iL, ny, nx)] + Fmz[ifz(k, j, iR, ny, nx)]) : 0.0;
                const double f_pos = std::max(f_R, 0.0) + std::max(f_L, 0.0) + std::max(f_T, 0.0) + std::max(f_B, 0.0) + std::max(f_U, 0.0) + std::max(f_D, 0.0);
                local_cfl_max = std::max(local_cfl_max, (dt * f_pos) / (dSig * rfxo[f]));
                const double uC = uxt[f], u_R = (f_R > 0.0) ? uC : uxt[ifx(k, j, iR_n, ny, nx)], u_L = (f_L > 0.0) ? uC : uxt[ifx(k, j, iL, ny, nx)];
                const double u_T = (f_T > 0.0) ? uC : uxt[ifx(k, jT, i, ny, nx)], u_B = (f_B > 0.0) ? uC : uxt[ifx(k, jB, i, ny, nx)];
                const double u_U = (f_U > 0.0) ? uC : uxt[ifx(kU, j, i, ny, nx)], u_D = (f_D > 0.0) ? uC : uxt[ifx(kD, j, i, ny, nx)];
                const double rfn = std::max((dKL * rho_new[cL] + dKR * rho_new[cR]) / dSig, 1e-12);
                const double u_new = (dSig * rfxt[f] * uC - dt * (f_R * u_R + f_L * u_L + f_T * u_T + f_B * u_B + f_U * u_U + f_D * u_D) + dt * uC * (dKL * rt[cL] * Divu[cL] + dKR * rt[cR] * Divu[cR])) / (dSig * rfn);
                ux[f] = u_new;
                const double du = u_new - uC, aL = dKL / dSig, aR = dKR / dSig;
                S_kin_xL[f] = (dKL / dt) * 0.5 * ro[cL] * du * du - 0.5 * f_L * (u_new - u_L) * (u_new - u_L) - 0.5 * aL * (f_T * (u_new - u_T) * (u_new - u_T) + f_B * (u_new - u_B) * (u_new - u_B) + f_U * (u_new - u_U) * (u_new - u_U) + f_D * (u_new - u_D) * (u_new - u_D));
                S_kin_xR[f] = (dKR / dt) * 0.5 * ro[cR] * du * du - 0.5 * f_R * (u_new - u_R) * (u_new - u_R) - 0.5 * aR * (f_T * (u_new - u_T) * (u_new - u_T) + f_B * (u_new - u_B) * (u_new - u_B) + f_U * (u_new - u_U) * (u_new - u_U) + f_D * (u_new - u_D) * (u_new - u_D));
            }
            if (periodic) { ux[ifx(k, j, nx, ny, nx)] = ux[ifx(k, j, 0, ny, nx)]; S_kin_xL[ifx(k, j, nx, ny, nx)] = S_kin_xL[ifx(k, j, 0, ny, nx)]; }
            else { ux[ifx(k, j, 0, ny, nx)] = uxt[ifx(k, j, 0, ny, nx)]; ux[ifx(k, j, nx, ny, nx)] = uxt[ifx(k, j, nx, ny, nx)]; }
        }
    }
    const std::size_t jsy = periodic ? 0 : 1;
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k]; const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = (k + 1 < nz) ? k + 1 : 0;
        for (std::size_t j = jsy; j < ny; ++j) {
            const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = j, jT_n = (j + 1 < ny) ? j + 1 : 0;
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i]; const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, f = ify(k, j, i, ny, nx);
                const std::size_t cB = ic(k, jB, i, ny, nx), cT = ic(k, jT, i, ny, nx);
                const double dKB = 0.5 * dxi * dy[jB] * dzk, dKT = 0.5 * dxi * dy[jT] * dzk, dSig = dxi * dyf[j] * dzk;
                const double f_T = 0.5 * (Fmy[f] + Fmy[ify(k, jT_n, i, ny, nx)]), f_B = -0.5 * (Fmy[ify(k, jB, i, ny, nx)] + Fmy[f]);
                const double f_R = (periodic || i + 1 < nx) ? 0.5 * (Fmx[ifx(k, jB, i + 1, ny, nx)] + Fmx[ifx(k, jT, i + 1, ny, nx)]) : 0.0;
                const double f_L = (periodic || i > 0) ? -0.5 * (Fmx[ifx(k, jB, i, ny, nx)] + Fmx[ifx(k, jT, i, ny, nx)]) : 0.0;
                const double f_U = (periodic || k + 1 < nz) ? 0.5 * (Fmz[ifz(k + 1, jB, i, ny, nx)] + Fmz[ifz(k + 1, jT, i, ny, nx)]) : 0.0;
                const double f_D = (periodic || k > 0) ? -0.5 * (Fmz[ifz(k, jB, i, ny, nx)] + Fmz[ifz(k, jT, i, ny, nx)]) : 0.0;
                const double f_pos = std::max(f_T, 0.0) + std::max(f_B, 0.0) + std::max(f_R, 0.0) + std::max(f_L, 0.0) + std::max(f_U, 0.0) + std::max(f_D, 0.0);
                local_cfl_max = std::max(local_cfl_max, (dt * f_pos) / (dSig * rfyo[f]));
                const double vC = uyt[f], v_T = (f_T > 0.0) ? vC : uyt[ify(k, jT_n, i, ny, nx)], v_B = (f_B > 0.0) ? vC : uyt[ify(k, jB, i, ny, nx)];
                const double v_R = (f_R > 0.0) ? vC : uyt[ify(k, j, iR, ny, nx)], v_L = (f_L > 0.0) ? vC : uyt[ify(k, j, iL, ny, nx)];
                const double v_U = (f_U > 0.0) ? vC : uyt[ify(kU, j, i, ny, nx)], v_D = (f_D > 0.0) ? vC : uyt[ify(kD, j, i, ny, nx)];
                const double rfn = std::max((dKB * rho_new[cB] + dKT * rho_new[cT]) / dSig, 1e-12);
                const double v_new = (dSig * rfyt[f] * vC - dt * (f_T * v_T + f_B * v_B + f_R * v_R + f_L * v_L + f_U * v_U + f_D * v_D) + dt * vC * (dKB * rt[cB] * Divu[cB] + dKT * rt[cT] * Divu[cT])) / (dSig * rfn);
                uy[f] = v_new;
                const double dv = v_new - vC, aB = dKB / dSig, aT = dKT / dSig;
                S_kin_yB[f] = (dKB / dt) * 0.5 * ro[cB] * dv * dv - 0.5 * f_B * (v_new - v_B) * (v_new - v_B) - 0.5 * aB * (f_R * (v_new - v_R) * (v_new - v_R) + f_L * (v_new - v_L) * (v_new - v_L) + f_U * (v_new - v_U) * (v_new - v_U) + f_D * (v_new - v_D) * (v_new - v_D));
                S_kin_yT[f] = (dKT / dt) * 0.5 * ro[cT] * dv * dv - 0.5 * f_T * (v_new - v_T) * (v_new - v_T) - 0.5 * aT * (f_R * (v_new - v_R) * (v_new - v_R) + f_L * (v_new - v_L) * (v_new - v_L) + f_U * (v_new - v_U) * (v_new - v_U) + f_D * (v_new - v_D) * (v_new - v_D));
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            if (periodic) { uy[ify(k, ny, i, ny, nx)] = uy[ify(k, 0, i, ny, nx)]; S_kin_yB[ify(k, ny, i, ny, nx)] = S_kin_yB[ify(k, 0, i, ny, nx)]; }
            else { uy[ify(k, 0, i, ny, nx)] = uyt[ify(k, 0, i, ny, nx)]; uy[ify(k, ny, i, ny, nx)] = uyt[ify(k, ny, i, ny, nx)]; }
        }
    }
    const std::size_t ksz = periodic ? 0 : 1;
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(nz >= 8)
    for (std::size_t k = ksz; k < nz; ++k) {
        const std::size_t kD = (k > 0) ? k - 1 : nz - 1, kU = k, kU_n = (k + 1 < nz) ? k + 1 : 0;
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j]; const std::size_t jB = (j > 0) ? j - 1 : ny - 1, jT = (j + 1 < ny) ? j + 1 : 0;
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i]; const std::size_t iL = (i > 0) ? i - 1 : nx - 1, iR = (i + 1 < nx) ? i + 1 : 0, f = ifz(k, j, i, ny, nx);
                const std::size_t cD = ic(kD, j, i, ny, nx), cU = ic(kU, j, i, ny, nx);
                const double dKD = 0.5 * dxi * dyj * dz[kD], dKU = 0.5 * dxi * dyj * dz[kU], dSig = dxi * dyj * dzf[k];
                const double f_U = 0.5 * (Fmz[f] + Fmz[ifz(kU_n, j, i, ny, nx)]), f_D = -0.5 * (Fmz[ifz(kD, j, i, ny, nx)] + Fmz[f]);
                const double f_R = (periodic || i + 1 < nx) ? 0.5 * (Fmx[ifx(kD, j, i + 1, ny, nx)] + Fmx[ifx(kU, j, i + 1, ny, nx)]) : 0.0;
                const double f_L = (periodic || i > 0) ? -0.5 * (Fmx[ifx(kD, j, i, ny, nx)] + Fmx[ifx(kU, j, i, ny, nx)]) : 0.0;
                const double f_T = (periodic || j + 1 < ny) ? 0.5 * (Fmy[ify(kD, j + 1, i, ny, nx)] + Fmy[ify(kU, j + 1, i, ny, nx)]) : 0.0;
                const double f_B = (periodic || j > 0) ? -0.5 * (Fmy[ify(kD, j, i, ny, nx)] + Fmy[ify(kU, j, i, ny, nx)]) : 0.0;
                const double f_pos = std::max(f_U, 0.0) + std::max(f_D, 0.0) + std::max(f_R, 0.0) + std::max(f_L, 0.0) + std::max(f_T, 0.0) + std::max(f_B, 0.0);
                local_cfl_max = std::max(local_cfl_max, (dt * f_pos) / (dSig * rfzo[f]));
                const double wC = uzt[f], w_U = (f_U > 0.0) ? wC : uzt[ifz(kU_n, j, i, ny, nx)], w_D = (f_D > 0.0) ? wC : uzt[ifz(kD, j, i, ny, nx)];
                const double w_R = (f_R > 0.0) ? wC : uzt[ifz(k, j, iR, ny, nx)], w_L = (f_L > 0.0) ? wC : uzt[ifz(k, j, iL, ny, nx)];
                const double w_T = (f_T > 0.0) ? wC : uzt[ifz(k, jT, i, ny, nx)], w_B = (f_B > 0.0) ? wC : uzt[ifz(k, jB, i, ny, nx)];
                const double rfn = std::max((dKD * rho_new[cD] + dKU * rho_new[cU]) / dSig, 1e-12);
                const double w_new = (dSig * rfzt[f] * wC - dt * (f_U * w_U + f_D * w_D + f_R * w_R + f_L * w_L + f_T * w_T + f_B * w_B) + dt * wC * (dKD * rt[cD] * Divu[cD] + dKU * rt[cU] * Divu[cU])) / (dSig * rfn);
                uz[f] = w_new;
                const double dw = w_new - wC, aD = dKD / dSig, aU = dKU / dSig;
                S_kin_zD[f] = (dKD / dt) * 0.5 * ro[cD] * dw * dw - 0.5 * f_D * (w_new - w_D) * (w_new - w_D) - 0.5 * aD * (f_R * (w_new - w_R) * (w_new - w_R) + f_L * (w_new - w_L) * (w_new - w_L) + f_T * (w_new - w_T) * (w_new - w_T) + f_B * (w_new - w_B) * (w_new - w_B));
                S_kin_zU[f] = (dKU / dt) * 0.5 * ro[cU] * dw * dw - 0.5 * f_U * (w_new - w_U) * (w_new - w_U) - 0.5 * aU * (f_R * (w_new - w_R) * (w_new - w_R) + f_L * (w_new - w_L) * (w_new - w_L) + f_T * (w_new - w_T) * (w_new - w_T) + f_B * (w_new - w_B) * (w_new - w_B));
            }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            if (periodic) { uz[ifz(nz, j, i, ny, nx)] = uz[ifz(0, j, i, ny, nx)]; S_kin_zD[ifz(nz, j, i, ny, nx)] = S_kin_zD[ifz(0, j, i, ny, nx)]; }
            else { uz[ifz(0, j, i, ny, nx)] = uzt[ifz(0, j, i, ny, nx)]; uz[ifz(nz, j, i, ny, nx)] = uzt[ifz(nz, j, i, ny, nx)]; }
        }
    }
    auto& rhoe_int_t = ws.rhoe_int_t; auto& Fex = ws.Fex; auto& Fey = ws.Fey; auto& Fez = ws.Fez;
    for (std::size_t c = 0; c < nc; ++c) rhoe_int_t[c] = rt[c] * et[c];
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 1; i < nx; ++i) { const std::size_t f = ifx(k, j, i, ny, nx); Fex[f] = dyj * dzk * ux_star[f] * ((ux_star[f] > 0.0) ? rhoe_int_t[ic(k, j, i - 1, ny, nx)] : rhoe_int_t[ic(k, j, i, ny, nx)]); }
            const std::size_t f0 = ifx(k, j, 0, ny, nx), fnx = ifx(k, j, nx, ny, nx);
            if (periodic) { Fex[f0] = dyj * dzk * ux_star[f0] * ((ux_star[f0] > 0.0) ? rhoe_int_t[ic(k, j, nx - 1, ny, nx)] : rhoe_int_t[ic(k, j, 0, ny, nx)]); Fex[fnx] = Fex[f0]; }
            else { Fex[f0] = dyj * dzk * ux_star[f0] * rhoe_int_t[ic(k, j, 0, ny, nx)]; Fex[fnx] = dyj * dzk * ux_star[fnx] * rhoe_int_t[ic(k, j, nx - 1, ny, nx)]; }
        }
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) { const std::size_t f = ify(k, j, i, ny, nx); Fey[f] = dx[i] * dzk * uy_star[f] * ((uy_star[f] > 0.0) ? rhoe_int_t[ic(k, j - 1, i, ny, nx)] : rhoe_int_t[ic(k, j, i, ny, nx)]); }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i]; const std::size_t f0 = ify(k, 0, i, ny, nx), fny = ify(k, ny, i, ny, nx);
            if (periodic) { Fey[f0] = dxi * dzk * uy_star[f0] * ((uy_star[f0] > 0.0) ? rhoe_int_t[ic(k, ny - 1, i, ny, nx)] : rhoe_int_t[ic(k, 0, i, ny, nx)]); Fey[fny] = Fey[f0]; }
            else { Fey[f0] = dxi * dzk * uy_star[f0] * rhoe_int_t[ic(k, 0, i, ny, nx)]; Fey[fny] = dxi * dzk * uy_star[fny] * rhoe_int_t[ic(k, ny - 1, i, ny, nx)]; }
        }
    }
    #pragma omp parallel for schedule(static) if(nz >= 8)
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) { const std::size_t f = ifz(k, j, i, ny, nx); Fez[f] = dx[i] * dyj * uz_star[f] * ((uz_star[f] > 0.0) ? rhoe_int_t[ic(k - 1, j, i, ny, nx)] : rhoe_int_t[ic(k, j, i, ny, nx)]); }
        }
    }
    for (std::size_t j = 0; j < ny; ++j) {
        const double dyj = dy[j];
        for (std::size_t i = 0; i < nx; ++i) {
            const double dxi = dx[i]; const std::size_t f0 = ifz(0, j, i, ny, nx), fnz = ifz(nz, j, i, ny, nx);
            if (periodic) { Fez[f0] = dxi * dyj * uz_star[f0] * ((uz_star[f0] > 0.0) ? rhoe_int_t[ic(nz - 1, j, i, ny, nx)] : rhoe_int_t[ic(0, j, i, ny, nx)]); Fez[fnz] = Fez[f0]; }
            else { Fez[f0] = dxi * dyj * uz_star[f0] * rhoe_int_t[ic(0, j, i, ny, nx)]; Fez[fnz] = dxi * dyj * uz_star[fnz] * rhoe_int_t[ic(nz - 1, j, i, ny, nx)]; }
        }
    }
    #pragma omp parallel for reduction(max:local_cfl_max) schedule(static) if(nz >= 8)
    for (std::size_t k = 0; k < nz; ++k) {
        const double dzk = dz[k];
        for (std::size_t j = 0; j < ny; ++j) {
            const double dyj = dy[j];
            for (std::size_t i = 0; i < nx; ++i) {
                const double dxi = dx[i], vol = dxi * dyj * dzk, dtsv = dt / vol; const std::size_t c = ic(k, j, i, ny, nx);
                const std::size_t fL = ifx(k, j, i, ny, nx), fR = ifx(k, j, i + 1, ny, nx), fB = ify(k, j, i, ny, nx), fT = ify(k, j + 1, i, ny, nx), fD = ifz(k, j, i, ny, nx), fU = ifz(k + 1, j, i, ny, nx);
                const double u_in = dyj * dzk * (std::max(ux_star[fL], 0.0) + std::max(-ux_star[fR], 0.0)) + dxi * dzk * (std::max(uy_star[fB], 0.0) + std::max(-uy_star[fT], 0.0)) + dxi * dyj * (std::max(uz_star[fD], 0.0) + std::max(-uz_star[fU], 0.0));
                local_cfl_max = std::max(local_cfl_max, (dt * u_in) / vol);
                const double S_kin_K = S_kin_xR[fL] + S_kin_xL[fR] + S_kin_yT[fB] + S_kin_yB[fT] + S_kin_zU[fD] + S_kin_zD[fU];
                const double be = -(Fex[fR] - Fex[fL]) - (Fey[fT] - Fey[fB]) - (Fez[fU] - Fez[fD]);
                const double rhoe_new = rhoe_int_t[c] * (1.0 + dt * Divu[c]) + dtsv * (be + S_kin_K);
                e[c] = std::max(rhoe_new / rho_new[c], 1e-14);
            }
        }
    }
    if (max_cfl_ratio != nullptr) *max_cfl_ratio = local_cfl_max;
}

std::size_t run_euler_imex_3d(
    double* rho, double* e, double* ux, double* uy, double* uz,
    const double* dx, const double* dy, const double* dz,
    std::size_t nx, std::size_t ny, std::size_t nz,
    double t_end, double gamma, double cfl, bool periodic
) {
    const std::size_t nc = nz * ny * nx, nfx = nz * ny * (nx + 1);
    const std::size_t nfy = nz * (ny + 1) * nx, nfz = (nz + 1) * ny * nx;
    std::vector<double> rho_bak(nc), e_bak(nc), ux_bak(nfx), uy_bak(nfy), uz_bak(nfz);
    double t = 0.0; std::size_t n_steps = 0;
    while (t < t_end - 1e-15) {
        if (n_steps >= 50000) throw std::runtime_error("IMEX 3D solver exceeded max_steps.");
        double dt = compute_dt_imex_3d(rho, e, ux, uy, uz, dx, dy, dz, nx, ny, nz, gamma, cfl);
        if (!(dt > 1e-12)) throw std::runtime_error("IMEX 3D solver stopped: dt collapsed.");
        if (t + dt > t_end) dt = t_end - t;
        std::copy(rho, rho + nc, rho_bak.begin()); std::copy(e, e + nc, e_bak.begin());
        std::copy(ux, ux + nfx, ux_bak.begin()); std::copy(uy, uy + nfy, uy_bak.begin()); std::copy(uz, uz + nfz, uz_bak.begin());
        while (true) {
            double cfl_used = 0.0;
            step_euler_imex_3d(rho, e, ux, uy, uz, dx, dy, dz, nx, ny, nz, dt, gamma, periodic, &cfl_used);
            if (cfl_used <= 1.0) break;
            dt *= 0.5;
            if (!(dt > 1e-12)) throw std::runtime_error("IMEX 3D CFL halving collapsed.");
            std::copy(rho_bak.begin(), rho_bak.end(), rho); std::copy(e_bak.begin(), e_bak.end(), e);
            std::copy(ux_bak.begin(), ux_bak.end(), ux); std::copy(uy_bak.begin(), uy_bak.end(), uy); std::copy(uz_bak.begin(), uz_bak.end(), uz);
        }
        t += dt; ++n_steps;
    }
    return n_steps;
}

} // namespace slp

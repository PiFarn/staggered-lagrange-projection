import numpy as np
from scipy.optimize import brentq


def exact_riemann_euler(
    x: np.ndarray,
    t: float,
    x0: float,
    rho_l: float,
    u_l: float,
    p_l: float,
    rho_r: float,
    u_r: float,
    p_r: float,
    gamma: float = 1.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Riemann solver for the 1D Euler equations (Toro's algorithm)
    used as reference solution for benchmark tests.
    """
    c_l = np.sqrt(gamma * p_l / rho_l)
    c_r = np.sqrt(gamma * p_r / rho_r)

    def f_and_df(p, rho_k, p_k, c_k):
        if p > p_k:
            A = 2.0 / ((gamma + 1.0) * rho_k)
            B = ((gamma - 1.0) / (gamma + 1.0)) * p_k
            sq = np.sqrt(A / (p + B))
            f = (p - p_k) * sq
            df = sq * (1.0 - 0.5 * (p - p_k) / (p + B))
        else:
            pr = p / p_k
            f = (2.0 * c_k / (gamma - 1.0)) * (pr ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0)
            df = (1.0 / (rho_k * c_k)) * (pr ** (-(gamma + 1.0) / (2.0 * gamma)))
        return f, df

    def phi(p):
        fl, _ = f_and_df(p, rho_l, p_l, c_l)
        fr, _ = f_and_df(p, rho_r, p_r, c_r)
        return fl + fr + (u_r - u_l)

    p_star = brentq(phi, 1e-10, 1e4)
    fl, _ = f_and_df(p_star, rho_l, p_l, c_l)
    fr, _ = f_and_df(p_star, rho_r, p_r, c_r)
    u_star = 0.5 * (u_l - fl + u_r + fr)

    xi = (x - x0) / max(t, 1e-12)
    rho = np.zeros_like(x)
    u = np.zeros_like(x)
    p = np.zeros_like(x)

    for i, s in enumerate(xi):
        if s <= u_star:
            if p_star > p_l:
                s_l = u_l - c_l * np.sqrt(
                    ((gamma + 1.0) / (2.0 * gamma)) * (p_star / p_l)
                    + (gamma - 1.0) / (2.0 * gamma)
                )
                if s <= s_l:
                    rho[i], u[i], p[i] = rho_l, u_l, p_l
                else:
                    num = (p_star / p_l) + (gamma - 1.0) / (gamma + 1.0)
                    den = ((gamma - 1.0) / (gamma + 1.0)) * (p_star / p_l) + 1.0
                    rho[i] = rho_l * (num / den)
                    u[i], p[i] = u_star, p_star
            else:
                sh_l = u_l - c_l
                c_star_l = c_l * ((p_star / p_l) ** ((gamma - 1.0) / (2.0 * gamma)))
                st_l = u_star - c_star_l
                if s <= sh_l:
                    rho[i], u[i], p[i] = rho_l, u_l, p_l
                elif s >= st_l:
                    rho[i] = rho_l * ((p_star / p_l) ** (1.0 / gamma))
                    u[i], p[i] = u_star, p_star
                else:
                    c_fan = (2.0 / (gamma + 1.0)) * (
                        c_l + 0.5 * (gamma - 1.0) * (u_l - s)
                    )
                    u[i] = s + c_fan
                    rho[i] = rho_l * ((c_fan / c_l) ** (2.0 / (gamma - 1.0)))
                    p[i] = p_l * ((c_fan / c_l) ** (2.0 * gamma / (gamma - 1.0)))
        else:
            if p_star > p_r:
                s_r = u_r + c_r * np.sqrt(
                    ((gamma + 1.0) / (2.0 * gamma)) * (p_star / p_r)
                    + (gamma - 1.0) / (2.0 * gamma)
                )
                if s >= s_r:
                    rho[i], u[i], p[i] = rho_r, u_r, p_r
                else:
                    num = (p_star / p_r) + (gamma - 1.0) / (gamma + 1.0)
                    den = ((gamma - 1.0) / (gamma + 1.0)) * (p_star / p_r) + 1.0
                    rho[i] = rho_r * (num / den)
                    u[i], p[i] = u_star, p_star
            else:
                sh_r = u_r + c_r
                c_star_r = c_r * ((p_star / p_r) ** ((gamma - 1.0) / (2.0 * gamma)))
                st_r = u_star + c_star_r
                if s >= sh_r:
                    rho[i], u[i], p[i] = rho_r, u_r, p_r
                elif s <= st_r:
                    rho[i] = rho_r * ((p_star / p_r) ** (1.0 / gamma))
                    u[i], p[i] = u_star, p_star
                else:
                    c_fan = (2.0 / (gamma + 1.0)) * (
                        c_r - 0.5 * (gamma - 1.0) * (u_r - s)
                    )
                    u[i] = s - c_fan
                    rho[i] = rho_r * ((c_fan / c_r) ** (2.0 / (gamma - 1.0)))
                    p[i] = p_r * ((c_fan / c_r) ** (2.0 * gamma / (gamma - 1.0)))

    return rho, u, p

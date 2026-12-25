import numpy as np


class IdealGasEOS:
    """
    Equation of State for a calorically perfect ideal gas:
    p = (gamma - 1) * rho * e
    """

    def __init__(self, gamma: float = 1.4):
        self.gamma = gamma

    def pressure(self, rho: np.ndarray, e: np.ndarray) -> np.ndarray:
        return (self.gamma - 1.0) * rho * e

    def internal_energy(self, rho: np.ndarray, p: np.ndarray) -> np.ndarray:
        return p / ((self.gamma - 1.0) * rho)

    def sound_speed(self, rho: np.ndarray, p: np.ndarray) -> np.ndarray:
        p_safe = np.maximum(p, 1e-14)
        rho_safe = np.maximum(rho, 1e-14)
        return np.sqrt(self.gamma * p_safe / rho_safe)

"""
Continuous Stirred Tank Reactor (CSTR)

Reaction:
A -> B (First-order reaction)

Model:
1. Mass Balance
2. Energy Balance

"""

import numpy as np

from numerical_methods import euler, rk4


class CSTR:
    """
    State Variables

    """

    def __init__(
        self,
        F=1.0,              # Flow rate (L/min)
        V=100.0,            # Reactor volume (L)
        CA0=1.0,            # Feed concentration (mol/L)
        T0=350.0,           # Feed temperature (K)
        k0=7.2e10,          # Pre-exponential factor
        E=8.314e4,          # Activation energy (J/mol)
        R=8.314,            # Gas constant
        dH=-5e4,            # Heat of reaction (J/mol)
        rho=1000.0,         # Density (kg/m3)
        Cp=4.18e3,          # Heat capacity (J/kg-K)
        UA=5e4,             # Heat transfer coefficient
        Tc=300.0            # Coolant temperature (K)
    ):

        self.F = F
        self.V = V
        self.CA0 = CA0
        self.T0 = T0

        self.k0 = k0
        self.E = E
        self.R = R

        self.dH = dH

        self.rho = rho
        self.Cp = Cp

        self.UA = UA
        self.Tc = Tc

    def reaction_rate(self, T):
        """
        Arrhenius Equation
        """
        return self.k0 * np.exp(-self.E / (self.R * T))

    def model(self, t, y):
        """
        Returns:
        dy/dt = [dCA/dt, dT/dt]
        """

        CA = y[0]
        T = y[1]

        k = self.reaction_rate(T)

    # Mass Balance

        dCA_dt = (
            (self.F / self.V) * (self.CA0 - CA)
            - k * CA
        )

        # Energy Balance

        dT_dt = (
            (self.F / self.V) * (self.T0 - T)
            + (-self.dH / (self.rho * self.Cp)) * k * CA
            - (self.UA / (self.rho * self.Cp * self.V))
            * (T - self.Tc)
        )

        return np.array([dCA_dt, dT_dt])

    def simulate(
        self,
        t_final=20,
        dt=0.05,
        method="rk4"
    ):
        """
        Simulate reactor dynamics.
        """

        t = np.arange(
            0,
            t_final + dt,
            dt
        )

        y0 = np.array([
            self.CA0,
            self.T0
        ])

        if method.lower() == "euler":

            solution = euler(
                self.model,
                y0,
                t
            )

        elif method.lower() == "rk4":

            solution = rk4(
                self.model,
                y0,
                t
            )

        else:
            raise ValueError(
                "Method must be either 'euler' or 'rk4'."
            )

        return (
            t,
            solution[:, 0],
            solution[:, 1]
        )
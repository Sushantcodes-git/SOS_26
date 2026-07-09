"""
Implementation of numerical ODE solvers.

Methods:
1. Euler Method
2. Fourth Order Runge-Kutta (RK4)

"""
import numpy as np

def euler(ode_function, y0, t):
    """
    Solve dy/dt = f(t, y) using Euler's Method.

    """

    y = np.zeros((len(t), np.size(y0)))

    y[0] = np.asarray(y0)

    dt = t[1] - t[0]

    for i in range(len(t) - 1):
        y[i + 1] = y[i] + dt * ode_function(t[i], y[i])

    return y.squeeze()


def rk4(ode_function, y0, t):
    """
    Solve dy/dt = f(t, y) using Fourth Order Runge-Kutta.

    """

    y = np.zeros((len(t), np.size(y0)))

    y[0] = np.asarray(y0)

    dt = t[1] - t[0]

    for i in range(len(t) - 1):

        k1 = ode_function(t[i], y[i])

        k2 = ode_function(
            t[i] + dt / 2,
            y[i] + dt * k1 / 2,
        )

        k3 = ode_function(
            t[i] + dt / 2,
            y[i] + dt * k2 / 2,
        )

        k4 = ode_function(
            t[i] + dt,
            y[i] + dt * k3,
        )

        y[i + 1] = (
            y[i]
            + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        )

    return y.squeeze()
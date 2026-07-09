"""
Runs the CSTR simulation and generates plots.

"""

import os

import matplotlib.pyplot as plt

from simulator import CSTR


# ---------------------------------------------------
# Create plots folder if it doesn't exist
# ---------------------------------------------------

os.makedirs("plots", exist_ok=True)


# ---------------------------------------------------
# Create CSTR object
# ---------------------------------------------------

reactor = CSTR()


# ---------------------------------------------------
# Run simulations
# ---------------------------------------------------

t_euler, CA_euler, T_euler = reactor.simulate(
    method="euler"
)

t_rk4, CA_rk4, T_rk4 = reactor.simulate(
    method="rk4"
)


# ---------------------------------------------------
# Plot Concentration
# ---------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    t_euler,
    CA_euler,
    "--",
    linewidth=2,
    label="Euler"
)

plt.plot(
    t_rk4,
    CA_rk4,
    linewidth=2,
    label="RK4"
)

plt.xlabel("Time (min)")
plt.ylabel("Concentration of A (mol/L)")
plt.title("CSTR Concentration Dynamics")

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "plots/concentration_vs_time.png",
    dpi=300
)


# ---------------------------------------------------
# Plot Temperature
# ---------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    t_euler,
    T_euler,
    "--",
    linewidth=2,
    label="Euler"
)

plt.plot(
    t_rk4,
    T_rk4,
    linewidth=2,
    label="RK4"
)

plt.xlabel("Time (min)")
plt.ylabel("Temperature (K)")
plt.title("CSTR Temperature Dynamics")

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "plots/temperature_vs_time.png",
    dpi=300
)


plt.show()


# ---------------------------------------------------
# Final Results
# ---------------------------------------------------

print("=" * 60)

print("FINAL STEADY STATE")

print("=" * 60)

print(f"Final Concentration : {CA_rk4[-1]:.4f} mol/L")

print(f"Final Temperature   : {T_rk4[-1]:.2f} K")

conversion = (
    reactor.CA0 - CA_rk4[-1]
) / reactor.CA0

print(f"Conversion          : {conversion*100:.2f} %")

print("=" * 60)
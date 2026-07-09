"""
Sensitivity Analysis of CSTR

Generates:
1. Volume vs Conversion
2. Flow Rate vs Conversion
3. 2D Heatmap (Volume vs Flow Rate)

"""

import os
import numpy as np
import matplotlib.pyplot as plt

from simulator import CSTR

os.makedirs("plots", exist_ok=True)


# ----------------------------------------------------
# Utility function
# ----------------------------------------------------

def conversion(reactor):
    """
    Runs simulation and returns final conversion.
    """

    t, CA, T = reactor.simulate(method="rk4")

    return (reactor.CA0 - CA[-1]) / reactor.CA0


# ====================================================
# Sensitivity with Reactor Volume
# ====================================================

volumes = np.linspace(40, 200, 25)

conversion_volume = []

for V in volumes:

    reactor = CSTR(V=V)

    conversion_volume.append(
        conversion(reactor)
    )

plt.figure(figsize=(8,5))

plt.plot(
    volumes,
    conversion_volume,
    linewidth=2
)

plt.xlabel("Reactor Volume (L)")
plt.ylabel("Conversion")

plt.title("Sensitivity: Volume vs Conversion")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/volume_vs_conversion.png",
    dpi=300
)


# ====================================================
# Sensitivity with Flow Rate
# ====================================================

flow_rates = np.linspace(0.2,2.0,25)

conversion_flow = []

for F in flow_rates:

    reactor = CSTR(F=F)

    conversion_flow.append(
        conversion(reactor)
    )

plt.figure(figsize=(8,5))

plt.plot(
    flow_rates,
    conversion_flow,
    linewidth=2
)

plt.xlabel("Flow Rate (L/min)")
plt.ylabel("Conversion")

plt.title("Sensitivity: Flow Rate vs Conversion")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/flowrate_vs_conversion.png",
    dpi=300
)


# ====================================================
# 2D Heatmap
# ====================================================

V_values = np.linspace(40,200,20)

F_values = np.linspace(0.2,2.0,20)

heatmap = np.zeros((len(F_values),len(V_values)))

for i,F in enumerate(F_values):

    for j,V in enumerate(V_values):

        reactor = CSTR(
            F=F,
            V=V
        )

        heatmap[i,j] = conversion(
            reactor
        )

plt.figure(figsize=(8,6))

plt.imshow(
    heatmap,
    origin="lower",
    aspect="auto",
    extent=[
        V_values.min(),
        V_values.max(),
        F_values.min(),
        F_values.max()
    ]
)

plt.xlabel("Reactor Volume (L)")
plt.ylabel("Flow Rate (L/min)")

plt.title("Conversion Heatmap")

plt.colorbar(
    label="Conversion"
)

plt.tight_layout()

plt.savefig(
    "plots/conversion_heatmap.png",
    dpi=300
)

plt.show()


print("="*50)

print("="*50)
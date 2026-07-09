"""
Optimization of the CSTR using

"""

import os
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import minimize

from cost import CostModel

os.makedirs("plots", exist_ok=True)

cost_model = CostModel()


# ---------------------------------------------------------
# Objective Function
# ---------------------------------------------------------

def objective(x):

    V = x[0]
    F = x[1]


    if V <= 1 or F <= 0.05:
        return 1e12

    return cost_model.total_cost(V, F)


# ---------------------------------------------------------
# Numerical Gradient
# ---------------------------------------------------------

def numerical_gradient(x, h=1e-4):

    grad = np.zeros_like(x)

    for i in range(len(x)):

        x_forward = x.copy()
        x_backward = x.copy()

        x_forward[i] += h
        x_backward[i] -= h

        grad[i] = (
            objective(x_forward)
            - objective(x_backward)
        ) / (2 * h)

    return grad


# ---------------------------------------------------------
# Gradient Descent
# ---------------------------------------------------------

def gradient_descent(
        x0,
        learning_rate=0.001,
        iterations=150
):

    x = np.array(x0, dtype=float)

    history = []

    for _ in range(iterations):

        cost = objective(x)

        history.append(cost)

        grad = numerical_gradient(x)

        x = x - learning_rate * grad

        # Enforce bounds
        x[0] = np.clip(x[0], 20, 300)
        x[1] = np.clip(x[1], 0.2, 3)

    return x, history


# ---------------------------------------------------------
# Run Gradient Descent
# ---------------------------------------------------------

initial_guess = np.array([100, 1])

gd_solution, history = gradient_descent(initial_guess)

print("\nGradient Descent Results")
print("-------------------------")

print("Volume      :", round(gd_solution[0], 2))
print("Flow Rate   :", round(gd_solution[1], 2))
print("Minimum Cost:", round(objective(gd_solution), 2))


# ---------------------------------------------------------
# Plot Convergence
# ---------------------------------------------------------

plt.figure(figsize=(8,5))

plt.plot(history, linewidth=2)

plt.xlabel("Iteration")

plt.ylabel("Cost")

plt.title("Gradient Descent Convergence")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "plots/gradient_descent_convergence.png",
    dpi=300
)


# ---------------------------------------------------------
# SciPy Optimization
# ---------------------------------------------------------

bounds = [

    (20,300),
    (0.2,3)

]

result = minimize(

    objective,

    initial_guess,

    method="L-BFGS-B",

    bounds=bounds

)

print("\nScipy Optimization Results")
print("---------------------------")

print("Volume      :", round(result.x[0],2))

print("Flow Rate   :", round(result.x[1],2))

print("Minimum Cost:", round(result.fun,2))


# ---------------------------------------------------------
# Comparison Table
# ---------------------------------------------------------

baseline = cost_model.breakdown(100,1)

optimized = cost_model.breakdown(

    result.x[0],

    result.x[1]

)

print("\nComparison")
print("-----------")

print(f"{'Parameter':20s}{'Baseline':15s}{'Optimized'}")

print("-"*50)

print(f"{'Volume':20s}{100:<15.2f}{result.x[0]:.2f}")

print(f"{'Flow Rate':20s}{1:<15.2f}{result.x[1]:.2f}")

print(f"{'Conversion':20s}{baseline['Conversion']:<15.3f}{optimized['Conversion']:.3f}")

print(f"{'CAPEX':20s}{baseline['CAPEX']:<15.2f}{optimized['CAPEX']:.2f}")

print(f"{'OPEX':20s}{baseline['OPEX']:<15.2f}{optimized['OPEX']:.2f}")

print(f"{'Total Cost':20s}{baseline['Total Cost']:<15.2f}{optimized['Total Cost']:.2f}")

plt.show()
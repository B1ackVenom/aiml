import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

# Maximize Z = 40*x1 + 30*x2 -> minimize -40*x1 - 30*x2
c = [-40, -30]
A_ub = [
    [2, 1],  # Labour constraint: 2*x1 + x2 <= 100
    [1, 2],  # Material constraint: x1 + 2*x2 <= 80
]
b_ub = [100, 80]
bounds = [(0, None), (0, None)]

res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

x1, x2 = res.x
profit = -res.fun
print(f"Product A: {x1:.1f}")
print(f"Product B: {x2:.1f}")
print(f"Maximum Profit: {profit:.1f}")
print(f"Labour Used  : {2 * x1 + x2:.1f} / 100")
print(f"Material Used: {x1 + 2 * x2:.1f} / 80")

# Plot constraints, feasible region, and optimal point
x = np.linspace(0, 85, 300)
y1 = 100 - 2 * x
y2 = (80 - x) / 2
y_feasible = np.maximum(0, np.minimum(y1, y2))

plt.plot(x, y1, label="2x1 + x2 = 100 (Labour)")
plt.plot(x, y2, label="x1 + 2x2 = 80 (Material)")
plt.fill_between(x, 0, y_feasible, where=(y_feasible >= 0), alpha=0.2, label="Feasible Region")
plt.scatter([x1], [x2], color="red", zorder=5, label=f"Optimum ({x1:.0f}, {x2:.0f})")
plt.xlim(0, 60)
plt.ylim(0, 60)
plt.xlabel("Product A (x1)")
plt.ylabel("Product B (x2)")
plt.title("Resource Allocation using Linear Programming")
plt.legend()
plt.grid(True)
plt.show()

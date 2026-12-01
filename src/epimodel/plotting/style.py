"""Global matplotlib style and shared colour palettes."""

import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
    }
)

PERIOD_COLORS = {
    "P1: Pre-war": "#2196F3",
    "P2: COVID": "#FF9800",
    "P3: Invasion": "#F44336",
    "P4: War": "#9C27B0",
}

DISEASE_COLORS = {
    "measles": "#E53935",
    "hepatitis_a": "#43A047",
    "pertussis": "#1E88E5",
    "diphtheria": "#8E24AA",
    "cholera": "#00ACC1",
    "polio": "#FF8F00",
}

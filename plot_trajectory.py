import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)

# =========================
# LOAD DATA
# =========================

X = np.load("X.npy")
Y = np.load("Y.npy")

print("X Shape:", X.shape)
print("Y Shape:", Y.shape)

# =========================
# MODEL
# =========================

INPUT_FEATURES = X.shape[2]

class TrajectoryLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=INPUT_FEATURES,
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )

        self.fc = nn.Linear(
            128,
            1200
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        out = out.view(
            -1,
            600,
            2
        )

        return out

# =========================
# LOAD TRAINED MODEL
# =========================

model = TrajectoryLSTM()

model.load_state_dict(
    torch.load(
        "navigation_model.pth",
        map_location="cpu"
    )
)

model.eval()

# =========================
# SELECT TEST SAMPLE
# =========================

sample_idx = len(X) - 1

input_sequence = torch.tensor(
    X[sample_idx:sample_idx+1],
    dtype=torch.float32
)

actual_future = Y[sample_idx]

# =========================
# AI PREDICTION
# =========================

with torch.no_grad():

    predicted_future = model(
        input_sequence
    )

predicted_future = predicted_future.numpy()[0]

obstacle_x = 0.55
obstacle_y = 0.80

obstacle_radius = 0.05

SAFE_MARGIN = 0.03

# =====================================
# COLLISION FUNCTION
# =====================================

def collision(point):

    distance = np.sqrt(
        (point[0] - obstacle_x)**2 +
        (point[1] - obstacle_y)**2
    )

    return distance < (
        obstacle_radius +
        SAFE_MARGIN
    )

# =====================================
# ROUTE REPLANNING
# =====================================

safe_route = []

for point in predicted_future:

    if collision(point):

        new_point = np.array([

            obstacle_x +
            obstacle_radius +
            SAFE_MARGIN,

            obstacle_y +
            obstacle_radius +
            SAFE_MARGIN

        ])

        safe_route.append(
            new_point
        )

    else:

        safe_route.append(point)

safe_route = np.array(
    safe_route
)

# =========================
# INS DRIFT SIMULATION
# =========================

ins_future = actual_future.copy()

drift_x = np.linspace(
    0,
    0.05,
    len(ins_future)
)

drift_y = np.linspace(
    0,
    0.05,
    len(ins_future)
)

ins_future[:,0] += drift_x
ins_future[:,1] += drift_y

# =========================
# METRICS
# =========================

ai_rmse = np.sqrt(
    mean_squared_error(
        actual_future.flatten(),
        predicted_future.flatten()
    )
)

ai_mae = mean_absolute_error(
    actual_future.flatten(),
    predicted_future.flatten()
)

ins_rmse = np.sqrt(
    mean_squared_error(
        actual_future.flatten(),
        ins_future.flatten()
    )
)

ins_mae = mean_absolute_error(
    actual_future.flatten(),
    ins_future.flatten()
)

print("\n========== RESULTS ==========")

print(f"AI RMSE  : {ai_rmse:.6f}")
print(f"AI MAE   : {ai_mae:.6f}")

print(f"INS RMSE : {ins_rmse:.6f}")
print(f"INS MAE  : {ins_mae:.6f}")

# =========================
# POSITION ERROR CURVES
# =========================

ai_error = np.sqrt(
    np.sum(
        (actual_future - predicted_future)**2,
        axis=1
    )
)

ins_error = np.sqrt(
    np.sum(
        (actual_future - ins_future)**2,
        axis=1
    )
)

# =========================
# TRAJECTORY PLOT
# =========================

plt.figure(figsize=(10,8))

plt.plot(
    actual_future[:,1],
    actual_future[:,0],
    'b',
    linewidth=3,
    label="Actual Route"
)

plt.plot(
    ins_future[:,1],
    ins_future[:,0],
    'g--',
    linewidth=2,
    label="INS Route"
)

plt.plot(
    predicted_future[:,0],
    predicted_future[:,1],
    'r',
    linewidth=2,
    label='Predicted Route'
)

plt.plot(
    safe_route[:,0],
    safe_route[:,1],
    'orange',
    linewidth=3,
    label='Safe Route'
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    "GPS-Denied Maritime Navigation"
)

circle = Circle(

    (obstacle_x, obstacle_y),

    obstacle_radius,

    color='black',

    fill=False,

    linewidth=3,

    label='Obstacle'

)

plt.gca().add_patch(
    circle
)

plt.legend()
plt.grid(True)

plt.savefig(
    "evaluation_comparison.png",
    dpi=300
)

# =========================
# ERROR PLOT
# =========================

plt.figure(figsize=(10,6))

plt.plot(
    ins_error,
    label="INS Error"
)

plt.plot(
    ai_error,
    label="AI Prediction Error"
)

plt.xlabel("Prediction Step")
plt.ylabel("Position Error")

plt.title(
    "INS Drift vs AI Prediction Error"
)

plt.legend()
plt.grid(True)

plt.savefig(
    "error_comparison.png",
    dpi=300
)

plt.show()

print("\nEvaluation Complete!")
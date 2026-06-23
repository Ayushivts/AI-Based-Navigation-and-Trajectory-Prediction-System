import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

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
    predicted_future[:,1],
    predicted_future[:,0],
    'r',
    linewidth=2,
    label="AI Predicted Route"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    "GPS-Denied Maritime Navigation"
)

plt.legend()
plt.grid(True)

plt.savefig(
    "trajectory_comparison.png",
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
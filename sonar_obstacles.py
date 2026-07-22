import numpy as np


class SonarSensor:

    def __init__(self):

        self.time = 0

        self.obstacles = [

            # ==========================
            # STATIC MINE
            # ==========================

            {
                "name": "Mine",
                "x": 0.35,
                "y": 0.45,
                "vx": 0.0,
                "vy": 0.0,
                "radius": 0.035,
                "dynamic": False
            },

            # ==========================
            # DYNAMIC SUBMARINE
            # ==========================

            {
                "name": "Submarine",
                "x": 0.45,
                "y": 0.30,
                "vx": 0.0012,
                "vy": 0.0008,
                "radius": 0.045,
                "dynamic": True,
                "angle": np.deg2rad(35),
                "speed": 0.0015
            },

            # ==========================
            # DYNAMIC SHIP
            # ==========================

            {
                "name": "Ship",
                "x": 0.15,
                "y": 0.70,
                "vx": 0.0015,
                "vy": 0.0,
                "radius": 0.050,
                "dynamic": True,
                "wave_phase": 0.0
            }

        ]

    # ============================================================
    # UPDATE ALL OBSTACLES
    # ============================================================

    def update_obstacles(self):

        self.time += 1

        for obs in self.obstacles:

            if obs["dynamic"] is False:
                continue

            #######################################################
            # SHIP MOTION
            #######################################################

            if obs["name"] == "Ship":

                obs["x"] += obs["vx"]

                obs["wave_phase"] += 0.05

                obs["y"] += 0.0006 * np.sin(obs["wave_phase"])

            #######################################################
            # SUBMARINE MOTION
            #######################################################

            elif obs["name"] == "Submarine":

                obs["angle"] += 0.015

                obs["vx"] = obs["speed"] * np.cos(obs["angle"])
                obs["vy"] = obs["speed"] * np.sin(obs["angle"])

                obs["x"] += obs["vx"]
                obs["y"] += obs["vy"]

            #######################################################
            # Boundary Check
            #######################################################

            if obs["x"] >= 0.95:

                obs["x"] = 0.95
                obs["vx"] *= -1

            if obs["x"] <= 0.05:

                obs["x"] = 0.05
                obs["vx"] *= -1

            if obs["y"] >= 0.95:

                obs["y"] = 0.95
                obs["vy"] *= -1

            if obs["y"] <= 0.05:

                obs["y"] = 0.05
                obs["vy"] *= -1

    # ============================================================
    # PREDICT FUTURE POSITION
    # ============================================================

    def predict_position(self, obs, future_steps=25):

        future_x = obs["x"] + obs["vx"] * future_steps

        future_y = obs["y"] + obs["vy"] * future_steps

        return future_x, future_y

    # ============================================================
    # SONAR DETECTION
    # ============================================================

    def detect(self, x, y):

        detected = []

        for obs in self.obstacles:

            future_x, future_y = self.predict_position(obs)

            distance = np.sqrt(

                (x - future_x) ** 2 +

                (y - future_y) ** 2

            )

            # Dynamic safety distance

            safety_radius = obs["radius"] + 0.06

            if distance < safety_radius:

                detected.append(obs)

        return detected

    # ============================================================
    # PRINT POSITIONS (Debugging)
    # ============================================================

    def print_positions(self):

        print("--------------------------------")

        for obs in self.obstacles:

            print(

                f'{obs["name"]:10s}'

                f' X={obs["x"]:.3f}'

                f' Y={obs["y"]:.3f}'

            )

        print("--------------------------------")
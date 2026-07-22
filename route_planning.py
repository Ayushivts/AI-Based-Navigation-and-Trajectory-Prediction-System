import numpy as np


# ==========================================================
# Euclidean Distance
# ==========================================================

def distance(x1, y1, x2, y2):

    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


# ==========================================================
# Smooth Curve Generation
# ==========================================================

def generate_curve(start, avoid, end, n=8):

    curve = []

    for t in np.linspace(0, 1, n):

        x = ((1 - t) ** 2) * start[0] \
            + 2 * (1 - t) * t * avoid[0] \
            + (t ** 2) * end[0]

        y = ((1 - t) ** 2) * start[1] \
            + 2 * (1 - t) * t * avoid[1] \
            + (t ** 2) * end[1]

        curve.append([x, y])

    return curve


# ==========================================================
# Dynamic Route Replanning
# ==========================================================

def replan_route(predicted_route, sonar):

    safe_route = []

    total_points = len(predicted_route)

    for i in range(total_points):

        # -----------------------------------
        # Update moving obstacles
        # -----------------------------------

        # sonar.update_obstacles()

        x = predicted_route[i][0]
        y = predicted_route[i][1]

        obstacles = sonar.detect(x, y)

        # -----------------------------------
        # No obstacle
        # -----------------------------------

        if len(obstacles) == 0:

            safe_route.append([x, y])

            continue

        # -----------------------------------
        # Closest obstacle
        # -----------------------------------

        obstacle = min(

            obstacles,

            key=lambda obs:
                distance(x, y, obs["x"], obs["y"])

        )

        # -----------------------------------
        # Predict obstacle future position
        # -----------------------------------

        future_x, future_y = sonar.predict_position(
            obstacle,
            future_steps=30
        )

        # -----------------------------------
        # Vector away from obstacle
        # -----------------------------------

        dx = x - future_x
        dy = y - future_y

        norm = np.sqrt(dx * dx + dy * dy)

        if norm < 1e-6:
            norm = 1

        dx /= norm
        dy /= norm

        # -----------------------------------
        # Dynamic safety distance
        # -----------------------------------

        speed = np.sqrt(

            obstacle["vx"] ** 2 +

            obstacle["vy"] ** 2

        )

        safety_distance = (

            obstacle["radius"]

            + 0.06

            + speed * 20

        )

        # -----------------------------------
        # Temporary avoidance waypoint
        # -----------------------------------

        avoid_x = future_x + dx * safety_distance

        avoid_y = future_y + dy * safety_distance

        # -----------------------------------
        # Determine next target
        # -----------------------------------

        if i < total_points - 1:

            target = predicted_route[i + 1]

        else:

            target = predicted_route[i]

        # -----------------------------------
        # Generate smooth avoidance curve
        # -----------------------------------

        curve = generate_curve(

            [x, y],

            [avoid_x, avoid_y],

            target,

            n=6

        )

        # -----------------------------------
        # Store curve
        # -----------------------------------

        for p in curve:

            safe_route.append(p)

    # -----------------------------------
    # Convert to NumPy array
    # -----------------------------------

    safe_route = np.array(safe_route)

    # -----------------------------------
    # Downsample back close to original size
    # -----------------------------------

    if len(safe_route) > len(predicted_route):

        indices = np.linspace(

            0,

            len(safe_route) - 1,

            len(predicted_route),

            dtype=int

        )

        safe_route = safe_route[indices]

    return safe_route
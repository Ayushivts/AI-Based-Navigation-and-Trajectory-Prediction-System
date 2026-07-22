import sys
import numpy as np

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QLabel,
    QPushButton
)

import pyqtgraph as pg

from sonar_obstacles import SonarSensor
from route_planning import replan_route


class NavigationGUI(QWidget):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "AI-Based GPS Denied Maritime Navigation"
        )

        self.resize(1200, 800)

        self.sonar = SonarSensor()

        # Load navigation results once
        self.actual = np.load("actual_route.npy")
        self.predicted = np.load("predicted_route.npy")

        ######################################################
        # Layout
        ######################################################

        layout = QVBoxLayout()

        self.plot_widget = pg.PlotWidget()

        layout.addWidget(self.plot_widget)

        ######################################################
        # Dark Theme
        ######################################################

        self.plot_widget.setBackground((20, 20, 30))

        self.plot_widget.showGrid(
            x=True,
            y=True,
            alpha=0.35
        )

        axisPen = pg.mkPen("white")

        self.plot_widget.getAxis(
            "left"
        ).setPen(axisPen)

        self.plot_widget.getAxis(
            "bottom"
        ).setPen(axisPen)

        self.plot_widget.getAxis(
            "left"
        ).setTextPen(axisPen)

        self.plot_widget.getAxis(
            "bottom"
        ).setTextPen(axisPen)

        self.plot_widget.setLabel(
            "left",
            "Latitude",
            color="white"
        )

        self.plot_widget.setLabel(
            "bottom",
            "Longitude",
            color="white"
        )

        self.plot_widget.addLegend()

        ######################################################
        # Status
        ######################################################

        self.status = QLabel(
            "System Ready"
        )

        layout.addWidget(
            self.status
        )

        ######################################################
        # Button
        ######################################################

        self.button = QPushButton(
            "Start Navigation"
        )

        self.button.clicked.connect(
            self.plot_routes
        )

        layout.addWidget(
            self.button
        )

        ######################################################

        self.setLayout(layout)

        self.setStyleSheet("""

        QWidget{
            background:#202124;
            color:white;
            font-size:12pt;
        }

        QLabel{
            color:white;
            font-weight:bold;
        }

        QPushButton{

            background:#2962FF;

            color:white;

            padding:8px;

            border-radius:8px;

            font-weight:bold;

        }

        QPushButton:hover{

            background:#448AFF;

        }

        """)

        ######################################################
        # Timer
        ######################################################

        self.timer = QTimer()

        self.timer.timeout.connect(
            self.animate
        )

        self.timer.start(100)

    ##########################################################

    def plot_routes(self):

        self.plot_widget.clear()

        # Re-add legend after clear()
        self.plot_widget.addLegend()

        safe = replan_route(
            self.predicted,
            self.sonar
        )

        ##################################################
        # Actual Route
        ##################################################

        self.plot_widget.plot(

            self.actual[:,0],

            self.actual[:,1],

            pen=pg.mkPen(

                color=(0,255,255),

                width=3

            ),

            name="Actual Route"

        )

        ##################################################
        # Predicted Route
        ##################################################

        self.plot_widget.plot(

            self.predicted[:,0],

            self.predicted[:,1],

            pen=pg.mkPen(

                color=(255,80,80),

                width=2

            ),

            name="Predicted"

        )

        ##################################################
        # Safe Route
        ##################################################

        self.plot_widget.plot(

            safe[:,0],

            safe[:,1],

            pen=pg.mkPen(

                color=(255,215,0),

                width=4

            ),

            name="Safe Route"

        )

        ##################################################
        # Start Point
        ##################################################

        start = pg.ScatterPlotItem(

            [self.actual[0,0]],

            [self.actual[0,1]],

            symbol='o',

            size=16,

            brush=(0,255,0)

        )

        self.plot_widget.addItem(start)

        ##################################################
        # Destination
        ##################################################

        end = pg.ScatterPlotItem(

            [self.actual[-1,0]],

            [self.actual[-1,1]],

            symbol='star',

            size=22,

            brush=(255,0,255)

        )

        self.plot_widget.addItem(end)

        collision = False

        ##################################################
        # Obstacles
        ##################################################

        for obs in self.sonar.obstacles:

            x = obs["x"]

            y = obs["y"]

            r = obs["radius"]

            circle = pg.QtWidgets.QGraphicsEllipseItem(

                x-r,

                y-r,

                2*r,

                2*r

            )

            circle.setPen(

                pg.mkPen(

                    "white",

                    width=2

                )

            )

            circle.setBrush(

                pg.mkBrush(

                    255,

                    140,

                    0,

                    220

                )

            )

            self.plot_widget.addItem(circle)


            ##################################################
            # Obstacle Label
            ##################################################

            label = pg.TextItem(
                html=f"""
                <div style="
                color:white;
                background-color:black;
                font-size:10pt;
                font-weight:bold;
                padding:2px;
                ">
                {obs["name"]}
                </div>
                """
            )

            label.setPos(x, y)

            self.plot_widget.addItem(label)

            ##################################################
            # Motion Arrow
            ##################################################

            if "vx" in obs and "vy" in obs:

                arrow = pg.ArrowItem(
                    angle=np.degrees(
                        np.arctan2(
                            obs["vy"],
                            obs["vx"]
                        )
                    ),
                    tipAngle=30,
                    headLen=18,
                    tailLen=25,
                    brush=(0,255,0)
                )

                arrow.setPos(x, y)

                self.plot_widget.addItem(arrow)

            ##################################################
            # Future Position
            ##################################################

            future_x, future_y = self.sonar.predict_position(
                obs,
                future_steps=30
            )

            future = pg.ScatterPlotItem(
                [future_x],
                [future_y],
                symbol='x',
                size=14,
                pen=pg.mkPen(
                    color=(255,0,255),
                    width=3
                )
            )

            self.plot_widget.addItem(future)

            ##################################################
            # Future Position Label
            ##################################################

            future_label = pg.TextItem(
                "Future",
                color=(255,0,255)
            )

            future_label.setPos(
                future_x,
                future_y
            )

            self.plot_widget.addItem(
                future_label
            )

            ##################################################
            # Collision Detection
            ##################################################

            distance = np.min(

                np.sqrt(

                    (safe[:,0]-x)**2 +

                    (safe[:,1]-y)**2

                )

            )

            if distance < r + 0.03:

                collision = True

        ##################################################
        # Status
        ##################################################

        if collision:

            self.status.setText(
                "⚠ WARNING : Collision Risk Detected"
            )

            self.status.setStyleSheet(
                """
                color:red;
                font-size:13pt;
                font-weight:bold;
                """
            )

        else:

            self.status.setText(
                "✓ Safe Navigation"
            )

            self.status.setStyleSheet(
                """
                color:lime;
                font-size:13pt;
                font-weight:bold;
                """
            )

    ######################################################
    # Animation
    ######################################################

    def animate(self):

        # Move obstacles
        self.sonar.update_obstacles()

        # Draw updated navigation
        self.plot_routes()


##########################################################
# Main
##########################################################

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = NavigationGUI()

    window.show()

    sys.exit(app.exec_())
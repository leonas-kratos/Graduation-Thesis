"""Convert Web viewer geometry to ROS coordinates without changing mapping."""
from lidar_core import laser_scan_fields


def ros_scan_fields(points):
    # Sensor angles increase clockwise; ROS angles increase counterclockwise.
    return laser_scan_fields([(-angle, distance) for angle, distance in points])


def ros_grid_fields(values):
    # Web rows decrease X and columns decrease Y; transpose and reverse both
    # axes to get ROS rows increasing Y and columns increasing X.
    width, height = values['width'], values['height']
    source = values['data']
    data = [source[row * width + col]
            for col in range(width - 1, -1, -1)
            for row in range(height - 1, -1, -1)]
    return dict(values, width=height, height=width, data=data)

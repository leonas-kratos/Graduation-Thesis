"""Exact nearest-segment distances in the same units as the input coordinates."""
import numpy as np


def project_to_polyline(points, polyline):
    points = np.asarray(points, dtype=float)
    polyline = np.asarray(polyline, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or polyline.ndim != 2 or polyline.shape[1] != 2 or len(polyline) < 2:
        raise ValueError('Expected (N,2) points and at least two polyline vertices')
    best = np.full(len(points), np.inf)
    nearest = np.empty_like(points)
    edge_index = np.zeros(len(points), dtype=int)
    for i, (a, b) in enumerate(zip(polyline[:-1], polyline[1:])):
        ab = b-a
        t = np.clip(((points-a) @ ab)/max(1e-9, ab @ ab), 0., 1.)
        projection = a+t[:, None]*ab
        distance = np.linalg.norm(points-projection, axis=1)
        improve = distance < best
        best[improve] = distance[improve]
        nearest[improve] = projection[improve]
        edge_index[improve] = i
    return best, nearest, points-nearest, edge_index

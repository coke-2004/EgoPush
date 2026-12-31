"""Estimate fixed extrinsics from surveyed target corners and registered RGB-D."""
import argparse
import json
from pathlib import Path
import numpy as np


def points(rows, intrinsics):
    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or values.shape[1] != 6 or not np.isfinite(values).all():
        raise ValueError("Each row must contain finite u, v, axial depth in m, base x, y, z in m")
    u,v,z = values[:, :3].T
    fx,fy,cx,cy = intrinsics
    if np.any(z <= 0) or min(fx, fy) <= 0:
        raise ValueError("Depth and focal lengths must be positive")
    return np.column_stack(((u-cx)*z/fx, (v-cy)*z/fy, z)), values[:, 3:]


def renderer_geometry(calibration, camera):
    """Return base-frame translation and renderer-axis rotation for the perception API."""
    if calibration["camera"] != camera:
        raise ValueError(f"Calibration belongs to {calibration['camera']}, expected {camera}")
    transform = np.asarray(calibration["T_base_optical"], dtype=float)
    if transform.shape != (4,4) or not np.isfinite(transform).all():
        raise ValueError("Invalid homogeneous camera transform")
    rotation = transform[:3,:3]
    if (not np.allclose(transform[3], [0,0,0,1]) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or
            not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)):
        raise ValueError("Expected a proper rigid transform in metres")
    return transform[:3,3].copy(), rotation @ np.diag([1.,-1.,-1.])


def estimate(data):
    camera, base = points(data["fit"], data["K"])
    check_camera, check_base = points(data["holdout"], data["K"])
    if len(camera) < 6 or len(check_camera) < 3:
        raise ValueError("Provide at least six fit corners and three independent check corners")
    x, y = camera-camera.mean(0), base-base.mean(0)
    if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 2:
        raise ValueError("Collinear corners cannot resolve rotation")
    u, _, vt = np.linalg.svd(x.T @ y)
    rotation = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    translation = base.mean(0) - rotation @ camera.mean(0)
    transform = np.eye(4)
    transform[:3,:3], transform[:3,3] = rotation, translation
    def errors(a, b):
        distance = np.linalg.norm(a @ rotation.T + translation - b, axis=1)*100
        return {"rmse_cm":float(np.sqrt(np.mean(distance**2))), "max_cm":float(distance.max())}
    return {"camera":data["camera"], "T_base_optical":transform.tolist(),
            "fit":errors(camera, base), "holdout":errors(check_camera, check_base)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = estimate(json.loads(args.observations.read_text()))
    args.output.write_text(json.dumps(result, indent=2)+"\n")

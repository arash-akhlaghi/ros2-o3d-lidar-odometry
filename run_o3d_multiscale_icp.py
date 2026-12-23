#!/usr/bin/env python3
"""Offline ROS 2 MCAP LiDAR Odometry & Static Mapping via Multi-Scale Point-to-Plane ICP.

Reads a recorded ROS 2 bag directly from disk (no live ``ros2 bag play`` required)
and exports:
  - ``trajectory_tum.txt`` : 6-DoF LiDAR trajectory in TUM format (for evo / SLAM benchmarking)
  - ``static_map.pcd``     : Global 3D point cloud map with sensor-oriented surface normals
  - ``rviz_bag/``          : Playable ROS 2 MCAP bag containing /tf, odometry, path, scan, and map

Key Pipeline Features:
  - Auto-detects ``sensor_msgs/msg/PointCloud2`` and ``livox_ros_driver2/msg/CustomMsg``
    (with automatic ``rosbags`` fallback when ``livox_ros_driver2`` is not installed).
  - Filters Livox multi-return / edge noise points using ``tag == 0``.
  - Performs LiDAR-only constant-velocity motion compensation warped to scan midpoint
    (``alpha - 0.5``) to avoid feedback oscillation and preserve zero mean pose shift.
  - Estimates sensor-oriented surface normals per scan on CPU so multi-scale voxel
    downsampling never cancels opposing normal directions.
  - Runs coarse-to-fine Open3D Tensor Point-to-Plane ICP with Huber robust kernel on
    CUDA (or CPU) while fusing the global map in host RAM to avoid GPU VRAM exhaustion.
  - Applies registration quality gating with high-confidence re-lock and velocity damping.
  - Strips transient moving objects from the exported map via temporal voxel persistence.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import rosbag2_py
from builtin_interfaces.msg import Time as RosTime
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage


# ---------------------------------------------------------------------------
# Default Multi-Scale ICP Pyramid Schedule (Coarse -> Medium -> Fine)
# ---------------------------------------------------------------------------

ICP_VOXEL_SIZES: Tuple[float, ...] = (0.25, 0.10, 0.04)      # meters
ICP_MAX_CORR_DISTS: Tuple[float, ...] = (0.60, 0.25, 0.10)   # meters
ICP_MAX_ITERS: Tuple[int, ...] = (15, 20, 30)
ICP_REL_TOLERANCES: Tuple[float, ...] = (1e-5, 1e-6, 1e-6)
HUBER_DELTA: float = 0.10                                    # meters


# ---------------------------------------------------------------------------
# SE(3) Geometry & Motion-Compensation Helpers
# ---------------------------------------------------------------------------

def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion ``[qx, qy, qz, qw]``."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return q / np.linalg.norm(q)


def rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Compute the SO(3) logarithm map: 3x3 rotation matrix -> axis-angle vector (rad)."""
    cos_theta = np.clip((float(np.trace(R)) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-7:
        return np.zeros(3, dtype=np.float64)
    w = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    return w * (theta / (2.0 * np.sin(theta)))


def is_valid_se3(T: np.ndarray) -> bool:
    """Verify that ``T`` is a finite, proper 4x4 SE(3) rigid transformation matrix."""
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    R = T[:3, :3]
    ortho_err = np.linalg.norm(R.T @ R - np.eye(3))
    det_err = abs(float(np.linalg.det(R)) - 1.0)
    bottom_err = np.linalg.norm(T[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))
    return bool(ortho_err < 1e-3 and det_err < 1e-3 and bottom_err < 1e-3)


def pose_delta_metrics(T_a: np.ndarray, T_b: np.ndarray) -> Tuple[float, float]:
    """Return relative translation distance (m) and rotation angle (deg) from ``T_a`` to ``T_b``."""
    dT = np.linalg.inv(T_a) @ T_b
    trans = float(np.linalg.norm(dT[:3, 3]))
    cos_ang = np.clip((float(np.trace(dT[:3, :3])) - 1.0) * 0.5, -1.0, 1.0)
    rot_deg = float(np.degrees(np.arccos(cos_ang)))
    return trans, rot_deg


def deskew_points_constant_velocity(
    pts: np.ndarray,
    alphas: Optional[np.ndarray],
    delta_T: np.ndarray,
) -> np.ndarray:
    """Compensate intra-scan motion by warping points to scan midpoint (``alpha = 0.5``).

    Using vectorized Rodrigues rotation and linear translation derived from the previous
    inter-frame motion ``delta_T``, warping to the scan midpoint keeps zero mean shift
    and prevents velocity-estimation feedback oscillation.
    """
    if alphas is None or pts.shape[0] == 0:
        return pts

    rotvec = rotmat_to_rotvec(delta_T[:3, :3])
    trans = delta_T[:3, 3]
    theta = float(np.linalg.norm(rotvec))

    if theta < 1e-5 and float(np.linalg.norm(trans)) < 1e-4:
        return pts

    a = (alphas.astype(np.float64) - 0.5)[:, None]
    p = pts.astype(np.float64)

    if theta >= 1e-5:
        axis = rotvec / theta
        angles = a * theta
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        k_cross_p = np.cross(axis, p)
        k_dot_p = (p @ axis)[:, None]
        p_rot = p * cos_a + k_cross_p * sin_a + axis[None, :] * (k_dot_p * (1.0 - cos_a))
    else:
        p_rot = p

    p_deskew = p_rot + a * trans[None, :]
    return p_deskew.astype(np.float32)


def damp_delta_T(delta_T: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """Scale down a relative SE(3) motion estimate in Lie algebra after a rejected frame."""
    rotvec = rotmat_to_rotvec(delta_T[:3, :3]) * factor
    theta = float(np.linalg.norm(rotvec))
    T_out = np.eye(4, dtype=np.float64)
    if theta >= 1e-7:
        k = rotvec / theta
        K = np.array(
            [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
            dtype=np.float64,
        )
        T_out[:3, :3] = np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
    T_out[:3, 3] = delta_T[:3, 3] * factor
    return T_out


# ---------------------------------------------------------------------------
# ROS 2 Message Decoding & Encoding Helpers
# ---------------------------------------------------------------------------

def detect_time_field(msg: PointCloud2) -> Optional[str]:
    """Auto-detect the per-point timestamp field name in a ``PointCloud2`` message."""
    names = {f.name for f in msg.fields}
    for candidate in ("timestamp", "t", "time", "offset_time"):
        if candidate in names:
            return candidate
    return None


def extract_from_pc2(
    msg: PointCloud2,
    time_field: Optional[str],
    min_range: float,
    max_range: float,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extract tag- and range-filtered ``(N, 3)`` float32 points and normalized ``[0, 1]`` timestamps."""
    has_tag = any(f.name == "tag" for f in msg.fields)
    fields = ["x", "y", "z"]
    if time_field:
        fields.append(time_field)
    if has_tag:
        fields.append("tag")

    raw = pc2.read_points(msg, field_names=tuple(fields), skip_nans=False)
    arr = np.asarray(raw)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float32), None

    if arr.dtype.names is not None:
        pts = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32, copy=False)
        ts = np.asarray(arr[time_field], dtype=np.float64) if time_field else None
        tags = np.asarray(arr["tag"]) if has_tag else None
    else:
        arr2d = arr.reshape(-1, len(fields))
        pts = arr2d[:, :3].astype(np.float32, copy=False)
        idx = 3
        ts = arr2d[:, idx].astype(np.float64, copy=False) if time_field else None
        if time_field:
            idx += 1
        tags = arr2d[:, idx] if has_tag else None

    mask = np.isfinite(pts).all(axis=1)
    if ts is not None:
        mask &= np.isfinite(ts)
    if tags is not None:
        # Keep only valid primary returns (Livox tag == 0 filters edge/dust noise).
        mask &= (tags == 0)

    pts = pts[mask]
    if ts is not None:
        ts = ts[mask]

    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32), None

    r2 = np.sum(pts * pts, axis=1)
    rmask = (r2 >= min_range * min_range) & (r2 <= max_range * max_range)
    pts = pts[rmask]
    if ts is None:
        return pts, None

    ts = ts[rmask]
    if ts.size == 0:
        return pts, None

    t_min = float(np.min(ts))
    t_max = float(np.max(ts))
    span = t_max - t_min
    alphas = np.clip((ts - t_min) / span, 0.0, 1.0) if span > 0.0 else None
    return pts, alphas


def extract_from_livox_custom(
    msg,
    min_range: float,
    max_range: float,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extract tag- and range-filtered points and normalized timestamps from Livox ``CustomMsg``."""
    n = len(msg.points)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32), None

    pts = np.empty((n, 3), dtype=np.float32)
    ts = np.empty(n, dtype=np.float64)
    tags = np.empty(n, dtype=np.uint8)
    for i, p in enumerate(msg.points):
        pts[i, 0] = p.x
        pts[i, 1] = p.y
        pts[i, 2] = p.z
        ts[i] = float(p.offset_time)
        tags[i] = getattr(p, "tag", 0)

    mask = np.isfinite(pts).all(axis=1) & (tags == 0)
    r2 = np.sum(pts * pts, axis=1)
    mask &= (r2 >= min_range * min_range) & (r2 <= max_range * max_range)
    pts = pts[mask]
    ts = ts[mask]
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32), None

    t_min = float(np.min(ts))
    span = float(np.max(ts)) - t_min
    alphas = np.clip((ts - t_min) / span, 0.0, 1.0) if span > 0.0 else None
    return pts, alphas


def make_pc2_msg(pts: np.ndarray, frame_id: str, stamp: RosTime) -> PointCloud2:
    """Create a compact XYZ float32 ``PointCloud2`` message for RViz2 visualization."""
    header = Header(stamp=stamp, frame_id=frame_id)
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    return pc2.create_cloud(header, fields, np.ascontiguousarray(pts, dtype=np.float32))


def make_topic_metadata(topic_id: int, name: str, msg_type: str) -> rosbag2_py.TopicMetadata:
    """Build ``TopicMetadata`` across ROS 2 Humble / Iron / Jazzy ``rosbag2_py`` APIs."""
    kwargs = dict(name=name, type=msg_type, serialization_format="cdr")
    if hasattr(rosbag2_py.TopicMetadata, "id"):
        kwargs["id"] = topic_id
    return rosbag2_py.TopicMetadata(**kwargs)


# ---------------------------------------------------------------------------
# Open3D Point Cloud, Global Map & Temporal Persistence Filter Helpers
# ---------------------------------------------------------------------------

def make_tensor_pcd(
    pts_f32: np.ndarray,
    device: o3d.core.Device,
    normals_f32: Optional[np.ndarray] = None,
) -> o3d.t.geometry.PointCloud:
    """Construct an Open3D Tensor ``PointCloud`` on the requested CPU or CUDA device."""
    pcd = o3d.t.geometry.PointCloud(device)
    pcd.point.positions = o3d.core.Tensor(
        np.ascontiguousarray(pts_f32, dtype=np.float32),
        dtype=o3d.core.Dtype.Float32,
        device=device,
    )
    if normals_f32 is not None:
        pcd.point.normals = o3d.core.Tensor(
            np.ascontiguousarray(normals_f32, dtype=np.float32),
            dtype=o3d.core.Dtype.Float32,
            device=device,
        )
    return pcd


def estimate_sensor_oriented_normals(
    pts_sensor: np.ndarray,
    voxel_size: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate normals in the sensor frame and orient all vectors toward sensor origin ``[0, 0, 0]``.

    Consistent sensor-facing orientation prevents opposing normals from cancelling out
    when voxel-averaging across coarse multi-scale ICP pyramid levels.
    """
    cpu_dev = o3d.core.Device("CPU:0")
    pcd = make_tensor_pcd(pts_sensor, cpu_dev)
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd.estimate_normals(max_nn=25, radius=max(0.30, voxel_size * 7.5))

    p = pcd.point.positions.numpy()
    n = pcd.point.normals.numpy()

    norms = np.linalg.norm(n, axis=1)
    valid = norms > 0.5
    p = p[valid]
    n = n[valid] / norms[valid, None]

    # Flip normals pointing away from the sensor origin [0, 0, 0].
    flip = np.sum(n * (-p), axis=1) < 0.0
    n[flip] *= -1.0
    return p.astype(np.float32), n.astype(np.float32)


def fuse_into_global_map(
    global_pts: Optional[np.ndarray],
    global_normals: Optional[np.ndarray],
    new_pts_world: np.ndarray,
    new_normals_world: np.ndarray,
    map_voxel: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Voxel-fuse a new keyframe into the global map on CPU RAM to prevent GPU VRAM exhaustion."""
    if global_pts is None or global_normals is None:
        comb_p = new_pts_world
        comb_n = new_normals_world
    else:
        comb_p = np.vstack((global_pts, new_pts_world))
        comb_n = np.vstack((global_normals, new_normals_world))

    cpu_dev = o3d.core.Device("CPU:0")
    pcd = make_tensor_pcd(comb_p, cpu_dev, comb_n)
    pcd = pcd.voxel_down_sample(map_voxel)

    p = pcd.point.positions.numpy()
    n = pcd.point.normals.numpy()
    norms = np.linalg.norm(n, axis=1)
    valid = norms > 0.3
    p = p[valid].astype(np.float32)
    n = (n[valid] / norms[valid, None]).astype(np.float32)
    return p, n


def extract_local_submap(
    global_pts: np.ndarray,
    global_normals: np.ndarray,
    center_xyz: np.ndarray,
    radius: float,
    device: o3d.core.Device,
) -> o3d.t.geometry.PointCloud:
    """Crop the global map to a local sphere around the predicted pose and upload to ICP device."""
    diff = global_pts - center_xyz.astype(np.float32)[None, :]
    r2 = np.sum(diff * diff, axis=1)
    mask = r2 <= (radius * radius)
    if int(np.count_nonzero(mask)) >= 500:
        return make_tensor_pcd(global_pts[mask], device, global_normals[mask])
    return make_tensor_pcd(global_pts, device, global_normals)


def _pack_voxel_keys(pts_world: np.ndarray, dyn_voxel: float) -> np.ndarray:
    """Pack 3D integer voxel coordinates into 60-bit keys (20 bits/axis, +/-524k voxels)."""
    keys = np.floor(pts_world / dyn_voxel).astype(np.int64) + (1 << 19)
    keys = np.clip(keys, 0, (1 << 20) - 1)
    return (keys[:, 0] << 40) | (keys[:, 1] << 20) | keys[:, 2]


def update_voxel_stats(
    voxel_stats: Dict[int, List[float]],
    pts_world: np.ndarray,
    t_sec: float,
    dyn_voxel: float,
) -> None:
    """Update per-voxel keyframe hit count and ``[first_seen, last_seen]`` timestamps."""
    if pts_world is None or pts_world.shape[0] == 0:
        return
    packed = _pack_voxel_keys(pts_world, dyn_voxel)
    for key in np.unique(packed).tolist():
        st = voxel_stats.get(key)
        if st is None:
            voxel_stats[key] = [1, t_sec, t_sec]
        else:
            st[0] += 1
            if t_sec < st[1]:
                st[1] = t_sec
            if t_sec > st[2]:
                st[2] = t_sec


def filter_dynamic_map(
    pts: Optional[np.ndarray],
    normals: Optional[np.ndarray],
    voxel_stats: Dict[int, List[float]],
    dyn_voxel: float,
    min_hits: int,
    min_span: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Retain only static points observed across ``>= min_hits`` keyframes spanning ``>= min_span`` s."""
    if pts is None or normals is None or pts.shape[0] == 0:
        return pts, normals
    packed = _pack_voxel_keys(pts, dyn_voxel)
    keep = np.zeros(packed.shape[0], dtype=bool)
    for i, key in enumerate(packed.tolist()):
        st = voxel_stats.get(key)
        if st is not None and st[0] >= min_hits and (st[2] - st[1]) >= min_span:
            keep[i] = True
    return pts[keep], normals[keep]


def count_correspondences(reg_result) -> int:
    """Extract the valid correspondence count safely across Open3D versions."""
    if not hasattr(reg_result, "correspondence_set"):
        return -1
    cs = reg_result.correspondence_set.cpu().numpy()
    if cs.ndim == 1:
        return int(np.count_nonzero(cs >= 0))
    return int(cs.shape[0])


# ---------------------------------------------------------------------------
# CLI & Main Processing Pipeline
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline ROS 2 MCAP LiDAR Odometry & Static Mapping using "
            "Deskewed Multi-Scale Point-to-Plane ICP (Open3D Tensor)."
        )
    )

    # I/O arguments
    parser.add_argument("--bag", required=True, help="Path to input ROS 2 bag directory")
    parser.add_argument("--out-dir", required=True, help="Output directory for trajectory, PCD map, and RViz bag")
    parser.add_argument("--topic", default="/livox/lidar", help="Input LiDAR topic name (default: /livox/lidar)")
    parser.add_argument("--storage-id", default="mcap", help="ROS 2 bag storage backend (default: mcap)")
    parser.add_argument("--odom-frame", default="odom", help="World/odometry TF frame ID (default: odom)")
    parser.add_argument("--map-name", default="static_map.pcd", help="Output PCD filename (default: static_map.pcd)")
    parser.add_argument("--traj-name", default="lidar_reference_tum.txt", help="Output TUM trajectory filename")
    parser.add_argument("--no-rviz-bag", action="store_true", help="Skip exporting the playable RViz2 MCAP bag")

    # Sensor filtering & mapping parameters
    parser.add_argument("--min-range", type=float, default=0.60, help="Minimum LiDAR range in meters (default: 0.60)")
    parser.add_argument("--max-range", type=float, default=20.0, help="Maximum LiDAR range in meters (default: 20.0)")
    parser.add_argument("--map-voxel", type=float, default=0.04, help="Global map voxel size in meters (default: 0.04)")
    parser.add_argument("--submap-radius", type=float, default=8.0, help="Local submap crop radius in meters (default: 8.0)")
    parser.add_argument("--keyframe-dist", type=float, default=0.25, help="Min translation (m) between keyframes (default: 0.25)")
    parser.add_argument("--keyframe-rot", type=float, default=8.0, help="Min rotation (deg) between keyframes (default: 8.0)")
    parser.add_argument("--scan-period", type=float, default=0.10, help="LiDAR scan duration in seconds for midpoint timestamp shift (default: 0.10)")
    parser.add_argument("--no-deskew", action="store_true", help="Disable constant-velocity intra-scan deskewing")

    # Registration quality gating thresholds
    parser.add_argument("--min-fitness", type=float, default=0.35, help="Minimum acceptable ICP fitness (default: 0.35)")
    parser.add_argument("--max-rmse", type=float, default=0.07, help="Maximum acceptable inlier RMSE in meters (default: 0.07)")
    parser.add_argument("--min-corr", type=int, default=150, help="Minimum valid correspondences at finest scale (default: 150)")
    parser.add_argument("--max-step-trans", type=float, default=1.20, help="Max allowed single-frame jump in meters (default: 1.20)")
    parser.add_argument("--max-step-rot", type=float, default=40.0, help="Max allowed single-frame rotation in degrees (default: 40.0)")

    # Temporal persistence dynamic-object filter
    parser.add_argument("--dyn-voxel", type=float, default=0.10, help="Voxel size (m) for temporal persistence tracking (default: 0.10)")
    parser.add_argument("--dyn-min-hits", type=int, default=3, help="Min keyframes a voxel must appear in (default: 3)")
    parser.add_argument("--dyn-min-span", type=float, default=2.0, help="Min persistence duration (s) to keep a voxel (default: 2.0)")
    parser.add_argument("--no-dyn-filter", action="store_true", help="Disable temporal dynamic-object map filtering")

    # Visualization & compute device
    parser.add_argument("--map-pub-every", type=int, default=100, help="Write /icp/map to RViz bag every N frames (default: 100)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution for ICP even when CUDA is available")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rviz_bag_dir = out_dir / "rviz_bag"

    use_cuda = (not args.cpu) and o3d.core.cuda.is_available()
    device = o3d.core.Device("CUDA:0" if use_cuda else "CPU:0")
    print(f"[INFO] Open3D {o3d.__version__} | ICP Device: {device} | Map Fusion: CPU:0")

    # Open input ROS 2 bag and verify topic type
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=args.bag, storage_id=args.storage_id),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if args.topic not in topic_types:
        raise RuntimeError(f"Topic '{args.topic}' not found. Available topics: {list(topic_types.keys())}")

    msg_type_str = topic_types[args.topic]
    print(f"[INFO] Input bag topic '{args.topic}' has type: {msg_type_str}")

    CustomMsgCls = None
    rosbags_reader = None
    if msg_type_str == "sensor_msgs/msg/PointCloud2":
        mode = "pc2"
    elif msg_type_str.endswith("/CustomMsg"):
        mode = "livox_custom"
        try:
            from livox_ros_driver2.msg import CustomMsg as CustomMsgCls
        except ImportError:
            from rosbags.highlevel import AnyReader
            rosbags_reader = AnyReader([Path(args.bag)])
            rosbags_reader.open()
            print("[INFO] livox_ros_driver2 not found -> using rosbags deserializer for CustomMsg")
    else:
        raise RuntimeError(f"Unsupported LiDAR message type: {msg_type_str}")

    reader.set_filter(rosbag2_py.StorageFilter(topics=[args.topic]))

    # Optionally open RViz2 output bag (zstd_fast compressed MCAP)
    writer = None
    if not args.no_rviz_bag:
        if rviz_bag_dir.exists():
            shutil.rmtree(rviz_bag_dir)
        writer = rosbag2_py.SequentialWriter()
        out_storage = rosbag2_py.StorageOptions(uri=str(rviz_bag_dir), storage_id="mcap")
        if hasattr(out_storage, "storage_preset_profile"):
            out_storage.storage_preset_profile = "zstd_fast"
        writer.open(out_storage, rosbag2_py.ConverterOptions("cdr", "cdr"))
        writer.create_topic(make_topic_metadata(0, "/tf", "tf2_msgs/msg/TFMessage"))
        writer.create_topic(make_topic_metadata(1, "/icp/odometry", "nav_msgs/msg/Odometry"))
        writer.create_topic(make_topic_metadata(2, "/icp/path", "nav_msgs/msg/Path"))
        writer.create_topic(make_topic_metadata(3, "/icp/scan", "sensor_msgs/msg/PointCloud2"))
        writer.create_topic(make_topic_metadata(4, "/icp/map", "sensor_msgs/msg/PointCloud2"))

    # Configure hierarchical multi-scale Point-to-Plane ICP with Huber loss
    treg = o3d.t.pipelines.registration
    voxel_sizes = o3d.utility.DoubleVector(list(ICP_VOXEL_SIZES))
    max_corr_dists = o3d.utility.DoubleVector(list(ICP_MAX_CORR_DISTS))
    criteria_list = [
        treg.ICPConvergenceCriteria(relative_fitness=tol, relative_rmse=tol, max_iteration=iters)
        for tol, iters in zip(ICP_REL_TOLERANCES, ICP_MAX_ITERS)
    ]
    robust_kernel = treg.robust_kernel.RobustKernel(
        treg.robust_kernel.RobustKernelMethod.HuberLoss, HUBER_DELTA
    )
    estimation = treg.TransformationEstimationPointToPlane(robust_kernel)

    # Pipeline state
    odom_frame = args.odom_frame
    lidar_frame = "lidar_frame"
    time_field: Optional[str] = None
    time_field_checked = False
    deskew_active = False

    T_curr = np.eye(4, dtype=np.float64)
    T_prev = np.eye(4, dtype=np.float64)
    T_last_kf = np.eye(4, dtype=np.float64)
    delta_T = np.eye(4, dtype=np.float64)

    global_pts: Optional[np.ndarray] = None
    global_normals: Optional[np.ndarray] = None
    voxel_stats: Dict[int, List[float]] = {}
    tum_lines: List[str] = []
    nav_path = NavPath()
    nav_path.header.frame_id = odom_frame

    total_distance = 0.0
    fitness_list: List[float] = []
    rmse_list: List[float] = []
    frame_idx = 0
    keyframe_count = 0
    rejected_count = 0
    last_stamp: Optional[RosTime] = None
    last_bag_ns = 0
    t_start = time.perf_counter()

    try:
        while reader.has_next():
            _, raw_data, bag_t_ns = reader.read_next()

            if mode == "pc2":
                msg = deserialize_message(raw_data, PointCloud2)
                if not time_field_checked:
                    time_field = detect_time_field(msg)
                    time_field_checked = True
                    field_summary = [(f.name, f.datatype) for f in msg.fields]
                    print(f"[INFO] PointCloud2 fields: {field_summary}")
                    if time_field and not args.no_deskew:
                        deskew_active = True
                        print(f"[INFO] Per-point timestamp field '{time_field}' detected -> Midpoint deskewing ENABLED")
                    else:
                        print("[INFO] No per-point timestamp field (or --no-deskew set) -> Deskewing DISABLED")
                pts_raw, alphas = extract_from_pc2(msg, time_field, args.min_range, args.max_range)
            else:
                if rosbags_reader is not None:
                    msg = rosbags_reader.deserialize(bytes(raw_data), msg_type_str)
                else:
                    msg = deserialize_message(raw_data, CustomMsgCls)
                if not time_field_checked:
                    time_field_checked = True
                    deskew_active = not args.no_deskew
                    print(f"[INFO] Livox CustomMsg detected -> Midpoint deskewing {'ENABLED' if deskew_active else 'DISABLED'}")
                pts_raw, alphas = extract_from_livox_custom(msg, args.min_range, args.max_range)

            if msg.header.frame_id:
                lidar_frame = msg.header.frame_id
            if pts_raw.shape[0] < 300:
                continue

            # Convert header stamp to a standard rclpy RosTime (required when using rosbags fallback)
            raw_stamp = msg.header.stamp
            t_sec = raw_stamp.sec + raw_stamp.nanosec * 1e-9
            if t_sec <= 0.0:
                t_sec = bag_t_ns * 1e-9
                stamp = RosTime(sec=int(bag_t_ns // 1_000_000_000), nanosec=int(bag_t_ns % 1_000_000_000))
            else:
                stamp = RosTime(sec=int(raw_stamp.sec), nanosec=int(raw_stamp.nanosec))
            last_stamp = stamp
            last_bag_ns = bag_t_ns

            if frame_idx == 0:
                T_curr = np.eye(4, dtype=np.float64)
                T_prev = T_curr.copy()
                T_last_kf = T_curr.copy()
                pts_use = pts_raw

                p0, n0 = estimate_sensor_oriented_normals(pts_use, args.map_voxel)
                global_pts, global_normals = fuse_into_global_map(None, None, p0, n0, args.map_voxel)
                update_voxel_stats(voxel_stats, p0, t_sec, args.dyn_voxel)
                keyframe_count = 1
                fitness_list.append(1.0)
                rmse_list.append(0.0)
            else:
                # 1) Constant-velocity pose prediction + midpoint LiDAR-only deskewing
                T_init = T_prev @ delta_T
                if deskew_active and alphas is not None:
                    pts_use = deskew_points_constant_velocity(pts_raw, alphas, delta_T)
                else:
                    pts_use = pts_raw

                # 2) Extract local spherical submap around predicted pose and upload to ICP device
                target_submap = extract_local_submap(
                    global_pts, global_normals, T_init[:3, 3], args.submap_radius, device
                )
                source_pcd = make_tensor_pcd(pts_use, device)

                # 3) Coarse-to-fine Point-to-Plane ICP
                reg = treg.multi_scale_icp(
                    source_pcd,
                    target_submap,
                    voxel_sizes,
                    criteria_list,
                    max_corr_dists,
                    o3d.core.Tensor(T_init, dtype=o3d.core.Dtype.Float64),
                    estimation,
                )

                T_cand = reg.transformation.cpu().numpy()
                fitness = float(reg.fitness)
                rmse = float(reg.inlier_rmse)
                corr_cnt = count_correspondences(reg)

                # Release GPU tensor references and periodically clear Open3D's CUDA memory pool
                del source_pcd, target_submap, reg
                if use_cuda and frame_idx % 20 == 0:
                    o3d.core.cuda.release_cache()

                # 4) Registration quality gating (with high-confidence re-lock)
                se3_ok = is_valid_se3(T_cand)
                step_trans, step_rot = pose_delta_metrics(T_prev, T_cand) if se3_ok else (999.0, 999.0)
                corr_ok = (corr_cnt < 0) or (corr_cnt >= args.min_corr)
                high_conf_relock = se3_ok and fitness >= 0.70 and rmse <= 0.045 and corr_ok
                accepted = high_conf_relock or (
                    se3_ok
                    and fitness >= args.min_fitness
                    and rmse <= args.max_rmse
                    and corr_ok
                    and step_trans <= args.max_step_trans
                    and step_rot <= args.max_step_rot
                )

                if accepted:
                    T_curr = T_cand
                    delta_T = np.linalg.inv(T_prev) @ T_curr
                    total_distance += step_trans
                    fitness_list.append(fitness)
                    rmse_list.append(rmse)

                    # Fuse keyframe into global map and update temporal persistence stats
                    kf_dist, kf_rot = pose_delta_metrics(T_last_kf, T_curr)
                    if frame_idx < 5 or kf_dist >= args.keyframe_dist or kf_rot >= args.keyframe_rot:
                        p_s, n_s = estimate_sensor_oriented_normals(pts_use, args.map_voxel)
                        R_curr = T_curr[:3, :3].astype(np.float32)
                        t_curr = T_curr[:3, 3].astype(np.float32)
                        p_w = p_s @ R_curr.T + t_curr
                        n_w = n_s @ R_curr.T
                        global_pts, global_normals = fuse_into_global_map(
                            global_pts, global_normals, p_w, n_w, args.map_voxel
                        )
                        update_voxel_stats(voxel_stats, p_w, t_sec, args.dyn_voxel)
                        T_last_kf = T_curr.copy()
                        keyframe_count += 1
                else:
                    rejected_count += 1
                    T_curr = T_init
                    delta_T = damp_delta_T(delta_T, factor=0.5)
                    print(
                        f"[WARN] Frame {frame_idx} REJECTED (skipped map update): "
                        f"se3={se3_ok} fit={fitness:.3f} rmse={rmse:.4f} corr={corr_cnt} "
                        f"d_trans={step_trans:.3f}m d_rot={step_rot:.1f}deg"
                    )

                T_prev = T_curr.copy()

            # Record TUM trajectory entry (shifted by +0.5 * scan_period when midpoint deskewing is active)
            t_tum = t_sec + (0.5 * args.scan_period if deskew_active else 0.0)
            t_vec = T_curr[:3, 3]
            q_xyzw = rotmat_to_quat_xyzw(T_curr[:3, :3])
            tum_lines.append(
                f"{t_tum:.9f} {t_vec[0]:.6f} {t_vec[1]:.6f} {t_vec[2]:.6f} "
                f"{q_xyzw[0]:.6f} {q_xyzw[1]:.6f} {q_xyzw[2]:.6f} {q_xyzw[3]:.6f}\n"
            )

            # Write RViz2 visualization topics
            if writer is not None:
                tf_stamped = TransformStamped()
                tf_stamped.header.stamp = stamp
                tf_stamped.header.frame_id = odom_frame
                tf_stamped.child_frame_id = lidar_frame
                tf_stamped.transform.translation.x = float(t_vec[0])
                tf_stamped.transform.translation.y = float(t_vec[1])
                tf_stamped.transform.translation.z = float(t_vec[2])
                tf_stamped.transform.rotation.x = float(q_xyzw[0])
                tf_stamped.transform.rotation.y = float(q_xyzw[1])
                tf_stamped.transform.rotation.z = float(q_xyzw[2])
                tf_stamped.transform.rotation.w = float(q_xyzw[3])
                writer.write("/tf", serialize_message(TFMessage(transforms=[tf_stamped])), bag_t_ns)

                odom_msg = Odometry()
                odom_msg.header.stamp = stamp
                odom_msg.header.frame_id = odom_frame
                odom_msg.child_frame_id = lidar_frame
                odom_msg.pose.pose.position.x = float(t_vec[0])
                odom_msg.pose.pose.position.y = float(t_vec[1])
                odom_msg.pose.pose.position.z = float(t_vec[2])
                odom_msg.pose.pose.orientation.x = float(q_xyzw[0])
                odom_msg.pose.pose.orientation.y = float(q_xyzw[1])
                odom_msg.pose.pose.orientation.z = float(q_xyzw[2])
                odom_msg.pose.pose.orientation.w = float(q_xyzw[3])
                writer.write("/icp/odometry", serialize_message(odom_msg), bag_t_ns)

                pose_st = PoseStamped()
                pose_st.header.stamp = stamp
                pose_st.header.frame_id = odom_frame
                pose_st.pose = odom_msg.pose.pose
                nav_path.header.stamp = stamp
                nav_path.poses.append(pose_st)
                writer.write("/icp/path", serialize_message(nav_path), bag_t_ns)

                scan_vis = make_tensor_pcd(pts_use, o3d.core.Device("CPU:0")).voxel_down_sample(0.06)
                writer.write(
                    "/icp/scan",
                    serialize_message(make_pc2_msg(scan_vis.point.positions.numpy(), lidar_frame, stamp)),
                    bag_t_ns,
                )

                if frame_idx % args.map_pub_every == 0:
                    if args.no_dyn_filter:
                        map_vis = global_pts
                    else:
                        map_vis, _ = filter_dynamic_map(
                            global_pts, global_normals, voxel_stats,
                            args.dyn_voxel, args.dyn_min_hits, args.dyn_min_span,
                        )
                    if map_vis is not None and map_vis.shape[0] > 0:
                        writer.write(
                            "/icp/map",
                            serialize_message(make_pc2_msg(map_vis, odom_frame, stamp)),
                            bag_t_ns,
                        )

            frame_idx += 1
            if frame_idx % 50 == 0:
                elapsed = time.perf_counter() - t_start
                print(
                    f"[Frame {frame_idx:4d}] global_map={len(global_pts):7d} | kf={keyframe_count:4d} | "
                    f"rej={rejected_count:2d} | fit={fitness_list[-1]:.3f} | rmse={rmse_list[-1]:.4f}m | "
                    f"{elapsed / frame_idx * 1000.0:.1f} ms/frame"
                )

        if frame_idx == 0:
            print("[WARN] No valid LiDAR scans with >= 300 points were found in the bag.")
            return

        # Apply final temporal persistence filter to strip dynamic trails
        raw_map_count = len(global_pts) if global_pts is not None else 0
        if global_pts is not None and not args.no_dyn_filter:
            filt_pts, filt_normals = filter_dynamic_map(
                global_pts, global_normals, voxel_stats,
                args.dyn_voxel, args.dyn_min_hits, args.dyn_min_span,
            )
            if filt_pts is not None and filt_pts.shape[0] > 0:
                global_pts, global_normals = filt_pts, filt_normals
                print(
                    f"[INFO] Dynamic filter removed {raw_map_count - len(global_pts)} moving points "
                    f"(kept {len(global_pts)} static points)"
                )
            else:
                print("[WARN] Dynamic filter removed all points; keeping unfiltered global map.")

        # Flush final static global map to RViz2 bag
        if writer is not None and global_pts is not None and global_pts.shape[0] > 0 and last_stamp is not None:
            writer.write(
                "/icp/map",
                serialize_message(make_pc2_msg(global_pts, odom_frame, last_stamp)),
                last_bag_ns + 1_000_000,
            )
    finally:
        if writer is not None:
            del writer
        if rosbags_reader is not None:
            rosbags_reader.close()

    # Export LiDAR reference trajectory (TUM format)
    tum_path = out_dir / args.traj_name
    tum_path.write_text("".join(tum_lines), encoding="utf-8")

    # Export 3D global PCD map with sensor-oriented normals
    pcd_path = out_dir / args.map_name
    final_pcd = o3d.geometry.PointCloud()
    if global_pts is not None and global_pts.shape[0] > 0:
        final_pcd.points = o3d.utility.Vector3dVector(global_pts.astype(np.float64))
        final_pcd.normals = o3d.utility.Vector3dVector(global_normals.astype(np.float64))
    o3d.io.write_point_cloud(str(pcd_path), final_pcd)

    # Print final benchmark summary
    elapsed = time.perf_counter() - t_start
    end_disp, end_rot = pose_delta_metrics(np.eye(4), T_curr)
    print("\n================ SUMMARY ================")
    print(f"Processed scans            : {frame_idx}")
    print(f"Accepted / Rejected frames : {frame_idx - rejected_count} / {rejected_count}")
    print(f"Keyframes fused into map   : {keyframe_count}")
    print(f"LiDAR-only deskewing       : {'ON (midpoint)' if deskew_active else 'OFF'}")
    print(f"Dynamic map filter         : {'OFF' if args.no_dyn_filter else f'ON (hits>={args.dyn_min_hits}, span>={args.dyn_min_span}s)'}")
    print(f"Total runtime              : {elapsed:.1f} s ({elapsed / max(frame_idx, 1) * 1000.0:.1f} ms/frame)")
    print(f"Total path length          : {total_distance:.2f} m")
    print(f"Fitness (min/mean/med)     : {np.min(fitness_list):.3f} / {np.mean(fitness_list):.3f} / {np.median(fitness_list):.3f}")
    print(f"RMSE m  (mean/med/max)     : {np.mean(rmse_list):.4f} / {np.median(rmse_list):.4f} / {np.max(rmse_list):.4f}")
    print(f"Start-to-End Displacement  : {end_disp * 100.0:.2f} cm | {end_rot:.2f} deg")
    print("  (Only interpret as loop-closure drift if you returned to the exact start pose)")
    print(f"LiDAR trajectory saved     : {tum_path}")
    print(f"3D PCD map saved           : {pcd_path} ({len(final_pcd.points)} points)")
    if not args.no_rviz_bag:
        print(f"RViz2 bag saved            : {rviz_bag_dir}")
    print("=========================================")


if __name__ == "__main__":
    main()

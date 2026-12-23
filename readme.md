# o3d-lidar-icp

**Offline ROS 2 MCAP LiDAR Odometry & Static 3D Mapping via Deskewed Multi-Scale Point-to-Plane ICP (Open3D Tensor).**

`o3d-lidar-icp` reads recorded ROS 2 bags directly from disk—without requiring live `ros2 bag play`—and produces a metric 6-DoF LiDAR trajectory in TUM format, a static 3D point cloud map (`.pcd`) with sensor-oriented surface normals, and a playable RViz2 MCAP bag for visualization.

---

## Key Features

- **Direct Offline MCAP Reading:** Reads ROS 2 bags directly via `rosbag2_py` with deterministic frame-by-frame processing and no dropped messages.
- **Broad LiDAR Message Support:** Auto-detects `sensor_msgs/msg/PointCloud2` and `livox_ros_driver2/msg/CustomMsg`. If `livox_ros_driver2` is not installed in your ROS 2 environment, it automatically falls back to `rosbags` to deserialize `CustomMsg` frames.
- **Livox Noise Filtering:** Automatically filters multi-return and edge/dust noise points (`tag == 0`) when the `tag` field is present.
- **Midpoint Constant-Velocity Deskewing:** Compensates intra-scan motion using per-point timestamps warped to the scan midpoint ($\alpha - 0.5$), preserving zero mean pose shift and preventing velocity feedback oscillation.
- **Sensor-Oriented Surface Normals:** Estimates normals per scan in the sensor frame and orients them toward the sensor origin $[0, 0, 0]$ so multi-scale voxel downsampling never cancels opposing normal directions.
- **Hybrid CPU/CUDA Architecture:** Runs coarse-to-fine Point-to-Plane ICP (`0.25 m -> 0.10 m -> 0.04 m`) with a Huber robust kernel ($\delta = 0.10\text{ m}$) on CUDA (or CPU), while fusing the global map in host RAM to avoid GPU VRAM exhaustion.
- **Registration Quality Gating:** Rejects degenerate frames using SE(3) validity, fitness, inlier RMSE, correspondence count, and step-size thresholds, with velocity damping and high-confidence re-lock.
- **Temporal Persistence Dynamic Filter:** Removes transient moving objects (e.g., walking people) from the exported static map by tracking voxel hit counts and observation time spans across keyframes.

---

## Pipeline Overview

1. **Decode & Filter:** Read each scan from the bag, remove NaNs, filter Livox `tag != 0` returns, and crop points to `[min_range, max_range]`.
2. **Predict & Deskew:** Predict the initial pose via constant velocity ($T_{\text{init}} = T_{\text{prev}} \cdot \Delta T$) and warp points to the scan midpoint.
3. **Local Submap Extraction:** Crop the global map in host RAM to a sphere of radius `--submap-radius` around the predicted pose and upload it to the ICP device.
4. **Multi-Scale Point-to-Plane ICP:** Align the deskewed scan against the local submap across three pyramid scales (`0.25 m`, `0.10 m`, `0.04 m`) using Huber loss.
5. **Quality Gating & Keyframe Fusion:** Accept the pose if it passes quality checks (or high-confidence re-lock); otherwise fall back to damped prediction. Fuse accepted keyframes into the global map with sensor-oriented normals and update voxel persistence statistics.
6. **Export:** Apply the temporal persistence filter and write `lidar_reference_tum.txt`, `static_map.pcd`, and `rviz_bag/`.

---

## Requirements

- **OS & ROS 2:** Ubuntu 22.04 / 24.04 with ROS 2 (Humble, Iron, or Jazzy) and `ros-<distro>-rosbag2-storage-mcap`
- **Python:** 3.10+
- **Python Packages:**
  - `numpy`
  - `open3d` (CUDA-enabled build recommended; CPU fallback supported via `--cpu`)
  - `rosbags` *(optional, only required for `Livox CustomMsg` bags when `livox_ros_driver2` is not installed)*

### Installation

```bash
# 1. Source your ROS 2 environment
source /opt/ros/jazzy/setup.bash

# 2. Install Python dependencies (preferably inside a virtual environment)
pip install numpy open3d rosbags
```

---

## Usage

### Basic Run (CUDA if available)

```bash
python3 run_o3d_multiscale_icp.py \
  --bag /path/to/your_ros2_bag \
  --topic /livox/lidar \
  --out-dir ./output_run_01
```

### Fast Trajectory & Map Export (Skip RViz2 Bag)

```bash
python3 run_o3d_multiscale_icp.py \
  --bag /path/to/your_ros2_bag \
  --topic /livox/lidar \
  --out-dir ./output_run_01 \
  --no-rviz-bag
```

### Force CPU Execution & Disable Dynamic Filter

```bash
python3 run_o3d_multiscale_icp.py \
  --bag /path/to/your_ros2_bag \
  --topic /velodyne_points \
  --out-dir ./output_cpu \
  --cpu \
  --no-dyn-filter
```

### Visualizing the Output

- **Play the generated RViz2 bag:**
  ```bash
  ros2 bag play ./output_run_01/rviz_bag --clock
  ```
  In RViz2, set **Fixed Frame** to `odom` and add `/icp/map`, `/icp/scan`, `/icp/path`, and `/tf`.

- **Inspect the static PCD map with Open3D:**
  ```bash
  python3 -c "import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('./output_run_01/static_map.pcd')])"
  ```

- **Evaluate trajectory with `evo`:**
  ```bash
  evo_traj tum ./output_run_01/lidar_reference_tum.txt -p --plot_mode xy
  ```

---

## Output Structure

```text
output_run_01/
├── lidar_reference_tum.txt   # 6-DoF trajectory (timestamp tx ty tz qx qy qz qw)
├── static_map.pcd            # Global static 3D point cloud with oriented normals
└── rviz_bag/                 # Compressed MCAP bag (/tf, /icp/odometry, /icp/path, /icp/scan, /icp/map)
```

---

## Configurable Parameters

### 1. Input / Output Arguments

| Parameter | Type / Default | Description |
| :--- | :--- | :--- |
| `--bag` | `str` (**required**) | Path to the input ROS 2 bag directory. |
| `--out-dir` | `str` (**required**) | Directory where outputs (`TUM`, `.pcd`, `rviz_bag/`) are saved. |
| `--topic` | `str` (`"/livox/lidar"`) | Input LiDAR topic name inside the bag. |
| `--storage-id` | `str` (`"mcap"`) | ROS 2 bag storage backend (e.g., `mcap`, `sqlite3`). |
| `--odom-frame` | `str` (`"odom"`) | World/odometry TF frame ID used in output messages. |
| `--map-name` | `str` (`"static_map.pcd"`) | Filename for the exported global 3D point cloud map. |
| `--traj-name` | `str` (`"lidar_reference_tum.txt"`) | Filename for the exported TUM trajectory. |
| `--no-rviz-bag` | `flag` (`False`) | Skip writing `rviz_bag/` to speed up processing and save disk space. |

### 2. Sensor Filtering & Mapping Parameters

| Parameter | Type / Default | Description |
| :--- | :--- | :--- |
| `--min-range` | `float` (`0.60` m) | Minimum LiDAR range; removes points hitting the robot chassis/mount. |
| `--max-range` | `float` (`20.0` m) | Maximum LiDAR range; trims noisy far-field returns. |
| `--map-voxel` | `float` (`0.04` m) | Voxel size used for global map fusion and normal estimation. Smaller values give finer detail at higher RAM/CPU cost. |
| `--submap-radius` | `float` (`8.0` m) | Radius of the local spherical submap cropped around the predicted pose for ICP. Increase for large open outdoor scenes. |
| `--keyframe-dist` | `float` (`0.25` m) | Minimum translation since the last keyframe before fusing a new scan into the global map. |
| `--keyframe-rot` | `float` (`8.0` deg) | Minimum rotation since the last keyframe before fusing a new scan into the global map. |
| `--scan-period` | `float` (`0.10` s) | Duration of a single LiDAR sweep (e.g., `0.10` s for 10 Hz, `0.05` s for 20 Hz). Used to shift TUM timestamps by `+0.5 * scan_period` when midpoint deskewing is active. |
| `--no-deskew` | `flag` (`False`) | Disable constant-velocity intra-scan motion compensation. |

### 3. Registration Quality Gating Parameters

| Parameter | Type / Default | Description |
| :--- | :--- | :--- |
| `--min-fitness` | `float` (`0.35`) | Minimum acceptable ICP overlap ratio (fitness) to accept a frame. |
| `--max-rmse` | `float` (`0.07` m) | Maximum acceptable inlier RMSE at the finest ICP scale. |
| `--min-corr` | `int` (`150`) | Minimum number of valid point correspondences required at the finest scale. |
| `--max-step-trans` | `float` (`1.20` m) | Maximum allowed single-frame translation jump. |
| `--max-step-rot` | `float` (`40.0` deg) | Maximum allowed single-frame rotation jump. |

> **Note:** Even if a frame exceeds `--max-step-trans` or `--max-step-rot` (e.g., after a brief dropout), it is still accepted via **high-confidence re-lock** if `fitness >= 0.70`, `rmse <= 0.045 m`, and valid correspondences meet `--min-corr`.

### 4. Temporal Persistence Dynamic-Object Filter

| Parameter | Type / Default | Description |
| :--- | :--- | :--- |
| `--dyn-voxel` | `float` (`0.10` m) | Spatial voxel size used to track object persistence over time. |
| `--dyn-min-hits` | `int` (`3`) | Minimum number of keyframes a voxel must be observed in to be considered static. |
| `--dyn-min-span` | `float` (`2.0` s) | Minimum time span (`last_seen - first_seen`) a voxel must persist to be retained in the static map. |
| `--no-dyn-filter` | `flag` (`False`) | Disable temporal dynamic-object filtering and export the raw fused global map. |

### 5. Visualization & Compute Device

| Parameter | Type / Default | Description |
| :--- | :--- | :--- |
| `--map-pub-every` | `int` (`100`) | Interval (in frames) for writing `/icp/map` snapshots into `rviz_bag/`. |
| `--cpu` | `flag` (`False`) | Force CPU execution for ICP even when a CUDA GPU is available. |

### Internal Multi-Scale ICP Constants

The coarse-to-fine ICP pyramid schedule is defined at the top of `run_o3d_multiscale_icp.py` and can be adjusted directly for different environments (e.g., larger outdoor scenes):

- `ICP_VOXEL_SIZES = (0.25, 0.10, 0.04)` m
- `ICP_MAX_CORR_DISTS = (0.60, 0.25, 0.10)` m
- `ICP_MAX_ITERS = (15, 20, 30)`
- `HUBER_DELTA = 0.10` m

---

## Author

Developed by **Arash Akhlaghi**.

## License

This project is released under the **MIT License**.
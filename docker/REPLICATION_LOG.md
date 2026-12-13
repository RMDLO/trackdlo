---
venue: RAL
year: 2023
repo: RMDLO__trackdlo
url: https://github.com/RMDLO/trackdlo
commit: c05921e
paper: "TrackDLO: Tracking Deformable Linear Objects Under Occlusion With Motion Coherence"
languages: C++, Python
ros: ROS 1 Noetic
upstream_docker: Dockerfile works
replication_files: docker/Dockerfile.demo, docker/demo/synthetic_rope_demo.py, docker/demo/synthetic_demo.launch, docker/demo/run_demo.sh
base_image: rmdlo-trackdlo:noetic (upstream docker/Dockerfile.noetic, FROM ros:noetic-robot)
gpu_required: "no"
data: synthetic
demo: Synthetic 1280x720 RGB-D rope sequence (150 frames, known ground truth, 50-frame occlusion via /mask_with_occlusion) tracked by the unmodified trackdlo.launch nodes; per-frame node error vs. ground truth
run_command: docker build -t rmdlo-trackdlo:noetic -f docker/Dockerfile.noetic . && docker build -t rmdlo-trackdlo:demo -f docker/Dockerfile.demo . && docker run --rm --cpus=3 -e ROS_DOMAIN_ID=48 rmdlo-trackdlo:demo
result: partial
result_detail: "Synthetic rope, 150/150 frames tracked with 45 nodes: mean node error 0.54 mm unoccluded, 0.61 mm occluded; ~6 hidden nodes at 1.02 mm vs 57 mm for a frozen baseline; 0 observed points in the occluded box; 12.4 ms/frame on 3 CPUs. Paper's rosbag evaluation not run (dataset host returns 403)"
fixes: dlo_pixel_width and other defaults assume the 1280x720 D435 stream, so the synthetic camera uses the authors' D435 intrinsics (640x480 crashed the tracker with an Eigen assertion in calc_LLE_weights); upstream bug in update_opencv_mask (cv_bridge::toCvShare Mat dangles, occlusion mask ignored) patched to toCvCopy in the in-image copy
image_size: 5.7 GB (upstream image 5.53 GB)
build_minutes: 4
work_minutes: 55
date: "2026-12-13"
---

## Summary

TrackDLO is a ROS 1 Noetic package (C++ tracker plus a Python initializer) for tracking deformable linear objects from aligned RGB-D images, robust to occlusion. The upstream `docker/Dockerfile.noetic` builds cleanly (3.7 min). The paper's data (rosbags on the Illinois Data Bank, doi 10.13012/B2IDB-2916472_V1) could not be fetched from this machine: the host returns HTTP 403 to automated clients. The demo therefore drives the unmodified tracker on a synthetic RGB-D rope sequence with known ground truth and an injected occlusion. TrackDLO tracks it with sub-millimetre mean error, including the nodes hidden by the occlusion.

Two problems came up along the way:

1. **640x480 input crashes the tracker.** With a 640x480 camera, the default `dlo_pixel_width=40` (tuned for the 1280x720 D435 stream) marks almost every node as self-occluded. The tracker then aborts with an Eigen assertion in `calc_LLE_weights`, because it has fewer than four guide nodes. The demo uses the D435 1280x720 intrinsics from `utils/tracking_test.py`, so all `trackdlo.launch` defaults stay unchanged.
2. **Upstream bug: the occlusion mask is ignored.** `update_opencv_mask` stores `cv_bridge::toCvShare(msg)->image`, which points into a message buffer that is freed after the callback. The mask then has no effect: with the original code, 1717 observed points were still inside the "occluded" box. `docker/Dockerfile.demo` swaps in `toCvCopy` in the in-image copy and rebuilds, after which no observed point leaks.

Result is `partial` because the paper's quantitative rosbag evaluation (`trackdlo_eval.launch` / `evaluation`) was not reproduced.

## Repository

- `trackdlo/src/trackdlo_node.cpp`, `trackdlo.cpp`, `utils.cpp`: C++ tracker (CPD + LLE + motion coherence, visibility-aware correspondence priors).
- `trackdlo/src/initialize.py`, `utils.py`: skeleton extraction and spline initialization.
- `trackdlo/src/run_evaluation.cpp`, `evaluator.cpp`: paper evaluation on the rosbags.
- `launch/`: `trackdlo.launch` (all parameters), `trackdlo_eval.launch`, `evaluation.launch`, RViz/RealSense launches.
- `docker/`: upstream `Dockerfile.noetic`, `requirements.txt`, `init_workspace.sh`, `ros_entrypoint.sh`, `run_docker.sh`; CI builds the Dockerfile.

## Steps

1. Read README, `docs/RUN.md`, launch files and node sources. The paper's evaluation needs the multi-GB rosbags from the Illinois Data Bank. `curl` and WebFetch of `https://databank.illinois.edu/datasets/IDB-2916472` (via the DOI) both returned `403 Forbidden`, so the bags could not be listed or downloaded.
2. Built the upstream `docker/Dockerfile.noetic` unchanged (`docker build -f Dockerfile.noetic ..`): it succeeded in 3m41s; `catkin build` reported "All 2 packages succeeded!". Image 5.53 GB.
3. Wrote `docker/demo/synthetic_rope_demo.py`. It renders a blue rope (an analytic 3D curve that moves and bends over time) into rgb8 and 16UC1 depth images and publishes them together with CameraInfo on the RealSense topic names. It runs lock-step: each frame waits for `/trackdlo/results_pc` with the same stamp. It also publishes an occlusion box on `/mask_with_occlusion` for frames 60-109 and compares the tracked nodes with the ground-truth curve. `docker/demo/synthetic_demo.launch` includes the unmodified `launch/trackdlo.launch`, and `docker/Dockerfile.demo` layers the demo on the upstream image and runs it as a non-root user.
4. First run, 640x480 with fx=615: the initializer worked (`Finished extracting chains`), but the tracker died on its first tracking step:
   `trackdlo: .../Eigen/src/Core/Block.h:120: ... Assertion ... failed.` A gdb backtrace pointed to `trackdlo::calc_LLE_weights <- cpd_lle <- tracking_step`, called on `guide_nodes_` (the visible subset). With `dlo_pixel_width=40` px and adjacent nodes only ~13 px apart, the self-occlusion check marks nearly every node occluded, and fewer than 4 guide nodes overflow `get_nearest_indices`. Switching the synthetic camera to the D435 1280x720 intrinsics used by the authors (`utils/tracking_test.py`), with 45 nodes over a 0.7 m rope at 0.6 m, fixed it without touching any launch parameter.
5. Second run: PASS, but the downsampled point count did not drop during the occlusion (about 250 points in every frame), so the mask was not being applied. Publishing the mask before every frame, as `utils/simulate_occlusion.py` does, did not help either. I added a check that counts observed points (`/trackdlo/filtered_pointcloud`) inside the occluded box: there were 1717, so the result was FAIL. The cause is `update_opencv_mask()`: `occlusion_mask = cv_bridge::toCvShare(opencv_mask_msg, "bgr8")->image;` keeps a Mat that points into the freed message buffer. A scratch container with `toCvCopy` brought the point count down from about 255 to about 220 during the occlusion. `Dockerfile.demo` now applies that one-line `sed` to the in-image copy and rebuilds the package. Upstream tracked files are untouched.
6. Fixed two issues in my own checker: a race between the filtered-cloud and result topics, and a half-pixel boundary (leaked points sat exactly at u=720.0, the first visible column). I also added a frozen-node baseline to show that the rope really moves under the occluder. The final run passes.

## Result

`docker run --rm --name osrr_trackdlo --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e ROS_DOMAIN_ID=48 -e TRACKDLO_DEMO_OUT=/out -v $PWD/out1:/out osrr/rmdlo__trackdlo:demo` (22 s wall):

```
[demo] tracker initialised; running 150 frames
[demo] frame  10           nodes=45 mean_err=0.51 mm max_err=1.92 mm
[demo] frame  50           nodes=45 mean_err=0.56 mm max_err=2.30 mm
[demo] frame  60 OCCLUDED  nodes=45 mean_err=0.59 mm max_err=1.99 mm hidden_nodes=6 hidden_err=0.89 mm
[demo] frame  70 OCCLUDED  nodes=45 mean_err=0.66 mm max_err=1.77 mm hidden_nodes=6 hidden_err=1.11 mm
[demo] frame  80 OCCLUDED  nodes=45 mean_err=0.50 mm max_err=1.63 mm hidden_nodes=6 hidden_err=0.42 mm
[demo] frame  90 OCCLUDED  nodes=45 mean_err=0.53 mm max_err=1.21 mm hidden_nodes=6 hidden_err=0.60 mm
[demo] frame 100 OCCLUDED  nodes=45 mean_err=0.60 mm max_err=1.55 mm hidden_nodes=5 hidden_err=1.30 mm
[demo] frame 110           nodes=45 mean_err=0.62 mm max_err=1.48 mm
[demo] frame 150           nodes=45 mean_err=0.50 mm max_err=1.22 mm
[demo] frames tracked: 150 / 150
[demo] unoccluded frames: mean node error 0.54 mm, max 2.86 mm
[demo] occluded frames:   mean node error 0.61 mm, max 2.43 mm
[demo] nodes inside the occluded region: mean error 1.02 mm (avg 5.9 nodes hidden per frame)
[demo] baseline (hidden nodes frozen at last unoccluded frame): mean error 57.09 mm
[demo] observed points inside the occluded box during occlusion: 0 (must be 0)
[demo] outputs written to /out
[demo] RESULT: PASS
[demo] tracker timing: [INFO] [...]: Avg tracking step: 6.335523 ms
[demo] tracker timing: [INFO] [...]: Avg total: 12.400483 ms
```

Outputs: `errors.csv` (per-frame errors), `tracking_occluded.png` (frame 85: nodes continue straight through the black occluder along the hidden rope), `tracking_final.png`, `roslaunch.log`. Negative control: the same checker on the unpatched tracker reports 1717 leaked points and `RESULT: FAIL`.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/RMDLO__trackdlo.git
cd RMDLO__trackdlo
docker build -t rmdlo-trackdlo:noetic -f docker/Dockerfile.noetic .
docker build -t rmdlo-trackdlo:demo -f docker/Dockerfile.demo .
docker run --rm --cpus=3 -e ROS_DOMAIN_ID=48 rmdlo-trackdlo:demo
# keep outputs:
mkdir -m 777 out && docker run --rm -e TRACKDLO_DEMO_OUT=/out -v $PWD/out:/out rmdlo-trackdlo:demo
# shorter run: docker run --rm rmdlo-trackdlo:demo /root/tracking_ws/src/trackdlo/docker/demo/run_demo.sh frames:=120   # occlusion covers frames 60-109
```

On a host whose default Docker runtime is nvidia, add `-e NVIDIA_VISIBLE_DEVICES=void`; no GPU is used. To run the paper's evaluation instead, download the bags from https://doi.org/10.13012/B2IDB-2916472_V1 to `<data>` and follow `docs/RUN.md` (`roslaunch trackdlo trackdlo_eval.launch` + `rosbag play --clock <data>/<bag>`), mounting `<data>` into the upstream image.

## Limitations / notes

- The paper's quantitative evaluation (stationary / perpendicular / parallel motion bags, frame error under occlusion, comparison with CDCPD, GLTP, etc.) was not reproduced: the Illinois Data Bank refused automated access (HTTP 403), and the bags are multi-GB. The synthetic rope is clean (no depth noise, uniform colour), so the sub-mm errors are not comparable to the paper's numbers. They show that the full pipeline (HSV mask, skeleton/spline initialization, CPD-LLE tracking with visibility priors, occlusion handling) runs and behaves as described.
- The `toCvShare` to `toCvCopy` change in `update_opencv_mask()` is a genuine upstream bug fix (trackdlo_node.cpp line 57). Without it, `/mask_with_occlusion`, and therefore `utils/simulate_occlusion*.py`, may silently do nothing, depending on allocator reuse. It is applied only inside the demo image. Worth reporting upstream as a one-line fix.
- The tracker aborts (Eigen assertion) when fewer than 4 nodes are considered visible, for example when `dlo_pixel_width` is too large relative to the node spacing in pixels.
- `initialize.py` keeps processing every frame after initialization (about 0.45 s each, CPU cost only). This is upstream behaviour.
- The upstream image installs `ros-noetic-desktop-full` and `ros-noetic-realsense2-camera` (5.5 GB). GPU: not needed and not used; all runs used `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void`.

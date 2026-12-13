#!/usr/bin/env python3
"""Headless TrackDLO demo on a synthetic RGB-D rope sequence.

Renders a blue rope (a smooth 3D curve with known ground truth) into aligned
RGB + depth images, publishes them with a CameraInfo the way a RealSense
D435 driver would, and drives the unmodified TrackDLO nodes (initialize.py and
the C++ tracker) in lock-step: one frame is published, then the node waits for
the matching /trackdlo/results_pc (same stamp) before publishing the next.

In the middle of the sequence a rectangular occlusion is injected through the
tracker's own /mask_with_occlusion topic (the mechanism used by the authors'
utils/simulate_occlusion.py), hiding part of the rope.

For every tracked frame it computes the distance from each estimated node to
the ground-truth curve and reports the mean / max error, separately for
unoccluded frames, occluded frames, and for the nodes lying inside the
occluded region. It prints "[demo] RESULT: PASS" when the errors are below the
thresholds, "[demo] RESULT: FAIL" otherwise.

Parameters (ROS private params, all optional): ~frames, ~occlusion_start,
~occlusion_end, ~mean_tol, ~max_tol, ~output_dir (also $TRACKDLO_DEMO_OUT).
"""

import os
import sys
import tempfile
import threading

import cv2
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pcl2
from sensor_msgs.msg import CameraInfo, Image, PointCloud2

# Intel RealSense D435 colour intrinsics at 1280x720 (as in utils/tracking_test.py)
WIDTH, HEIGHT = 1280, 720
FX, FY = 918.359130859375, 916.265869140625
CX, CY = 645.8908081054688, 354.02392578125
ROPE_RADIUS = 0.005  # m
ROPE_RGB = (20, 60, 200)  # OpenCV HSV ~ (115, 230, 200): inside 90..130 hue
BACKGROUND_RGB = (150, 150, 150)
BACKGROUND_DEPTH_MM = 1000
FRAME_ID = "camera_color_optical_frame"


def rope_curve(t, n=1200):
    """Ground-truth rope centreline (camera frame, metres) at time step t."""
    s = np.linspace(0.0, 1.0, n)
    phase = 0.04 * t
    x = -0.33 + 0.66 * s + 0.02 * np.sin(phase)
    y = 0.06 * np.sin(2.0 * np.pi * s + phase) + 0.02 * np.sin(0.5 * phase)
    z = 0.60 + 0.04 * np.cos(np.pi * s + 0.7 * phase)
    return np.stack([x, y, z], axis=1)


def render(curve):
    """Render rope into an rgb8 image and a 16UC1 depth image (mm)."""
    rgb = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    rgb[:] = BACKGROUND_RGB
    depth = np.full((HEIGHT, WIDTH), BACKGROUND_DEPTH_MM, np.uint16)
    # draw far points first so nearer parts overwrite them
    for p in curve[np.argsort(-curve[:, 2])]:
        u = int(round(FX * p[0] / p[2] + CX))
        v = int(round(FY * p[1] / p[2] + CY))
        r = max(1, int(round(FX * ROPE_RADIUS / p[2])))
        cv2.circle(rgb, (u, v), r, ROPE_RGB, -1)
        cv2.circle(depth, (u, v), r, int(round(p[2] * 1000.0)), -1)
    return rgb, depth


def image_msg(arr, encoding, stamp):
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = FRAME_ID
    msg.height, msg.width = arr.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = arr.strides[0]
    msg.data = arr.tobytes()
    return msg


def camera_info_msg():
    info = CameraInfo()
    info.header.frame_id = FRAME_ID
    info.width, info.height = WIDTH, HEIGHT
    info.distortion_model = "plumb_bob"
    info.D = [0.0] * 5
    info.K = [FX, 0, CX, 0, FY, CY, 0, 0, 1]
    info.R = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    info.P = [FX, 0, CX, 0, 0, FY, CY, 0, 0, 0, 1, 0]
    return info


def occlusion_box():
    """Pixel rectangle (u0, v0, u1, v1) hiding roughly the middle third of the rope."""
    return (580, 0, 720, HEIGHT)


def node_errors(nodes, curve):
    d = np.linalg.norm(nodes[:, None, :] - curve[None, :, :], axis=2)
    return d.min(axis=1)


def in_box(nodes, box):
    u = FX * nodes[:, 0] / nodes[:, 2] + CX
    v = FY * nodes[:, 1] / nodes[:, 2] + CY
    # half-pixel margin: back-projected pixel columns/rows are integers up to float round-off
    return (u > box[0] - 0.5) & (u < box[2] - 0.5) & (v > box[1] - 0.5) & (v < box[3] - 0.5)


class Demo:
    def __init__(self):
        self.frames = int(rospy.get_param("~frames", 150))
        self.occ_start = int(rospy.get_param("~occlusion_start", 60))
        self.occ_end = int(rospy.get_param("~occlusion_end", 110))
        self.mean_tol = float(rospy.get_param("~mean_tol", 0.01))
        self.max_tol = float(rospy.get_param("~max_tol", 0.03))
        default_out = os.environ.get("TRACKDLO_DEMO_OUT") or tempfile.mkdtemp(prefix="trackdlo_demo_")
        self.out_dir = rospy.get_param("~output_dir", default_out)
        os.makedirs(self.out_dir, exist_ok=True)

        self.cond = threading.Condition()
        self.results = {}
        info = camera_info_msg()
        self.info_pubs = [
            rospy.Publisher(t, CameraInfo, queue_size=1, latch=True)
            for t in ("/camera/aligned_depth_to_color/camera_info", "/camera/color/camera_info")
        ]
        for p in self.info_pubs:
            p.publish(info)
        self.rgb_pub = rospy.Publisher("/camera/color/image_raw", Image, queue_size=10)
        self.depth_pub = rospy.Publisher("/camera/aligned_depth_to_color/image_raw", Image, queue_size=10)
        self.mask_pub = rospy.Publisher("/mask_with_occlusion", Image, queue_size=10)
        self.filtered_in_box = 0
        rospy.Subscriber("/trackdlo/filtered_pointcloud", PointCloud2, self.on_filtered, queue_size=50)
        rospy.Subscriber("/trackdlo/results_pc", PointCloud2, self.on_result, queue_size=50)
        self.last_img = None

    def on_filtered(self, msg):
        # the tracker publishes its masked, downsampled cloud just before results_pc
        pts = np.array(list(pcl2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)))
        with self.cond:
            self.filtered_in_box = int(in_box(pts, occlusion_box()).sum()) if len(pts) else 0

    def on_result(self, msg):
        pts = np.array(list(pcl2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)))
        with self.cond:
            self.results[msg.header.stamp.to_nsec()] = pts
            self.cond.notify_all()

    def publish_frame(self, t, stamp):
        curve = rope_curve(t)
        rgb, depth = render(curve)
        self.rgb_pub.publish(image_msg(rgb, "rgb8", stamp))
        self.depth_pub.publish(image_msg(depth, "16UC1", stamp))
        self.last_img = rgb
        return curve

    def publish_mask(self, occluded):
        mask = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
        if occluded:
            u0, v0, u1, v1 = occlusion_box()
            mask[v0:v1, u0:u1] = 0
        self.mask_pub.publish(image_msg(mask, "bgr8", rospy.Time.now()))

    def wait_result(self, stamp, timeout):
        key = stamp.to_nsec()
        deadline = rospy.get_time() + timeout
        with self.cond:
            while key not in self.results and not rospy.is_shutdown():
                remaining = deadline - rospy.get_time()
                if remaining <= 0:
                    return None
                self.cond.wait(min(remaining, 0.1))
            return self.results.get(key)

    def run(self):
        rospy.sleep(2.0)
        # Phase 1: publish the first frame repeatedly until the tracker is initialised
        rospy.loginfo("[demo] waiting for TrackDLO initialisation")
        init_deadline = rospy.get_time() + 120.0
        initialised = False
        while not rospy.is_shutdown() and rospy.get_time() < init_deadline:
            stamp = rospy.Time.now()
            self.publish_frame(0, stamp)
            if self.wait_result(stamp, 1.0) is not None:
                initialised = True
                break
        if not initialised:
            print("[demo] TrackDLO never produced a result (initialisation failed)")
            print("[demo] RESULT: FAIL")
            return 1
        print("[demo] tracker initialised; running %d frames" % self.frames)

        rows = []
        mask_state = None
        frozen = None  # nodes at the last unoccluded frame (baseline that ignores the occluded data)
        prev_nodes = None
        box = occlusion_box()
        for t in range(1, self.frames + 1):
            occluded = self.occ_start <= t < self.occ_end
            # like utils/simulate_occlusion.py, publish the mask before every frame
            self.publish_mask(occluded)
            if occluded != mask_state:
                mask_state = occluded
                rospy.sleep(0.3)
            stamp = rospy.Time.now()
            curve = self.publish_frame(t, stamp)
            nodes = self.wait_result(stamp, 10.0)
            if occluded and frozen is None:
                frozen = prev_nodes
            if nodes is None or len(nodes) == 0:
                rows.append((t, occluded, np.nan, np.nan, np.nan, 0, np.nan, 0))
                print("[demo] frame %3d: no result" % t)
                continue
            err = node_errors(nodes, curve)
            hidden = in_box(nodes, box) if occluded else np.zeros(len(nodes), bool)
            hid_err = err[hidden].mean() if hidden.any() else np.nan
            frozen_err = np.nan
            if hidden.any() and frozen is not None and len(frozen) == len(nodes):
                frozen_err = node_errors(frozen[hidden], curve).mean()
            # filtered_pointcloud comes on its own connection; give it time to arrive
            rospy.sleep(0.05)
            with self.cond:
                pts_in_box = self.filtered_in_box if occluded else 0
            rows.append((t, occluded, err.mean(), err.max(), hid_err, int(hidden.sum()), frozen_err, pts_in_box))
            prev_nodes = nodes
            if t % 10 == 0 or t in (self.occ_start, self.occ_end):
                print("[demo] frame %3d %s nodes=%d mean_err=%.2f mm max_err=%.2f mm%s" % (
                    t, "OCCLUDED " if occluded else "         ", len(nodes), err.mean() * 1000, err.max() * 1000,
                    (" hidden_nodes=%d hidden_err=%.2f mm" % (hidden.sum(), hid_err * 1000)) if hidden.any() else ""))
            if t == (self.occ_start + self.occ_end) // 2:
                self.save_overlay(nodes, box, "tracking_occluded.png")
        self.save_overlay(nodes if nodes is not None else np.zeros((0, 3)), None, "tracking_final.png")
        return self.report(rows)

    def save_overlay(self, nodes, box, name):
        img = cv2.cvtColor(self.last_img, cv2.COLOR_RGB2BGR)
        if box is not None:
            cv2.rectangle(img, box[:2], box[2:], (0, 0, 0), -1)
        for p in nodes:
            u, v = int(FX * p[0] / p[2] + CX), int(FY * p[1] / p[2] + CY)
            cv2.circle(img, (u, v), 6, (0, 200, 255), -1)
        cv2.imwrite(os.path.join(self.out_dir, name), img)

    def report(self, rows):
        arr = np.array(rows, dtype=float)
        csv_path = os.path.join(self.out_dir, "errors.csv")
        np.savetxt(csv_path, arr, delimiter=",", fmt="%.6f",
                   header="frame,occluded,mean_err_m,max_err_m,hidden_mean_err_m,hidden_nodes,"
                   "frozen_baseline_hidden_err_m,observed_points_in_occluded_box")
        tracked = ~np.isnan(arr[:, 2])
        occ = arr[:, 1] == 1
        n_missing = int((~tracked).sum())
        vis_mean = np.nanmean(arr[~occ, 2])
        vis_max = np.nanmax(arr[~occ, 3])
        occ_mean = np.nanmean(arr[occ, 2])
        occ_max = np.nanmax(arr[occ, 3])
        hid_mean = np.nanmean(arr[occ, 4]) if np.any(~np.isnan(arr[occ, 4])) else np.nan
        print("[demo] frames tracked: %d / %d" % (int(tracked.sum()), len(arr)))
        print("[demo] unoccluded frames: mean node error %.2f mm, max %.2f mm" % (vis_mean * 1000, vis_max * 1000))
        print("[demo] occluded frames:   mean node error %.2f mm, max %.2f mm" % (occ_mean * 1000, occ_max * 1000))
        print("[demo] nodes inside the occluded region: mean error %.2f mm (avg %.1f nodes hidden per frame)" % (
            hid_mean * 1000, np.mean(arr[occ, 5])))
        frozen_mean = np.nanmean(arr[occ, 6]) if np.any(~np.isnan(arr[occ, 6])) else np.nan
        leaked = int(np.nansum(arr[occ, 7]))
        print("[demo] baseline (hidden nodes frozen at last unoccluded frame): mean error %.2f mm" % (frozen_mean * 1000))
        print("[demo] observed points inside the occluded box during occlusion: %d (must be 0)" % leaked)
        print("[demo] outputs written to %s" % self.out_dir)
        ok = (n_missing == 0 and max(vis_mean, occ_mean) < self.mean_tol
              and max(vis_max, occ_max) < self.max_tol and not np.isnan(hid_mean) and hid_mean < self.mean_tol and leaked == 0)
        print("[demo] RESULT: %s" % ("PASS" if ok else "FAIL"))
        return 0 if ok else 1


def main():
    rospy.init_node("synthetic_rope_demo")
    code = Demo().run()
    rospy.signal_shutdown("demo finished")
    sys.exit(code)


if __name__ == "__main__":
    main()

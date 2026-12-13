"""Offline regression checks: no camera, serial device, or model is opened."""
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as vision


def quaternion(rotvec):
    rotvec = np.asarray(rotvec, dtype=float)
    angle = np.linalg.norm(rotvec)
    return np.r_[math.cos(angle / 2), rotvec / angle * math.sin(angle / 2)]


class ImuFrameTests(unittest.TestCase):
    def test_identity_and_roundtrip(self):
        np.testing.assert_allclose(vision.imu_rotation_to_ref([1, 0, 0, 0]), np.eye(3))
        transform = vision.imu_rotation_to_ref(quaternion([0.25, -0.35, 0.6]))
        position = np.array([3.0, 0.4, -0.2])
        np.testing.assert_allclose(transform.T @ transform @ position, position, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(transform), 1.0)

    def test_pnp_normal_and_position_use_full_rotation(self):
        transform = vision.imu_rotation_to_ref(quaternion([0.3, -0.4, 0.5]))
        ref_rotation = vision._rotation_z(2.8) @ vision._rotation_y(0.26)
        ref_position = np.array([3.0, 0.2, 0.1])
        camera_rotation = vision.to_camera_rotation(transform.T @ ref_rotation)
        camera_position = vision.to_camera_axis(transform.T @ ref_position)
        corners = np.array([[10, 10], [50, 10], [50, 80], [10, 80]], dtype=float)
        with patch.object(vision, 'solve_armor', return_value=(0.2, camera_rotation, camera_position)):
            position, yaw, error = vision.build_detection(corners, transform)
        np.testing.assert_allclose(position, ref_position, atol=1e-12)
        self.assertAlmostEqual(vision._wrap_angle(yaw - 2.8), 0.0)

    def test_projection_and_output_angles_return_to_camera(self):
        transform = vision.imu_rotation_to_ref(quaternion([0.2, -0.3, 0.45]))
        tracker = vision.ArmorTracker()
        tracker._initialize(np.array([3.0, 0.2, 0.1]), math.pi)
        result = tracker._result()
        result.rotation_to_ref = transform
        with patch.object(vision, 'draw_plate') as draw:
            vision.draw_model(np.zeros((20, 20, 3), dtype=np.uint8), result, transform)
        expected_position = transform.T @ result.plates[0][1]
        np.testing.assert_allclose(draw.call_args_list[0].args[2], expected_position)
        np.testing.assert_allclose(draw.call_args_list[0].args[1], transform.T @ result.plates[0][0])
        aim = vision.aim_from_result(result, 0)
        self.assertAlmostEqual(aim['yaw_deg'], math.degrees(math.atan2(expected_position[1], expected_position[0])))
        self.assertTrue(np.isfinite(aim['pitch_std_deg']))

    def test_imu_stale_never_enters_camera_observation(self):
        app = vision.ArmorVision.__new__(vision.ArmorVision)
        app.detector = Mock()
        app.detector.detect_with_boxes.return_value = [(np.zeros(4), np.zeros((4, 2)))]
        app.tracker = vision.ArmorTracker()
        app.use_filter = app.imu_enabled = True
        app.imu_last_ref_id = None
        app.imu = Mock()
        app.imu.read_quaternion.return_value = (np.array([1., 0, 0, 0]), 1, 1)
        app.imu.is_fresh.return_value = True
        observation = (np.array([3.0, 0.0, 0.0]), math.pi, 0.1)
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        with patch.object(vision, 'refine_corners', return_value=(np.zeros((4, 2)), {}, None)), \
                patch.object(vision, 'build_detection', return_value=observation):
            self.assertIsNotNone(app.process(frame, 1.0).track)
            app.imu.is_fresh.return_value = False
            stale = app.process(frame, 1.05)
            self.assertEqual(stale.detections, [])
            self.assertIsNone(stale.track)
            self.assertEqual(app.tracker.last_measurement_timestamp, 1.0)
            app.imu.is_fresh.return_value = True
            app.imu.read_quaternion.return_value = (np.array([1., 0, 0, 0]), 2, 1)
            with patch.object(app.tracker, 'reset', wraps=app.tracker.reset) as reset:
                self.assertIsNotNone(app.process(frame, 1.1).track)
                reset.assert_called_once()

    def test_height_difference_does_not_change_horizontal_radius(self):
        tracker = vision.ArmorTracker(armor_radius=0.3)
        tracker._learn_radius([
            (0, np.array([0., 0., 0.]), 0.0),
            (1, np.array([0.3, 0.3, 0.25]), math.pi / 2),
        ])
        self.assertAlmostEqual(tracker.radius, 0.3)


if __name__ == '__main__':
    unittest.main()

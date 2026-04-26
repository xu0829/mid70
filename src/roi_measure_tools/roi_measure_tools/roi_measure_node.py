#!/usr/bin/env python3
import math
import numpy as np

import rclpy
from rclpy.node import Node
from .serial_send import SerialSender
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker


def quat_to_rot_matrix(qx, qy, qz, qw):
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)

    s = 2.0 / n
    xx = qx * qx * s
    yy = qy * qy * s
    zz = qz * qz * s
    xy = qx * qy * s
    xz = qx * qz * s
    yz = qy * qz * s
    wx = qw * qx * s
    wy = qw * qy * s
    wz = qw * qz * s

    # Rotation matrix: local -> world
    return np.array([
        [1.0 - (yy + zz), xy - wz,         xz + wy],
        [xy + wz,         1.0 - (xx + zz), yz - wx],
        [xz - wy,         yz + wx,         1.0 - (xx + yy)],
    ], dtype=np.float32)


class RoiMeasureNode(Node):
    def __init__(self):
        super().__init__('roi_measure_node')
       #发送串口数据的对象，构造时指定串口名称和波特率
        self.serial_sender = SerialSender('/dev/ttyACM0', 115200)
        self.serial_sender.init_port()

        self.declare_parameter('point_topic', '/livox/lidar')
        self.declare_parameter('box_topic', '/roi_box_state')
        self.declare_parameter('roi_points_topic', '/roi_points')
        self.declare_parameter('text_topic', '/roi_text')
        self.declare_parameter('min_points', 4)

        self.point_topic = self.get_parameter('point_topic').value
        self.box_topic = self.get_parameter('box_topic').value
        self.roi_points_topic = self.get_parameter('roi_points_topic').value
        self.text_topic = self.get_parameter('text_topic').value
        self.min_points = int(self.get_parameter('min_points').value)

        self.latest_box = None

        self.create_subscription(PointCloud2, self.point_topic, self.cloud_callback, 10)
        self.create_subscription(Marker, self.box_topic, self.box_callback, 10)

        self.roi_pub = self.create_publisher(PointCloud2, self.roi_points_topic, 10)
        self.text_pub = self.create_publisher(Marker, self.text_topic, 10)

        self.last_warn_ns = 0

        self.acc_frames = 0
        self.acc_mean_dist = 0.0
        self.acc_min_dist = 0.0
        self.acc_centroid = np.zeros(3, dtype=np.float32)
        self.acc_centroid_dist = 0.0
        self.acc_points = 0
        self.acc_start_time = None
        self.has_output_result = False  # 新增：标记是否已经输出过结果

        self.get_logger().info(
            f'ROI measure node started. point_topic={self.point_topic}, box_topic={self.box_topic}'
        )

    def box_callback(self, msg: Marker):
        self.latest_box = msg

    def cloud_callback(self, cloud_msg: PointCloud2):
        if self.latest_box is None:
            return

        if cloud_msg.header.frame_id != self.latest_box.header.frame_id:
            now_ns = self.get_clock().now().nanoseconds
            if now_ns - self.last_warn_ns > 2_000_000_000:
                self.get_logger().warn(
                    f'Frame mismatch: cloud={cloud_msg.header.frame_id}, '
                    f'box={self.latest_box.header.frame_id}. '
                    f'Please keep them in the same frame first.'
                )
                self.last_warn_ns = now_ns
            return

        generator = point_cloud2.read_points(
            cloud_msg,
            field_names=('x', 'y', 'z'),
            skip_nans=True
        )
        pts = np.array([list(p) for p in generator], dtype=np.float32)

        if pts.size == 0:
            return

        center = np.array([
            self.latest_box.pose.position.x,
            self.latest_box.pose.position.y,
            self.latest_box.pose.position.z
        ], dtype=np.float32)

        q = self.latest_box.pose.orientation
        rot = quat_to_rot_matrix(q.x, q.y, q.z, q.w)

        # world -> local for row vectors
        local_pts = (pts - center) @ rot

        half = np.array([
            self.latest_box.scale.x / 2.0,
            self.latest_box.scale.y / 2.0,
            self.latest_box.scale.z / 2.0
        ], dtype=np.float32)

        mask = np.all(np.abs(local_pts) <= half, axis=1)
        roi = pts[mask]

        # 发布框内点云
        roi_cloud = point_cloud2.create_cloud_xyz32(cloud_msg.header, roi.tolist())
        self.roi_pub.publish(roi_cloud)

        if roi.shape[0] == 0:
            self.publish_text(
                frame_id=cloud_msg.header.frame_id,
                pos=center,
                text='ROI: 0 points'
            )
            return

        dists = np.linalg.norm(roi, axis=1)
        mean_dist = float(np.mean(dists))
        min_dist = float(np.min(dists))
        centroid = np.mean(roi, axis=0)
        centroid_dist = float(np.linalg.norm(centroid))
        #若已经输出过结果，直接返回，不再继续累加和打印
        if self.has_output_result:
            return

        # --- 20秒累加计算平均值逻辑 ---
        now = self.get_clock().now()
        if self.acc_start_time is None:
            self.acc_start_time = now

        self.acc_frames += 1
        self.acc_mean_dist += mean_dist
        self.acc_min_dist += min_dist
        self.acc_centroid += centroid
        self.acc_centroid_dist += centroid_dist
        self.acc_points += roi.shape[0]

        elapsed_sec = (now - self.acc_start_time).nanoseconds / 1e9
        if elapsed_sec >= 20.0:
            # 计算20秒内的平均值
            avg_mean_dist = self.acc_mean_dist / self.acc_frames
            avg_min_dist = self.acc_min_dist / self.acc_frames
            avg_centroid = self.acc_centroid / self.acc_frames
            avg_centroid_dist = self.acc_centroid_dist / self.acc_frames
            avg_points = int(self.acc_points / self.acc_frames)
            #-----新增加串口发送--------
            self.serial_sender.send_data(avg_mean_dist, at_center=1, allow_fire=1)
            self.get_logger().info(f'串口已经发送：距离 avg_mean_dist={avg_mean_dist:.3f} m sent to serial port.')
            # 输出判断
            if avg_points < self.min_points:
                text = (
                    f'points(avg): {avg_points}\n'
                    f'too few points (< {self.min_points})\n'
                    f'min(avg): {avg_min_dist:.3f} m\n'
                    f'centroid(avg): {avg_centroid_dist:.3f} m'
                )
                self.get_logger().info(f'[20s TOO FEW] points={avg_points}, min={avg_min_dist:.3f} m, centroid={avg_centroid_dist:.3f} m')
            else:
                text = (
                    f'points(avg): {avg_points}\n'
                    f'min_dist(avg): {avg_min_dist:.3f} m\n'
                    f'mean_dist(avg): {avg_mean_dist:.3f} m\n'
                    f'centroid_dist(avg): {avg_centroid_dist:.3f} m'
                )
                self.get_logger().info(f'[FINAL 20s AVG] points={avg_points}, min={avg_min_dist:.3f} m, mean={avg_mean_dist:.3f} m, centroid={avg_centroid_dist:.3f} m')

            self.publish_text(
                frame_id=cloud_msg.header.frame_id,
                pos=avg_centroid,
                text=text
            )

            # 标记为已输出，以后将不再进入该逻辑
            self.has_output_result = True
            self.get_logger().info("已完成20秒平均值计算输出，测量任务结束。")
            self.acc_start_time = now

    def publish_text(self, frame_id, pos, text):
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'roi_text'
        marker.id = 1
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD

        marker.pose.position.x = float(pos[0])
        marker.pose.position.y = float(pos[1])
        marker.pose.position.z = float(pos[2] + 0.25)
        marker.pose.orientation.w = 1.0

        marker.scale.z = 0.18
        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        marker.text = text
        self.text_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = RoiMeasureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
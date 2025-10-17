#!/usr/bin/env python3
import rospy
import cv2
import torch
import numpy as np
import math
import signal

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, Pose
from cv_bridge import CvBridge, CvBridgeError
from visualization_msgs.msg import Marker
from std_srvs.srv import Trigger, TriggerResponse
from gazebo_msgs.srv import GetModelState, GetModelStateRequest

import message_filters
import tf.transformations as tf
import image_geometry
import os 

username = os.getlogin()

class YOLOv5AbsoluteLocalizer:
    def __init__(self):
        rospy.loginfo("\n[identify_node] 初始化目标定位节点\n\n")
        self.bridge = CvBridge()
        
        #核心参数配置
        self.conf_threshold = rospy.get_param("~conf_threshold", 0.5)
        self.min_confidence = 0.75      #低置信度过滤阈值
        self.conf_diff_threshold = 0.1  #置信度显著差异阈值
        self.stable_threshold = 1       #位置稳定阈值（米）
        self.stable_required = 2        #连续稳定次数（判定为最优）
        self.final_check_count = 3      #最优位置确认次数（确保稳定）
        self.history_window_size = 3    #滑动窗口大小（存储最近3次有效检测）
        
        #模型与话题配置
        self.model_path = rospy.get_param("~model_path", f"/home/{username}/catkin_ws/src/yolov5/runs/train/target_model/weights/identify_best.pt")
        self.use_gpu = rospy.get_param("~use_gpu", True)
        self.camera_image_topic = rospy.get_param("~camera_topic", "/standard_vtol_0/camera/image_raw")
        self.camera_info_topic = rospy.get_param("~camera_info_topic", "/standard_vtol_0/camera/camera_info")
        self.drone_pose_topic = rospy.get_param("~drone_pose_topic", "/standard_vtol_0/mavros/vision_pose/pose")
        
        #目标映射关系
        self.target_model_names = {
            0: "landing_white",         #class_id=0 对应 landing_white
            1: "landing_red",           #class_id=1 对应 landing_red
            2: "landing_yellow"         #class_id=2 对应 landing_yellow
        }
        self.class_names = ['healthy_tag', 'severe_tag', 'light_tag']
        
        #坐标系转换参数
        self.cam_model = None
        self.T_cam_in_body = np.array([0.0, 0.0, -0.03])
        roll, pitch, yaw = 0.0, math.pi/2.0, 0.0
        R_camlink_to_body = tf.euler_matrix(roll, pitch, yaw, 'sxyz')[:3, :3]
        R_optic_to_camlink = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        self.R_cam_to_body = np.dot(R_camlink_to_body, R_optic_to_camlink)
        
        #加载模型
        self.model = self.load_model()
        
        #发布器
        self.detection_img_pub = rospy.Publisher("/yolov5/detection_image", Image, queue_size=1)
        self.target_marker_pub = rospy.Publisher("/yolov5/target_marker", Marker, queue_size=1)
        self.class_id_to_publisher_map = {
            1: rospy.Publisher("/zhihang2025/first_man/pose", Pose, queue_size=1),
            2: rospy.Publisher("/zhihang2025/second_man/pose", Pose, queue_size=1),
            0: rospy.Publisher("/zhihang2025/third_man/pose", Pose, queue_size=1)
        }

        #最优结果跟踪（新增滑动窗口存储近期位置）
        self.best_detections = {
            0: {'pos': None, 'conf': 0.0, 'stable_count': 0, 'final_check': 0},
            1: {'pos': None, 'conf': 0.0, 'stable_count': 0, 'final_check': 0},
            2: {'pos': None, 'conf': 0.0, 'stable_count': 0, 'final_check': 0}
        }
        self.recent_positions = {0: [], 1: [], 2: []}  #滑动窗口：[(x, y, conf), ...]
        
        #发布状态跟踪
        self.published_final = {0: False, 1: False, 2: False}  #每个目标是否已发布最终最优位置
        self.all_finalized = False                             #所有目标是否都已完成
        
        #订阅器
        image_sub = message_filters.Subscriber(self.camera_image_topic, Image)
        pose_sub = message_filters.Subscriber(self.drone_pose_topic, PoseStamped)
        ts = message_filters.ApproximateTimeSynchronizer([image_sub, pose_sub], 10, 0.5)
        ts.registerCallback(self.synced_callback)
        self.cam_info_sub = rospy.Subscriber(self.camera_info_topic, CameraInfo, self.camera_info_callback)
        rospy.loginfo(f"\n[identify_node] 等待从 {self.camera_info_topic} 接收相机信息\n\n")
        
        #服务与回调
        rospy.on_shutdown(self.publish_final_average)
        self.calc_avg_service = rospy.Service('/get_target_averages', Trigger, self.manual_calc_average)
        signal.signal(signal.SIGINT, self.handle_signal)
        signal.signal(signal.SIGTERM, self.handle_signal)
        
        #YOLOv5配置对齐
        self.model.agnostic = False
        self.model.max_det = 1000

        rospy.loginfo("\n[identify_node] 节点初始化完成，开始处理数据\n\n")

    def handle_signal(self, signum, frame):
        rospy.loginfo("\n[identify_node] 收到退出信号，计算最终结果\n\n")
        self.publish_final_average()
        rospy.signal_shutdown("\n[identify_node] 正常退出\n\n")

    def camera_info_callback(self, msg):
        if self.cam_model is None:
            self.cam_model = image_geometry.PinholeCameraModel()
            self.cam_model.fromCameraInfo(msg)
            self.cam_info_sub.unregister()
            rospy.loginfo("\n[identify_node] 相机模型已初始化！\n\n")

    def load_model(self):
        try:
            model = torch.hub.load(f"/home/{username}/catkin_ws/src/yolov5", "custom", path=self.model_path, source="local", force_reload=True)
            model.conf = self.conf_threshold
            model.iou = 0.45
            device = "GPU" if (self.use_gpu and torch.cuda.is_available()) else "CPU"
            model.to("cuda" if device == "GPU" else "cpu")
            rospy.loginfo(f"\n[identify_node] 使用{device}推理，模型支持类别: {model.names}\n\n")
            return model
        except Exception as e:
            rospy.logerr(f"\n[identify_node] 模型加载失败: {e}\n\n")
            rospy.signal_shutdown("\n[identify_node] 模型加载失败\n\n")

    def get_dynamic_best_pos(self, class_id):
        #基于滑动窗口计算动态历史最优位置，置信度加权平均
        if not self.recent_positions[class_id]:
            return None
        
        #提取窗口内的位置和置信度
        positions = np.array([(x, y) for x, y, conf in self.recent_positions[class_id]])
        confidences = np.array([conf for x, y, conf in self.recent_positions[class_id]])
        
        #置信度加权（权重归一化）
        weights = confidences / np.sum(confidences)
        best_x = np.sum(positions[:, 0] * weights)
        best_y = np.sum(positions[:, 1] * weights)
        
        return (best_x, best_y)

    def synced_callback(self, image_msg, map_pose_msg):
        if self.all_finalized:
            return
        
        if self.cam_model is None:
            return
        
        try:
            cv_image = self.bridge.imgmsg_to_cv2(image_msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"\n[identify_node] 图像转换失败: {e}\n\n")
            return

        #目标检测
        img_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        results = self.model(img_rgb, size=640)
        pred = results.pred[0]
        pred = pred[pred[:, 4] > self.conf_threshold]
        detections = [
            {
                'xmin': float(p[0]), 'ymin': float(p[1]),
                'xmax': float(p[2]), 'ymax': float(p[3]),
                'confidence': float(p[4]),
                'class': int(p[5])
            }
            for p in pred
        ]
        
        #无人机位姿计算
        uav_pos = np.array([map_pose_msg.pose.position.x, map_pose_msg.pose.position.y, map_pose_msg.pose.position.z])
        uav_quat = [map_pose_msg.pose.orientation.x, map_pose_msg.pose.orientation.y, map_pose_msg.pose.orientation.z, map_pose_msg.pose.orientation.w]
        R_body_to_map = tf.quaternion_matrix(uav_quat)[:3, :3]
        cam_pos = uav_pos + np.dot(R_body_to_map, self.T_cam_in_body)
        R_cam_to_map = np.dot(R_body_to_map, self.R_cam_to_body)

        for det in detections:
            class_id = int(det['class'])
            if class_id not in self.class_id_to_publisher_map:
                continue
            
            #1.低置信度过滤
            current_conf = det['confidence']
            if current_conf < self.min_confidence:
                rospy.loginfo(f"\n[identify_node] 过滤低置信度{self.class_names[class_id]}（{current_conf:.2f} < {self.min_confidence}）\n\n")
                continue
                
            #已确认的目标跳过
            if self.published_final[class_id]:
                continue 
            class_name = self.class_names[class_id]
            rospy.loginfo(f"\n[identify_node] 检测到{class_name}（置信度: {current_conf:.2f}）\n\n")
            
            #目标位置计算
            u, v = (det['xmin'] + det['xmax']) / 2, (det['ymin'] + det['ymax']) / 2
            ray_cam = np.array(self.cam_model.projectPixelTo3dRay((u, v)))
            ray_map = np.dot(R_cam_to_map, ray_cam)
            if ray_map[2] >= -1e-6:
                continue
            t = -cam_pos[2] / ray_map[2]
            target_pos = cam_pos + t * ray_map
            target_x, target_y = target_pos[0], target_pos[1]
            current_pos = (target_x, target_y)
            
            #打印位置信息
            rospy.loginfo(f"\n[identify_node] 定位位置: ({target_x:.2f}, {target_y:.2f})\n\n")
            
            #2.维护滑动窗口，存储近期高置信度结果
            self.recent_positions[class_id].append( (current_pos[0], current_pos[1], current_conf) )
            if len(self.recent_positions[class_id]) > self.history_window_size:
                self.recent_positions[class_id].pop(0)  #保持窗口大小
            
            #3.计算动态历史最优位置，滑动窗口加权平均
            dynamic_best_pos = self.get_dynamic_best_pos(class_id)
            if not dynamic_best_pos:  # 窗口为空
                dynamic_best_pos = current_pos
                rospy.loginfo(f"\n[identify_node] 首次检测到{class_name}，初始化动态历史最优位置\n\n")
                #绘制检测框并跳过后续逻辑
                cv2.rectangle(cv_image, (int(det['xmin']), int(det['ymin'])), (int(det['xmax']), int(det['ymax'])), (0, 255, 0), 2)
                cv2.putText(cv_image, f"{class_name}: {current_conf:.2f}", 
                           (int(det['xmin']), int(det['ymin'])-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                self.publish_marker(current_pos, class_id, image_msg.header)
                continue
            
            #4.计算当前位置与动态历史最优的偏差
            dx = current_pos[0] - dynamic_best_pos[0]
            dy = current_pos[1] - dynamic_best_pos[1]
            distance = np.sqrt(dx**2 + dy**2)
            rospy.loginfo(f"\n[identify_node] 与动态历史最优偏差: {distance:.2f}米\n\n")
            
            #5.最优位置判断与更新
            best_data = self.best_detections[class_id]
            update = False
            
            if current_conf > best_data['conf'] + self.conf_diff_threshold:
                #置信度显著更高，更新动态最优
                update = True
                rospy.loginfo(f"\n[identify_node] 置信度显著更高，更新动态历史最优\n\n")
            elif abs(current_conf - best_data['conf']) <= self.conf_diff_threshold:
                #置信度接近，通过动态偏差判断稳定性
                if distance <= self.stable_threshold:
                    best_data['stable_count'] += 1
                    rospy.loginfo(f"\n[identify_node] 位置稳定（连续{best_data['stable_count']}次，动态偏差{distance:.2f}m）\n\n")
                    if best_data['stable_count'] >= self.stable_required:
                        update = True
                        rospy.loginfo(f"\n[identify_node] 达到稳定阈值，更新动态历史最优\n\n")
                else:
                    #目标移动导致偏差过大，重置稳定计数（但动态最优仍随窗口更新）
                    best_data['stable_count'] = 0
                    best_data['final_check'] = 0
                    rospy.loginfo(f"\n[identify_node] 位置移动（动态偏差{distance:.2f}m），重置稳定计数\n\n")
            
            #执行更新
            if update:
                best_data['pos'] = dynamic_best_pos  #更新为窗口加权平均位置
                best_data['conf'] = current_conf
                best_data['stable_count'] = 1        #重置连续稳定计数（重新累积）
                
                #6.最优位置确认，连续多次稳定则发布最终位置
                best_data['final_check'] += 1
                rospy.loginfo(f"\n[identify_node] 最优位置确认中（{best_data['final_check']}/{self.final_check_count}）\n\n")
                
                if best_data['final_check'] >= self.final_check_count:
                    self.publish_final_position(class_id, dynamic_best_pos, current_conf)
                    self.published_final[class_id] = True
                    rospy.loginfo(f"\n[identify_node] {class_name}最优位置已确认，停止更新\n\n")
            
            #绘制检测框
            cv2.rectangle(cv_image, (int(det['xmin']), int(det['ymin'])), (int(det['xmax']), int(det['ymax'])), (0, 255, 0), 2)
            cv2.putText(cv_image, f"{class_name}: {current_conf:.2f}", 
                       (int(det['xmin']), int(det['ymin'])-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            self.publish_marker(current_pos, class_id, image_msg.header)
        
        #检查是否所有目标都已完成
        if all(self.published_final.values()) and not self.all_finalized:
            self.all_finalized = True
            rospy.loginfo("\n[identify_node] 所有目标最优位置均已确认，停止发布位置信息\n\n")
        
        #发布检测图像
        try:
            self.detection_img_pub.publish(self.bridge.cv2_to_imgmsg(cv_image, "bgr8"))
        except CvBridgeError as e:
            rospy.logerr(f"\n[identify_node] 发布图像失败: {e}\n\n")

    def publish_final_position(self, class_id, pos, conf):
        #发布最终确认的最优位置
        pose_msg = Pose()
        pose_msg.position.x, pose_msg.position.y = pos
        self.class_id_to_publisher_map[class_id].publish(pose_msg)
        rospy.loginfo(f"\n[identify_node] *发布{self.class_names[class_id]}最终定位位置: ({pos[0]:.2f}, {pos[1]:.2f})，置信度: {conf:.2f}\n\n")

    def publish_marker(self, coords, class_id, header):
        if self.published_final[class_id]:
            #已确认的目标用固定颜色和永久显示
            marker = Marker()
            marker.header, marker.header.frame_id = header, "world"
            marker.id, marker.type, marker.action = class_id, Marker.SPHERE, Marker.ADD
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = coords[0], coords[1], 0.5
            marker.scale.x, marker.scale.y, marker.scale.z = 0.4, 0.4, 0.4
            colors = [(0, 0.8, 0), (0.8, 0, 0), (0.8, 0.8, 0)]
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = colors[class_id][0], colors[class_id][1], colors[class_id][2], 0.9
            marker.lifetime = rospy.Duration(0)  # 永久显示
            self.target_marker_pub.publish(marker)
        else:
            #未确认的目标用临时标记
            marker = Marker()
            marker.header, marker.header.frame_id = header, "world"
            marker.id, marker.type, marker.action = class_id, Marker.SPHERE, Marker.ADD
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = coords[0], coords[1], 0.5
            marker.scale.x, marker.scale.y, marker.scale.z = 0.3, 0.3, 0.3
            colors = [(0, 1, 0), (1, 0, 0), (1, 1, 0)]
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = colors[class_id][0], colors[class_id][1], colors[class_id][2], 0.8
            marker.lifetime = rospy.Duration(1.0)
            self.target_marker_pub.publish(marker)

    def publish_final_average(self):
        rospy.loginfo("\n最终最优位置汇总\n\n")
        
        for class_id in self.best_detections:
            class_name = self.class_names[class_id]
            best_data = self.best_detections[class_id]
            model_name = self.target_model_names[class_id]
            
            if best_data['pos'] is None:
                rospy.loginfo(f"\n[identify_node]【{class_name}（{model_name}）】无有效检测结果\n\n")
                continue
            
            status = "已确认" if self.published_final[class_id] else "未确认"
            rospy.loginfo(f"\n[identify_node] {class_name}（{model_name}）】状态: {status}\n\n")
            rospy.loginfo(f"\n[identify_node] 最优置信度: {best_data['conf']:.2f}\n\n")
            rospy.loginfo(f"\n[identify_node] 最优位置: ({best_data['pos'][0]:.2f}, {best_data['pos'][1]:.2f})\n\n")

    def manual_calc_average(self, req):
        self.publish_final_average()
        return TriggerResponse(success=True, message="已输出所有目标最优结果")

if __name__ == "__main__":
    try:
        rospy.init_node("yolov5_final_position_localizer", anonymous=True)
        node = YOLOv5AbsoluteLocalizer()
        rospy.spin()
    except rospy.ROSInterruptException:
        node.publish_final_average()
        pass

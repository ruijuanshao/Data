#!/usr/bin/env python3
import cv2
import torch
import numpy as np
import time
import warnings
import os 
from simple_pid import PID
from std_msgs.msg import String 

warnings.filterwarnings("ignore", category=FutureWarning)

#配置区
username = os.getlogin()
YOLO_SOURCE_PATH = f"/home/{username}/catkin_ws/src/yolov5"
YOLO_MODEL_PATH = f"/home/{username}/catkin_ws/src/yolov5/runs/train/track/severe_track_best.pt"
USE_ROS = True                                   #是否使用ROS系统进行通信
CONF_THRESHOLD = 0.6                             #目标检测置信度阈值，过滤低置信度检测结果
REDETECTION_INTERVAL = 30                        #每隔30帧重新运行YOLO检测
MIN_BBOX_AREA = 50                               #最小目标框面积，过滤过小的误检测
TRACKER_TO_USE = cv2.legacy.TrackerCSRT_create   #选择CSRT跟踪器
ROS_IMAGE_TOPIC = "/iris_0/camera/image_raw"     #无人机相机图像话题
CMD_VEL_TOPIC = "/xtdrone/iris_0/cmd_vel_flu"    #无人机速度控制话题
TARGET_CLASS_ID = 1                              #目标类别ID（危重人员）

#控制核心配置
class DroneState:
    LOSTING, TRACKING, LANDING = "Losting", "Tracking", "Landing"

#相机内参相关配置
IMAGE_WIDTH, IMAGE_HEIGHT = 1280, 720            #图像分辨率
FX, FY = 369.502083, 369.502083                  #相机焦距（像素单位），用于将像素误差转换为角度误差
TARGET_HEIGHT = 0.0                              #目标高度（相对于无人机起飞点的高度）

#PID控制器参数（比例-积分-微分控制）
PID_XY_GAINS = {'Kp': 0.8, 'Ki': 0, 'Kd': 0}
PID_Z_GAINS = {'Kp': 0.5, 'Ki': 0, 'Kd': 0}

MAX_HORIZONTAL_SPEED, MAX_VERTICAL_SPEED = 0.8, 0.4

#控制方向符号（根据无人机坐标系与相机坐标系的映射关系调整）
CONTROL_SIGN = {
    'vy_sign': 1,                                #Y方向速度符号（左右方向）
    'vx_sign': 1,                                #X方向速度符号（前后方向）
    'vz_sign': 1                                 #Z方向速度符号（升降方向）
}
LOST_COUNTER_THRESHOLD = 10                      #目标丢失阈值

#ROS&全局变量
if USE_ROS:
    try:
        import rospy
        from sensor_msgs.msg import Image 
        from geometry_msgs.msg import PoseStamped, Twist, Pose
        from cv_bridge import CvBridge, CvBridgeError
        import math
        cv_bridge = CvBridge()                   #创建图像转换实例
    except Exception as e:
        print(f"\n[severe_track_node] ROS Error: {e}\n\n"); exit()

#跟踪器及状态变量
tracker, is_tracking, frame_count, latest_frame = None, False, 0, None
latest_height = -1.0                             #无人机当前高度
latest_pose = Pose()                             #无人机当前位姿

#ROS图像回调函数：将ROS图像消息转换为OpenCV格式并存储
def image_callback(msg): 
    global latest_frame; latest_frame = cv_bridge.imgmsg_to_cv2(msg, "bgr8")

#ROS位姿回调函数：更新无人机当前高度和位姿
def pose_callback(msg: PoseStamped):
    global latest_height
    latest_height = msg.pose.position.z
    global latest_pose
    latest_pose = msg.pose

#从检测结果中筛选最优目标：
#1.筛选出目标类别为TARGET_CLASS_ID的检测结果
#2.选择置信度最高的目标
def find_best_target(detections):
    healthy_tags = detections[detections[:, 5] == TARGET_CLASS_ID]
    if healthy_tags.size == 0: return None
    return max(list(healthy_tags), key=lambda x: x[4])

#控制器与主逻辑
class DroneController:
    def __init__(self):
        self.use_gpu = rospy.get_param("~use_gpu", True)

        self.state = DroneState.LOSTING
        self.lost_counter = 0
        self.image_center_u, self.image_center_v = IMAGE_WIDTH / 2.0, IMAGE_HEIGHT / 2.0

        #初始化PID控制器（水平方向控制图像中心对准，垂直方向控制高度）
        self.pid_vx = PID(**PID_XY_GAINS, output_limits=(-MAX_HORIZONTAL_SPEED, MAX_HORIZONTAL_SPEED))
        self.pid_vy = PID(**PID_XY_GAINS, output_limits=(-MAX_HORIZONTAL_SPEED, MAX_HORIZONTAL_SPEED))
        self.pid_vz = PID(**PID_Z_GAINS, output_limits=(-MAX_VERTICAL_SPEED, MAX_VERTICAL_SPEED))
        
        #水平PID的目标是图像中心，即误差为0
        self.pid_vx.setpoint = 0
        self.pid_vy.setpoint = 0

        #高度PID的目标是预设的目标高度
        self.pid_vz.setpoint = TARGET_HEIGHT
        self.cmd_vel_pub = rospy.Publisher(CMD_VEL_TOPIC, Twist, queue_size=1)
        self.pose_pub = rospy.Publisher("/zhihang2025/iris_bad_man/pose", Pose, queue_size=1)

        #complete_pub发布器，用于发布追踪完成信号
        self.complete_pub = rospy.Publisher("/severe_track_complete", String, queue_size=1)
        print("\n[severe_track_node] 无人机控制器已初始化\n\n")

    #通过图像中目标位置与中心的偏差，计算无人机所需速度，使目标保持在图像中心
    def update_control(self, bbox, current_height):         
        #低于或等于0.45m，悬停
        if current_height <= 0.45:
            self.state = DroneState.LANDING
            self.publish_velocity(0.0, 0.0, 0.0)
            from geometry_msgs.msg import Pose as PoseMsg
            msg = PoseMsg()
            msg.position.x = latest_pose.position.x
            msg.position.y = latest_pose.position.y
            self.pose_pub.publish(msg)
            rospy.loginfo(f"\n[severe_track_node] 危重人员跟踪坐标为 x={msg.position.x:.3f}, y={msg.position.y:.3f}\n\n")
            rospy.loginfo(f"\n[severe_track_node] 在{latest_pose.position.z:.3f}m高度发布坐标\n\n")

            #发布追踪完成信号
            self.complete_pub.publish(String(data="completed"))
            rospy.loginfo("\n[severe_track_node] 危重人员追踪完成，发送完成信号\n\n")
            rospy.signal_shutdown("\n[severe_track_node] 任务完成\n\n")
            return
        
        #1.处理目标丢失或高度数据无效的情况
        if bbox is None :
            self.lost_counter += 1             #增加丢失计数器
            
            #如果连续丢失目标超过阈值，则进入LOST状态
            if self.lost_counter > LOST_COUNTER_THRESHOLD and self.state not in [DroneState.LANDING]:
                self.state = DroneState.LOSTING
                print("\n[severe_track_node] 目标丢失时间过长。进入丢失状态\n\n")

            #根据当前状态执行无目标时的动作
            if self.state == DroneState.LOSTING:
                #丢失目标时缓慢上升，扩大视野范围
                self.publish_velocity(0, 0, 0)
            else:
                #其他情况，则悬停
                self.publish_velocity(0, 0, 0)
                self.lost_counter = 0
            return

        #2.如果检测到目标，重置丢失计数器并计算误差
        self.lost_counter = 0

        #计算目标中心坐标（边界框中心）
        target_u, target_v = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
        
        #计算水平方向上的角度误差 (像素误差→角度误差)，根据相机透视关系，像素偏差Δu对应的角度误差≈Δu/fx（弧度）
        error_alpha = (target_u - self.image_center_u) / FX  #对应无人机Y轴速度 (左右)
        error_beta = (target_v - self.image_center_v) / FY   #对应无人机X轴速度 (前后)

        #3.核心状态机逻辑
        if self.state == DroneState.LOSTING:
             #如果在LOST状态下重新找到了目标，则切换回跟踪下降状态
             print("\n[severe_track_node] 重新获取目标。恢复跟踪和下降\n\n")
             self.state = DroneState.TRACKING
             self.update_control(bbox, current_height)
        
        elif self.state == DroneState.TRACKING:
            #同时计算水平和垂直方向的速度指令
            vel_y = self.pid_vy(error_alpha)                 #根据水平像素误差计算左右速度
            vel_x = self.pid_vx(error_beta)                  #根据垂直像素误差计算前后速度
            vel_z = self.pid_vz(current_height)              #根据高度误差计算升降速度
            self.publish_velocity(vel_x, vel_y, vel_z)       #发送速度指令

    #将速度指令打包为ROS Twist消息并发布
    def publish_velocity(self, vx, vy, vz):
        twist_msg = Twist()
        #根据坐标系符号调整速度方向，并限制最大速度
        twist_msg.linear.x = np.clip(vx * CONTROL_SIGN['vx_sign'], -MAX_HORIZONTAL_SPEED, MAX_HORIZONTAL_SPEED)
        twist_msg.linear.y = np.clip(vy * CONTROL_SIGN['vy_sign'], -MAX_HORIZONTAL_SPEED, MAX_HORIZONTAL_SPEED)
        twist_msg.linear.z = np.clip(vz * CONTROL_SIGN['vz_sign'], -MAX_VERTICAL_SPEED, MAX_VERTICAL_SPEED)
        self.cmd_vel_pub.publish(twist_msg)

    #返回当前状态
    def get_state(self): return self.state

def main():
    global tracker, is_tracking, frame_count, latest_frame, latest_height

    #加载YOLOv5目标检测模型
    model = torch.hub.load(YOLO_SOURCE_PATH, 'custom', path=YOLO_MODEL_PATH, source='local')
    model.conf = CONF_THRESHOLD

    #初始化ROS节点
    rospy.init_node('visual_servoing_node', anonymous=True)

    #订阅相机图像话题
    rospy.Subscriber(ROS_IMAGE_TOPIC, Image, image_callback, queue_size=1, buff_size=2**24)

    #订阅无人机位姿话题
    rospy.Subscriber("/iris_0/mavros/vision_pose/pose", PoseStamped, pose_callback, queue_size=1)

    #创建无人机控制器实例
    controller = DroneController()
    print("\n[severe_track_node] 等待第一帧图像\n\n")

    #等待第一帧图像接收完成
    while latest_frame is None and not rospy.is_shutdown(): rospy.sleep(0.1)

    if rospy.is_shutdown(): return
    print("\n[severe_track_node] 视觉节点已启动\n\n")

    #执行跟踪与控制
    while not rospy.is_shutdown():
        if latest_frame is None: 
            rospy.sleep(0.01)
            continue
        
        frame = latest_frame.copy()                          #复制当前图像（避免多线程冲突）
        display_frame = frame.copy()                         #用于可视化的图像副本
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   #转换为RGB格式
        current_bbox = None                                  #当前目标边界框
        #判断是否需要运行YOLO检测：未跟踪状态或达到重检测间隔
        run_yolo = not is_tracking or frame_count % REDETECTION_INTERVAL == 0
        frame_count += 1                                     #帧计数器递增

        #跟踪模式：使用跟踪器更新目标位置
        if is_tracking and not run_yolo:
            ok, bbox = tracker.update(frame)
            if ok and (bbox[2] * bbox[3] > 0): #确保BBox有效
                current_bbox = bbox
            else: 
                is_tracking = False
                run_yolo = True

        #检测模式：使用YOLO重新检测目标（解决跟踪漂移）
        if run_yolo:
            results = model(frame_rgb)
            detections = results.xyxy[0].cpu().numpy()
            best_target = find_best_target(detections)
            if best_target is not None:
                box = best_target[:4]
                #检查边界框面积是否符合要求（过滤小目标）
                if (box[2]-box[0]) * (box[3]-box[1]) > MIN_BBOX_AREA:
                    current_bbox = (int(box[0]), int(box[1]), int(box[2]-box[0]), int(box[3]-box[1]))
                    tracker = TRACKER_TO_USE()
                    tracker.init(frame, current_bbox)
                    is_tracking = True
            else: 
                is_tracking = False

        #更新控制器（根据目标位置和高度计算速度指令）
        controller.update_control(current_bbox, latest_height)

        #可视化目标跟踪结果
        if current_bbox:
            p1 = (int(current_bbox[0]), int(current_bbox[1]))
            p2 = (int(current_bbox[0] + current_bbox[2]), int(current_bbox[1] + current_bbox[3]))
            color = (0, 255, 0) if is_tracking and not run_yolo else (255, 0, 0)
            cv2.rectangle(display_frame, p1, p2, color, 2, 1)
            cv2.putText(display_frame, "Tracking", (p1[0], p1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        #绘制系统状态信息
        state_text = f"State: {controller.get_state()}"
        height_text = f"Height: {latest_height:.2f} m"
        cv2.putText(display_frame, state_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(display_frame, height_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.imshow("Visual Servoing", display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            break

    cv2.destroyAllWindows()
    if USE_ROS and not rospy.is_shutdown():
        print("\n[severe_track_node] 开始关闭，向无人机发送零速度指令\n\n")
        #发送一个空的Twist消息，所有值默认为0
        controller.cmd_vel_pub.publish(Twist()) 
        rospy.sleep(0.5) #保证消息有时间发送


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        print("\n[severe_track_node] ROS节点被中断\n\n")
    except Exception as e:
        print(f"\n[severe_track_node] 发生意外错误: {e}\n\n")
    finally:
        #任何退出情况下都尝试发送停止命令
        if USE_ROS and not rospy.is_shutdown():
            print("\n[severe_track_node] 最终关闭: 发送零速度指令\n\n")
            #创建临时发布器，确保在控制器实例可能失效时仍能发送指令
            pub = rospy.Publisher(CMD_VEL_TOPIC, Twist, queue_size=1)
            rospy.sleep(0.1)
            pub.publish(Twist())
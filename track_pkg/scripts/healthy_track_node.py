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

#YOLO和ROS相关配置
username = os.getlogin()
YOLO_SOURCE_PATH = f"/home/{username}/catkin_ws/src/yolov5"
YOLO_MODEL_PATH = f"/home/{username}/catkin_ws/src/yolov5/runs/train/track/healthy_track_best.pt"
USE_ROS = True                                          #启用ROS通信
CONF_THRESHOLD = 0.6                                    #目标检测置信度阈值
REDETECTION_INTERVAL = 15                               #跟踪器重检测间隔
MIN_BBOX_AREA = 50                                      #最小目标框面积
TRACKER_TO_USE = cv2.legacy.TrackerCSRT_create          #CSRT跟踪器
ROS_IMAGE_TOPIC = "/iris_0/camera/image_raw"            #相机图像话题
CMD_VEL_TOPIC = "/xtdrone/iris_0/cmd_vel_flu"           #速度控制话题
POSE_TOPIC = "/iris_0/mavros/vision_pose/pose"          #无人机位姿话题
TARGET_CLASS_ID = 0                                     #目标类别ID（健康人员）
white_ratio = 0.0
WHITE_RATIO_THRESHOLD = 15.0

#控制核心配置
class DroneState:
    LOSTING, TRACKING, LANDING = "Losting", "Tracking", "Landing"

#相机参数与控制目标
IMAGE_WIDTH, IMAGE_HEIGHT = 1280, 720                   #图像分辨率
FX, FY = 369.502083, 369.502083                         #相机焦距（像素），用于像素误差→角度误差转换
TARGET_HEIGHT = 0.0                                     #最终目标高度（相对起飞点）

#根据无人机高度动态调整PID参数
GAIN_SCHEDULING_CONFIG = {
    'high_alt': 10.0,                                   #高空阈值
    'low_alt': 2.0,                                     #低空阈值
    'base_kp': 1.0,                                     #高空比例增益
    'max_kp': 2.0,                                      #低空比例增益
    'base_kd': 0.1,                                     #高空微分增益
    'max_kd': 0.2,                                      #低空微分增益
}
BASE_KI = 0.05                                          #积分增益
PID_Z_GAINS = {'Kp': 0.8, 'Ki': 0.1, 'Kd': 0.0}         #高度控制PID参数
FEED_FORWARD_GAIN = 0.3                                 #前馈控制增益（补偿目标运动趋势

#速度限制（安全约束）
MAX_HORIZONTAL_SPEED, MAX_VERTICAL_SPEED, MAX_YAW_RATE = 1.0, 0.5, 0.5

#坐标系符号映射（根据相机与无人机安装方向调整）
CONTROL_SIGN = {'vy_sign': 1, 'vx_sign': 1, 'vz_sign': 1}
LOST_COUNTER_THRESHOLD = 20                             #目标丢失判定阈值

#ROS&全局变量
if USE_ROS:
    try:
        import rospy
        from sensor_msgs.msg import Image 
        from geometry_msgs.msg import PoseStamped, Twist, Pose
        from cv_bridge import CvBridge, CvBridgeError
        import math
        cv_bridge = CvBridge()                          #ROS图像与OpenCV转换工具
    except Exception as e:
        print(f"\n[healthy_track_node] ROS import Error: {e}\n\n"); exit()

#全局共享数据类
class SharedData:
    def __init__(self):
        self.latest_frame = None                       #最新图像帧
        self.latest_height = -1.0                      #最新高度
        self.latest_pose = Pose()                      #最新位姿
shared_data = SharedData()

#相机图像回调：将ROS图像转换为OpenCV格式并存储
def image_callback(msg): 
    shared_data.latest_frame = cv_bridge.imgmsg_to_cv2(msg, "bgr8")

#位姿回调：更新无人机高度和位姿
def pose_callback(msg: PoseStamped):
    shared_data.latest_height = msg.pose.position.z
    shared_data.latest_pose = msg.pose

#从检测结果中筛选最优目标：
#1.筛选出目标类别为TARGET_CLASS_ID的检测结果
#2. 选择边界框面积最大的目标
def find_best_target(detections):
    healthy_tags = detections[detections[:, 5] == TARGET_CLASS_ID]
    if healthy_tags.size == 0: return None
    return max(list(healthy_tags), key=lambda x: (x[2]-x[0])*(x[3]-x[1]))

def white_callback(msg):
    global white_ratio
    try:
        img = cv_bridge.imgmsg_to_cv2(msg, 'bgr8')
        if img is None or img.size == 0:
            return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)              
        white_mask = gray > 245                                   
        white_ratio = np.sum(white_mask) / white_mask.size * 100  
    except CvBridgeError as e:
        rospy.logerr_throttle(5.0, f"\nWhite callback CvBridge error: {e}\n\n")


#控制器类
class DroneController:
    def __init__(self):
        self.state = DroneState.LOSTING
        self.lost_counter = 0
        self.image_center_u, self.image_center_v = IMAGE_WIDTH / 2.0, IMAGE_HEIGHT / 2.0
        
        rospy.loginfo("\n[healthy_track_node] 初始化PID控制器，启用连续增益调度\n\n")

        #初始PID参数（高空参数）
        initial_gains = {'Kp': GAIN_SCHEDULING_CONFIG['base_kp'], 'Ki': BASE_KI, 'Kd': GAIN_SCHEDULING_CONFIG['base_kd']}
        self.pid_vx = PID(**initial_gains, output_limits=(-MAX_HORIZONTAL_SPEED, MAX_HORIZONTAL_SPEED))
        self.pid_vy = PID(**initial_gains, output_limits=(-MAX_HORIZONTAL_SPEED, MAX_HORIZONTAL_SPEED))
        self.pid_vz = PID(**PID_Z_GAINS, output_limits=(-MAX_VERTICAL_SPEED, MAX_VERTICAL_SPEED))

        #PID目标值：水平方向对准图像中心（误差=0），垂直方向对准目标高度
        self.pid_vx.setpoint = 0
        self.pid_vy.setpoint = 0
        self.pid_vz.setpoint = TARGET_HEIGHT

        #存储历史误差与时间（用于微分计算和前馈控制）
        self.last_error_alpha = 0.0
        self.last_error_beta = 0.0
        self.last_time = time.time()

        #ROS发布器
        self.cmd_vel_pub = rospy.Publisher(CMD_VEL_TOPIC, Twist, queue_size=1)
        self.pose_pub = rospy.Publisher("/zhihang2025/iris_healthy_man/pose", Pose, queue_size=1)
        self.complete_pub = rospy.Publisher("/healthy_track_complete", String, queue_size=1)
        print("\n[healthy_track_node] 无人机控制器初始化完成，包含完整最终接近逻辑\n\n")

    #根据当前高度动态计算PID的Kp和Kd参数，基于高度在[low_alt, high_alt]区间内的比例进行线性插值
    def calculate_gains(self, height):
        cfg = GAIN_SCHEDULING_CONFIG
        high_alt, low_alt = cfg['high_alt'], cfg['low_alt']

        if height >= high_alt:
            #高空：使用基础参数
            kp, kd = cfg['base_kp'], cfg['base_kd']
        elif height <= low_alt:
            #低空：使用最大参数
            kp, kd = cfg['max_kp'], cfg['max_kd']
        else:
            #中间高度：线性插值（平滑过渡）
            ratio = (high_alt - height) / (high_alt - low_alt)
            kp = cfg['base_kp'] + (cfg['max_kp'] - cfg['base_kp']) * ratio
            kd = cfg['base_kd'] + (cfg['max_kd'] - cfg['base_kd']) * ratio
        return kp, kd

    def update_control(self, bbox, current_height):
        #动态更新PID增益
        if current_height > 6.5:
            kp, kd = self.calculate_gains(current_height)
            self.pid_vx.tunings = (kp, BASE_KI, kd)
            self.pid_vy.tunings = (kp, BASE_KI, kd)

        #阶段3:最终悬停(H<=0.5m)
        if current_height <= 0.5:
            self.state = DroneState.LANDING
            self.publish_velocity(0.0, 0.0, 0.0)

            if white_ratio >= WHITE_RATIO_THRESHOLD:
                #发布目标位置
                pose_msg = Pose()
                pose_msg.position.x = shared_data.latest_pose.position.x
                pose_msg.position.y = shared_data.latest_pose.position.y
                self.pose_pub.publish(pose_msg)
                rospy.loginfo(f"\n[healthy_track_node] 健康人员跟踪坐标为 x={pose_msg.position.x:.3f}, y={pose_msg.position.y:.3f}\n\n")
                rospy.loginfo(f"\n[healthy_track_node] 在{shared_data.latest_pose.position.z:.3f}m高度发布坐标\n\n")
                self.complete_pub.publish(String(data="completed"))
                rospy.loginfo("\n[healthy_track_node] 健康人员追踪完成，发送完成信号\n\n")
                rospy.signal_shutdown("\n[healthy_track_node] 任务完成\n\n")
            return

        #阶段2:恒速下降(0.5m<H<=6.5m)
        elif current_height <= 6.5:
            self.state = DroneState.TRACKING

            #根据高度调整下降速度（低空减速，避免过冲）
            if current_height >=1.3 : const_vz = -0.3
            else : const_vz= -0.1

            final_vel_x, final_vel_y = 0.0, 0.0
            if bbox is not None:
                #计算目标中心与图像中心的误差
                target_u, target_v = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
                error_alpha = (target_u - self.image_center_u) / FX
                error_beta = (target_v - self.image_center_v) / FY
                #前馈控制计算（核心：预测目标运动趋势，提前补偿）
                current_time = time.time()
                dt = current_time - self.last_time
                ff_vel_y, ff_vel_x = 0.0, 0.0
                if dt > 1e-6:
                    #计算误差变化率（目标运动速度的间接反映）
                    vel_alpha = (error_alpha - self.last_error_alpha) / dt
                    vel_beta = (error_beta - self.last_error_beta) / dt
                    #前馈补偿：根据误差变化率提前调整速度
                    ff_vel_y = FEED_FORWARD_GAIN * vel_alpha
                    ff_vel_x = FEED_FORWARD_GAIN * vel_beta

                #更新历史数据
                self.last_error_alpha = error_alpha
                self.last_error_beta = error_beta
                self.last_time = current_time

                #总速度=PID输出+前馈补偿（提升动态响应
                pid_vel_y = self.pid_vy(error_alpha)
                pid_vel_x = self.pid_vx(error_beta)
                final_vel_y = pid_vel_y + ff_vel_y
                final_vel_x = pid_vel_x + ff_vel_x

            #发布速度指令
            self.publish_velocity(final_vel_x, final_vel_y, const_vz)
            return

        #阶段1:常规跟踪(H>1.0m)
        if bbox is None:
            self.lost_counter += 1
            if self.lost_counter > LOST_COUNTER_THRESHOLD:
                if self.state != DroneState.LOSTING: self.state = DroneState.LOSTING
                self.publish_velocity(0, 0, -0.2)
            else: self.publish_velocity(0, 0, 0)
            return

        #检测到目标，重置丢失计数器
        self.lost_counter = 0

        # 计算目标中心与图像中心的误差
        target_u, target_v = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
        error_alpha = (target_u - self.image_center_u) / FX
        error_beta = (target_v - self.image_center_v) / FY

        #前馈控制计算
        current_time = time.time()
        dt = current_time - self.last_time
        ff_vel_y, ff_vel_x = 0.0, 0.0

        #仅在跟踪状态且时间间隔有效时计算前馈
        if dt > 1e-6 and self.state == DroneState.TRACKING:

            #计算误差变化率（反映目标运动趋势）
            vel_alpha = (error_alpha - self.last_error_alpha) / dt
            vel_beta = (error_beta - self.last_error_beta) / dt

            #前馈补偿：根据误差变化率提前施加控制量
            ff_vel_y = FEED_FORWARD_GAIN * vel_alpha
            ff_vel_x = FEED_FORWARD_GAIN * vel_beta

        #更新历史数据
        self.last_error_alpha = error_alpha
        self.last_error_beta = error_beta
        self.last_time = current_time

        #状态切换逻辑：从丢失到跟踪
        if self.state == DroneState.LOSTING:
             self.state = DroneState.TRACKING

             #重置PID控制器
             self.pid_vx.reset()
             self.pid_vy.reset()
             self.pid_vz.reset()

             #初始化历史误差
             self.last_time = time.time()
             self.last_error_alpha = error_alpha
             self.last_error_beta = error_beta

        #跟踪状态下的控制输出
        elif self.state == DroneState.TRACKING:
            #PID控制器计算基本控制量
            pid_vel_y = self.pid_vy(error_alpha)
            pid_vel_x = self.pid_vx(error_beta)
            vel_z = self.pid_vz(current_height)

            #总控制量=PID输出+前馈补偿
            final_vel_y = pid_vel_y + ff_vel_y
            final_vel_x = pid_vel_x + ff_vel_x
            self.publish_velocity(final_vel_x, final_vel_y, vel_z)

    def publish_velocity(self, vx, vy, vz, yaw_rate=0):
        twist_msg = Twist()
        #水平速度限幅（X方向：前后）
        twist_msg.linear.x = np.clip(vx * CONTROL_SIGN['vx_sign'], -MAX_HORIZONTAL_SPEED, MAX_HORIZONTAL_SPEED)
        #水平速度限幅（Y方向：左右）
        twist_msg.linear.y = np.clip(vy * CONTROL_SIGN['vy_sign'], -MAX_HORIZONTAL_SPEED, MAX_HORIZONTAL_SPEED)
        #垂直速度限幅（Z方向：升降）
        twist_msg.linear.z = np.clip(vz * CONTROL_SIGN['vz_sign'], -MAX_VERTICAL_SPEED, MAX_VERTICAL_SPEED)
        #偏航角速度限幅（旋转）
        twist_msg.angular.z = np.clip(yaw_rate, -MAX_YAW_RATE, MAX_YAW_RATE)
        self.cmd_vel_pub.publish(twist_msg)

    #返回当前状态
    def get_state(self): return self.state

#主函数
def main():
    rospy.init_node('advanced_visual_servoing_node', anonymous=True)

    #从rosparam读取模型与阈值配置
    yolo_source_path = rospy.get_param("~yolo_source_path", YOLO_SOURCE_PATH)
    yolo_model_path = rospy.get_param("~model_path", YOLO_MODEL_PATH)
    conf_threshold = float(rospy.get_param("~conf_threshold", CONF_THRESHOLD))
    iou_threshold = float(rospy.get_param("~iou_threshold", 0.45))
    use_gpu = bool(rospy.get_param("~use_gpu", True))
    camera_topic = rospy.get_param("~camera_topic", ROS_IMAGE_TOPIC)

    rospy.loginfo(f"\n[healthy_track_node] YOLO路径: {yolo_source_path}  模型: {yolo_model_path}  置信度阈值: {conf_threshold}  IOU阈值: {iou_threshold}  使用GPU: {use_gpu}\n\n")

    #加载模型（force_reload+设置iou+根据use_gpu切换设备）
    try:
        model = torch.hub.load(
            yolo_source_path,
            'custom',
            path=yolo_model_path,
            source='local',
            force_reload=True
        )
        model.conf = conf_threshold

        try:
            model.iou = iou_threshold
        except Exception:
            rospy.logdebug("\n[healthy_track_node] 未找到model.iou属性，跳过设置IOU阈值\n\n")

        #根据配置选择计算设备
        if use_gpu and torch.cuda.is_available():
            model.cuda()
            rospy.loginfo("\n[healthy_track_node] YOLO模型已移至GPU (cuda)\n\n")
        else:
            model.cpu()
            rospy.loginfo("\n[healthy_track_node] YOLO模型使用CPU\n\n")
        rospy.loginfo("\n[healthy_track_node] YOLOv5模型加载成功\n\n")
    except Exception as e:
        rospy.logerr(f"\n[healthy_track_node] 加载YOLOv5模型失败: {e}\n\n")
        rospy.signal_shutdown("\n[healthy_track_node] 模型加载失败\n\n")
        return

    #订阅话题
    rospy.Subscriber(camera_topic, Image, image_callback, queue_size=1, buff_size=2**24)
    rospy.Subscriber(camera_topic, Image, white_callback, queue_size=1, buff_size=2**24)
    rospy.Subscriber(POSE_TOPIC, PoseStamped, pose_callback, queue_size=1)

    controller = DroneController()                     #创建控制器实例
    tracker, is_tracking, frame_count = None, False, 0 #跟踪器状态变量
    
    rospy.loginfo("\n[healthy_track_node] 等待第一帧图像\n\n")

    while shared_data.latest_frame is None and not rospy.is_shutdown(): rospy.sleep(0.1)

    if rospy.is_shutdown(): return
    rospy.loginfo("\n[healthy_track_node] 视觉节点已启动\n\n")
    
    # 1. 创建窗口并设置为可调整大小（WINDOW_NORMAL）
    cv2.namedWindow("[healthy_track_node] Advanced Visual Servoing", cv2.WINDOW_NORMAL)
    # 2. 可选：设置初始窗口大小（例如800x600，根据需要调整）
    cv2.resizeWindow("[healthy_track_node] Advanced Visual Servoing", 800, 600)

    while not rospy.is_shutdown():
        raw_frame = shared_data.latest_frame.copy()
        current_bbox = None
        h = shared_data.latest_height

        use_roi = (2.0<h < 13.0)
        if use_roi:
            roi_h = raw_frame.shape[0] // 2              
            roi_y0 = raw_frame.shape[0] - roi_h         
            roi_y0 = max(0, min(roi_y0, raw_frame.shape[0] - 1))
            roi_h = min(roi_h, raw_frame.shape[0] - roi_y0)
            frame_roi = raw_frame[roi_y0:roi_y0+roi_h, :]  
        else:
            roi_y0 = 0
            frame_roi = raw_frame

        #跟踪器速度快但易漂移，定期用YOLO重检测修正位置
        run_yolo = not is_tracking or (frame_count % REDETECTION_INTERVAL == 0)
        frame_count += 1

        #1.用frame_roi做跟踪
        if is_tracking and not run_yolo:
            ok, roi_bbox = tracker.update(frame_roi)
            if ok and roi_bbox[2] > 0 and roi_bbox[3] > 0:
                #roi_bbox仍是在frame_roi坐标系，先转成全局坐标再给控制器
                global_bbox = (roi_bbox[0],
                               roi_bbox[1] + roi_y0,
                               roi_bbox[2],
                               roi_bbox[3])
                current_bbox = global_bbox
            else:
                is_tracking = False
                run_yolo = True

        #2.用frame_roi做YOLO
        if run_yolo:
            #YOLO模型输入为RGB格式，需转换
            results = model(cv2.cvtColor(frame_roi, cv2.COLOR_BGR2RGB))
            detections = results.xyxy[0].cpu().numpy()
            best_target = find_best_target(detections)
            if best_target is not None:
                x1, y1, x2, y2 = best_target[:4]           #提取边界框坐标
                w, h_box = x2 - x1, y2 - y1                #计算宽高
                if w * h_box > MIN_BBOX_AREA:              #过滤过小目标（噪声）
                    #在frame_roi里初始化tracker
                    tracker = TRACKER_TO_USE()
                    roi_bbox = (int(x1), int(y1), int(w), int(h_box))
                    tracker.init(frame_roi, roi_bbox)
                    is_tracking = True
                    #映射回全局坐标
                    current_bbox = (int(x1),
                                    int(y1 + roi_y0),
                                    int(w),
                                    int(h_box))
            else:
                is_tracking = False

        #调用控制器更新速度指令
        controller.update_control(current_bbox, shared_data.latest_height)
        #可视化（调试与监控）
        display_frame = raw_frame.copy()

        if current_bbox:
            #绘制目标边界框
            p1 = (int(current_bbox[0]), int(current_bbox[1])); p2 = (int(p1[0] + current_bbox[2]), int(p1[1] + current_bbox[3]))
            color = (0, 0, 255) if run_yolo else (0, 255, 0)
            label = "YOLO" if run_yolo else "Tracker"
            cv2.rectangle(display_frame, p1, p2, color, 2, 1)
            cv2.putText(display_frame, label, (p1[0], p1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        #显示状态信息
        state_text = f"State: {controller.get_state()}"; height_text = f"Height: {shared_data.latest_height:.2f} m"
        cv2.putText(display_frame, state_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(display_frame, height_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        #显示可视化窗口
        cv2.imshow("[healthy_track_node] Advanced Visual Servoing", display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            rospy.signal_shutdown("\n[healthy_track_node] 用户按下'q'键退出\n\n"); break

    cv2.destroyAllWindows()
    if not rospy.is_shutdown():
        rospy.loginfo("\n[healthy_track_node] 开始关闭，向无人机发送零速度指令\n\n")
        controller.publish_velocity(0, 0, 0)

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        print("\n[healthy_track_node] ROS节点被中断\n\n")
    except Exception as e:
        print(f"\n[healthy_track_node] 发生意外错误:  {e}\n\n")
    finally:
        #任何退出情况下都尝试发送停止命令
        if USE_ROS and not rospy.is_shutdown():
            print("\n[healthy_track_node] 最终关闭: 发送零速度指令\n\n")
            try:
                #创建临时发布器，确保在控制器实例可能失效时仍能发送指令
                pub = rospy.Publisher(CMD_VEL_TOPIC, Twist, queue_size=1)
                rospy.sleep(0.1); pub.publish(Twist())
            except Exception as final_e:
                print(f"\n[healthy_track_node] 最终关闭过程中发生错误:{final_e}\n\n")

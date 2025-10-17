#include <ros/ros.h>
#include <ros/package.h>
#include <geometry_msgs/Pose.h>
#include <geometry_msgs/Twist.h>
#include <geometry_msgs/PoseStamped.h>
#include <mavros_msgs/State.h>
#include <std_msgs/String.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <fly_pkg/NodeStatus.h>
#include <fly_pkg/ControlCommand.h>

bool is_task_started = false;                   //任务启动标志位
bool has_received_disarm = false;               //记录是否收到固定翼锁桨指令（DISARM）

static mavros_msgs::State current_state;        //飞控当前模式/解锁状态
static geometry_msgs::PoseStamped current_pose; //当前里程计数据，速度/位置
static geometry_msgs::Pose downtown_pose;       //禁飞区数据

//搜寻情况全局结构体
struct SearchStatus {
    bool received_downtown = false;
    bool first_found = false;
    bool second_found = false;
    bool third_found = false;
} search_status;

//禁飞区结构体
struct NoFlyZone {
    double center_x;                            //禁飞区圆心x轴坐标
    double center_y;                            //禁飞区圆心y轴坐标
    double radius;                              //禁止区圆半径
};

//航点结构体
struct Point {
    double x;                                   //航点x轴坐标
    double y;                                   //航点y轴坐标
    double z;                                   //航点z轴坐标
    bool is_critical;                           //航点是否不可修改
    std::string step;                           //该航点所处步骤
};

//割草式路径配置结构体
struct LawnmowerParameter {
    double scan_width = 200.0;                  //扫描区域总宽度(X轴方向)
    double scan_height = 400.0;                 //扫描区域总高度(Y轴方向)
    double scan_spacing = 40.0;                 //扫描宽度
    double cruise_altitude = 18.0;              //飞控高度
};

//所有参数结构体
struct Parameter {
    double cruise_altitude = 18.0;              //飞控高度(m)
    double safety_distance = 10.0;              //安全距离(m)
    double position_tolerance = 5.0;            //抵达位置容差范围(m)
    double switch_radius = 50.0;                //切换模式距离(m)
    double correction_radius = 60.0;            //修正半径(m)
    double home_x = 0.0;                        //起点x轴坐标(m)
    double home_y = 0.0;                        //起点y轴坐标(m)
};

//回调函数更新状态
void state_callback(const mavros_msgs::State::ConstPtr& msg) {
    current_state = *msg;
}

void pose_callback(const geometry_msgs::PoseStamped::ConstPtr& msg) {
    current_pose = *msg;
}

//更新禁飞区数据
void downtown_callback(const geometry_msgs::Pose::ConstPtr& msg) {
    downtown_pose = *msg;
    search_status.received_downtown = true;
}

//回调函数更新搜寻情况
void first_callback(const geometry_msgs::Pose::ConstPtr& msg) {
    search_status.first_found = true;
}

void second_callback(const geometry_msgs::Pose::ConstPtr& msg) {
    search_status.second_found = true;
}

void third_callback(const geometry_msgs::Pose::ConstPtr& msg) {
    search_status.third_found = true;
}

//订阅主控制节点的控制指令，收到主控制节点start指令再启动
void command_callback(const fly_pkg::ControlCommand::ConstPtr& msg) {
    if (msg->node_name == "vtol_offboard_node" && msg->command == "start") {
        ROS_INFO("\n[vtol_offboard_node] 收到主控制器的启动指令\n\n");
        is_task_started = true; //设置任务启动标志位
    }
}

void xtdrone_cmd_callback(const std_msgs::String::ConstPtr& msg) {
    //仅处理DISARM指令并打印日志
    if (msg->data == "DISARM") {
        has_received_disarm = true;
        ROS_INFO("\n[vtol_offboard_node] 收到来自 /xtdrone/standard_vtol_0/cmd 的锁桨指令\n\n");
    }
}

//距离计算函数
double distance(double x1, double y1, double x2, double y2) {
    return hypot(x2 - x1, y2 - y1); //二维欧氏距离
}

//判断点是否在禁飞区函数
bool inNoFlyZone(double x, double y, const std::vector<NoFlyZone>& zones) {
    for (const auto& zone : zones) {
        if (distance(x, y, zone.center_x, zone.center_y) <= zone.radius) { //判断点是否在圆内
            return true;
        }
    }
    return false;
}

//判断路径是否不经过禁飞区函数
bool isPathSafe(double x1, double y1, double x2, double y2, const std::vector<NoFlyZone>& zones, double safety_distance) {
    for (const auto& zone : zones) {
        //计算线到圆心的距离
        double A = y2 - y1;
        double B = x1 - x2;
        double C = x2 * y1 - x1 * y2;
        double d = fabs(A * zone.center_x + B * zone.center_y + C) / hypot(A, B);
        double extend_radius = zone.radius + safety_distance;
        if (d < extend_radius) { //判断线是否与圆相接
            double dot1 = (x2 - x1) * (zone.center_x - x1) + (y2 - y1) * (zone.center_y - y1);
            double dot2 = (x1 - x2) * (zone.center_x - x2) + (y1 - y2) * (zone.center_y - y2);
            if (dot1 > 0 && dot2 > 0) { //判断投影点是否在线段上
                return false;
            }
        }
    }
    return true;
}

//生成新航点规避禁飞区函数
Point createNewPoint(const Point& start, const NoFlyZone& zone, bool left_side, const Parameter& pa) {
    //计算起点到圆心的连线长度
    double dx = zone.center_x - start.x;
    double dy = zone.center_y - start.y;
    double D = hypot(dx, dy);
    double r = zone.radius;

    //计算起点指向圆心方向的角度base
    double base = atan2(dy, dx);

    //计算半径与起点圆心连线的夹角α
    double alpha = acos(r / D);

    //计算左折/右折后的新角度θ
    double theta = left_side ? (base + alpha) : (base - alpha);

    //计算切点坐标(tx, ty)
    double tx = zone.center_x - r * cos(theta);
    double ty = zone.center_y - r * sin(theta);

    //计算圆心到切点的法向单位向量(ux,uy)
    double ux = (tx - zone.center_x) / r;
    double uy = (ty - zone.center_y) / r;

    //计算新的安全航点，即沿圆心到切点的法向量外移足够的安全距离
    double extend = r + pa.safety_distance;
    Point np;
    np.x = zone.center_x + ux * extend;
    np.y = zone.center_y + uy * extend;
    np.z = pa.cruise_altitude;
    np.is_critical = false;

    return np;
}

//生成安全路线规避禁飞区函数
std::vector<Point> createSafePath(double start_x, double start_y, double target_x, double target_y, const std::vector<NoFlyZone>& zones, const Parameter& pa) {
    std::vector<Point> path;
    Point current{ start_x, start_y, pa.cruise_altitude, false, "start" };

    //若起点到终点的连线绕开所有禁飞区，即路线安全，则直达
    if (isPathSafe(start_x, start_y, target_x, target_y, zones, pa.safety_distance)) {
        path.push_back({ target_x, target_y, pa.cruise_altitude, true, "直接到达目标" });
        return path;
    }

    //否则，迭代切线规避禁飞区，最多迭代10次
    for (int iter = 0; iter < 10; iter++) {
        if (isPathSafe(current.x, current.y, target_x, target_y, zones, pa.safety_distance)) {
            path.push_back({ target_x, target_y, pa.cruise_altitude, true, "最终目标" });
            break;
        }
        //找到当前路径与其扩展圆相交距离最小的禁飞区
        double min_d = 1e9;
        NoFlyZone min_z = zones[0];
        for (auto& z : zones) {
            if (!isPathSafe(current.x, current.y, target_x, target_y, { z }, pa.safety_distance)) {
                double d = distance(current.x, current.y, z.center_x, z.center_y) - z.radius;
                if (d < min_d) {
                    min_d = d;
                    min_z = z;
                }
            }
        }

        //对该禁飞区生成左右两个新航点，选取离目标点更近的一侧
        Point lt = createNewPoint(current, min_z, true, pa);
        Point rt = createNewPoint(current, min_z, false, pa);
        double dl = distance(lt.x, lt.y, target_x, target_y);
        double dr = distance(rt.x, rt.y, target_x, target_y);
        Point next = (dl < dr ? lt : rt);

        //用原始半径（safety_dist=0）校验新航点的路线不穿越禁飞区，否则跳过重试
        if (!isPathSafe(current.x, current.y, next.x, next.y, zones, 0.0)) {
            continue;
        }

        //继续判断新的点是否能直达，否则继续生成新航点
        path.push_back(next);
        current = next;
    }
    return path;
}

//航线实现函数
template<typename F>
void executeFlight(ros::Publisher& cmd_vel_pub, ros::Publisher& cmd_pose_pub, double sx, double sy, double ex, double ey, Parameter& pa, ros::Rate& rate, const std::vector<NoFlyZone>& zones, F planner, bool landing) {
    auto path = planner(sx, sy, ex, ey, zones, pa);
    //调用路径规划函数，如果规划失败，则立即报错并退出
    if (path.empty()) {
        ROS_ERROR("\n[vtol_offboard_node] 路径规划失败!\n\n");
        return;
    }

    //逐个执行路径中的每个航点
    ros::Time last_log = ros::Time::now();
    for (size_t i = 0; i < path.size(); i++) {
        auto& wp = path[i];
        ROS_INFO("\n[vtol_offboard_node] 步骤 %zu/%zu: %s (%.1f, %.1f)\n\n", i + 1, path.size(), wp.step.c_str(), wp.x, wp.y);
        ros::Time seg_start = ros::Time::now();

        //此循环不断发布目标指令控制无人机向当前路径点wp靠近，直到到达容差范围为止
        while (ros::ok()) {
            double cx = current_pose.pose.position.x;
            double cy = current_pose.pose.position.y;

            //检查是否进入禁飞区，如果是，则立即重新规划路径并重新开始整条路径
            if (inNoFlyZone(cx, cy, zones)) {
                ROS_ERROR("\n[vtol_offboard_node] 进入禁飞区! 飞行失败!\n\n");
                return;
            }

            double dist = distance(wp.x, wp.y, cx, cy);
            double dist_home = distance(ex, ey, cx, cy);
            geometry_msgs::Pose pose_msg;
            pose_msg.position.x = wp.x - pa.home_x;
            pose_msg.position.y = wp.y - pa.home_y;
            pose_msg.position.z = pa.cruise_altitude;
            pose_msg.orientation.w = 1.0;
            cmd_pose_pub.publish(pose_msg);

            //若接下来需要降落，则提前结束航行
            if (landing && dist_home <= pa.switch_radius) {
                ROS_INFO("\n[vtol_offboard_node] 在距离 %.1fm 内切换多旋翼模式\n\n", pa.switch_radius);
                break;
            }

            //到达容差范围内后航行完成
            if (dist <= pa.position_tolerance) break;

            ros::spinOnce();
            rate.sleep();
        }
    }
}

//生成割草式路径函数
std::vector<Point> generateLawnmowerPath(double start_x, double start_y, const LawnmowerParameter& lpa, const std::vector<NoFlyZone>& zones, bool left_side) {
    std::vector<Point> path;

    //计算需要的扫描轮数
    const int num = std::ceil(lpa.scan_width / lpa.scan_spacing);
    ROS_INFO("\n[vtol_offboard_node] 生成割草式扫描路径 | 扫描轮数: %d | 扫描间距: %.1fm\n\n", num, lpa.scan_spacing);

    bool reverse = false;
    if (left_side) reverse = true;
    double y_min = start_y - lpa.scan_height / 2;
    double y_max = start_y + lpa.scan_height / 2;

    for (int i = 0; i < num; i++) {
        //当前扫描线的X坐标和Y轴起点终点
        double x = start_x + i * lpa.scan_spacing;
        double y_start = reverse ? y_max : y_min;
        double y_end = reverse ? y_min : y_max;

        //检查路径安全性
        if (!isPathSafe(x, y_start, x, y_end, zones, 0.0)) {
            ROS_WARN("\n[vtol_offboard_node] 在 X=%.1f 处检测到不安全路径!\n\n", x);
            return std::vector<Point> {};
        }

        //添加路径点
        path.push_back({ x, y_start, lpa.cruise_altitude, false, "Scan_" + std::to_string(i + 1) + (reverse ? "_R" : "_F") });
        path.push_back({ x, y_end, lpa.cruise_altitude, false, "Scan_" + std::to_string(i + 1) + (reverse ? "_R" : "_F") });

        reverse = !reverse;
    }

    return path;
}

//执行割草式扫描函数
Point executeLawnmowerScan(ros::Publisher& cmd_vel_pub, ros::Publisher& cmd_pose_pub, double start_x, double start_y, const LawnmowerParameter& lpa, Parameter& pa, ros::Rate& rate, const std::vector<NoFlyZone>& zones, bool left_side) {
    ROS_INFO("\n[vtol_offboard_node] 开始从 (%.1f, %.1f) 进行割草式扫描\n\n", start_x, start_y);

    //生成割草式路径
    auto path = generateLawnmowerPath(start_x, start_y, lpa, zones, left_side);
    if (path.empty()) {
        ROS_ERROR("\n[vtol_offboard_node] 生成割草式路径失败!\n\n");
        return Point{};
    }

    //逐个执行扫描线
    for (size_t i = 0; i < path.size(); i += 2) {
        if (i + 1 >= path.size()) break;
        auto& wp1 = path[i];
        auto& wp2 = path[i + 1];
        ROS_INFO("\n[vtol_offboard_node] 执行第 %zu 次扫描: %s (%.1f,%.1f) -> (%.1f,%.1f)\n\n", i / 2 + 1, wp1.step.c_str(), wp1.x, wp1.y, wp2.x, wp2.y);
        executeFlight(cmd_vel_pub, cmd_pose_pub, wp1.x, wp1.y, wp2.x, wp2.y, pa, rate, zones, createSafePath, false);
        if (search_status.first_found && search_status.second_found && search_status.third_found) {
            ROS_INFO("\n[vtol_offboard_node] 第 %zu 次扫描完成搜索，终点坐标(%.1f, %.1f)\n\n", i / 2 + 1, wp2.x, wp2.y);
            return wp2;
        }
    }

    ROS_INFO("\n[vtol_offboard_node] 割草式扫描完成\n\n");
    return path[path.size() - 1];
}


int main(int argc, char* argv[]) {
    setlocale(LC_CTYPE, "zh_CN.utf8");//防乱码

    //初始化节点
    ros::init(argc, argv, "vtol_offboard_node");
    ros::NodeHandle nh;

    //创建NodeStatus消息发布者，发布到/node_status话题
    ros::Publisher status_pub = nh.advertise<fly_pkg::NodeStatus>("/node_status", 10);

    //初始化参数
    Parameter pa;

    //订阅话题
    ros::Subscriber state_sub = nh.subscribe("/standard_vtol_0/mavros/state", 10, state_callback);
    ros::Subscriber pose_sub = nh.subscribe("/standard_vtol_0/mavros/vision_pose/pose", 10, pose_callback);
    ros::Subscriber downtown_sub = nh.subscribe("/zhihang/downtown", 10, downtown_callback);
    ros::Subscriber cmd_sub = nh.subscribe("/control_command", 10, command_callback);

    //订阅目标检测话题
    ros::Subscriber first_sub = nh.subscribe("/zhihang2025/first_man/pose", 10, first_callback);
    ros::Subscriber second_sub = nh.subscribe("/zhihang2025/second_man/pose", 10, second_callback);
    ros::Subscriber third_sub = nh.subscribe("/zhihang2025/third_man/pose", 10, third_callback);

    //订阅固定翼状态话题
    ros::Subscriber xtdrone_cmd_sub = nh.subscribe("/xtdrone/standard_vtol_0/cmd",10,xtdrone_cmd_callback);
    
    //发布话题
    ros::Publisher cmd_pose_pub = nh.advertise<geometry_msgs::Pose>("/xtdrone/standard_vtol_0/cmd_pose_enu", 10);
    ros::Publisher cmd_vel_pub = nh.advertise<geometry_msgs::Twist>("/xtdrone/standard_vtol_0/cmd_vel_enu", 10);
    ros::Publisher cmd_pub = nh.advertise<std_msgs::String>("/xtdrone/standard_vtol_0/cmd", 10);


    //确保通过MAVROS成功连接到PX4飞控
    ros::Rate rate(50.0);
    while (ros::ok() && !current_state.connected) {
        ros::spinOnce();
        rate.sleep();
    }
    ROS_INFO("\n[vtol_offboard_node] 已连接到PX4\n\n");

    //等Gazebo产生有效位姿
    while (ros::ok() && std::isnan(current_pose.pose.position.z)) {
        ros::spinOnce();
        rate.sleep();
    }
    ROS_INFO("\n[vtol_offboard_node] 已准备好接收有效位姿\n\n");

    //初始化禁飞区
    std::vector<NoFlyZone> zones;

    while (ros::ok() && !search_status.received_downtown) {
        ros::spinOnce(); //执行回调，等待downtown_callback更新数据
        rate.sleep();
    }

    //居民区1
    double zone1_x = downtown_pose.position.x;
    double zone1_y = downtown_pose.position.y;
    ROS_INFO("\n[vtol_offboard_node] 居民区1坐标 = %.1f, %.1f\n\n", zone1_x, zone1_y);

    //居民区2
    double zone2_x = downtown_pose.orientation.x;
    double zone2_y = downtown_pose.orientation.y;
    ROS_INFO("\n[vtol_offboard_node] 居民区2坐标 = %.1f, %.1f\n\n", zone2_x, zone2_y);

    //加入禁飞区并排序
    zones.push_back({ zone1_x, zone1_y, 200.0 });
    zones.push_back({ zone2_x, zone2_y, 200.0 });
    std::sort(zones.begin(), zones.end(), [](const NoFlyZone& a, const NoFlyZone& b) {
        return a.center_x < b.center_x;
        });

    //发布idle状态（告知主控制节点“飞控已就绪”）
    fly_pkg::NodeStatus status_msg;
    status_msg.node_name = "vtol_offboard_node";  
    status_msg.status = "idle";                   
    status_msg.progress = 0.0;     
                 
    //持续发布idle，直到主控制节点确认或超时
    ros::Rate pub_rate(10);
    int pub_count = 0;
    while (ros::ok() && pub_count < 100 && !is_task_started) { //最多发布100次
        status_pub.publish(status_msg);
        
        //只在第一次发布时打印日志
        if (pub_count == 0) {
            ROS_INFO("\n[vtol_offboard_node] 已向主控制器发布就绪状态\n\n");
        }
        
        pub_count++;
        pub_rate.sleep();
        ros::spinOnce();
    }

    //等待主控制节点的start指令（阻塞直到收到指令）
    ROS_INFO("\n[vtol_offboard_node] 等待主控制器的启动指令\n\n");
    while (ros::ok() && !is_task_started) {
        ros::spinOnce();
        rate.sleep();
    }

    //收到指令后，发布running状态
    status_msg.status = "running";
    status_msg.progress = 0.1;  
    status_pub.publish(status_msg);
    ROS_INFO("\n[vtol_offboard_node] 已向主控制器发布运行状态\n\n");

    //初始位置设置
    geometry_msgs::Pose init_pose;
    init_pose.position.x = 0.0;
    init_pose.position.y = 0.0;
    init_pose.position.z = 0.5;
    init_pose.orientation.w = 1.0;

    //在进入OFFBOARD前，先发送一些setpoint消息，PX4才会接受模式切换
    for (int i = 0; i < 100; i++) {
        cmd_pose_pub.publish(init_pose);
        ros::spinOnce();
        rate.sleep();
    }

    //尝试设置OFFBOARD模式和解锁
    while (ros::ok() && (!current_state.armed || current_state.mode != "OFFBOARD")) {
        std_msgs::String cmd_msg;
        if (!current_state.armed) {
            cmd_msg.data = "ARM";
            cmd_pub.publish(cmd_msg);
        }
        if (current_state.mode != "OFFBOARD") {
            cmd_msg.data = "OFFBOARD";
            cmd_pub.publish(cmd_msg);
        }
        ros::spinOnce();
        rate.sleep();
    }
    ROS_INFO("\n[vtol_offboard_node] 已设置为OFFBOARD模式并解锁\n\n");

    //记录起点坐标
    pa.home_x = current_pose.pose.position.x;
    pa.home_y = current_pose.pose.position.y;
    ROS_INFO("\n[vtol_offboard_node] 起点坐标: x = %.1f y = %.1f\n\n", pa.home_x, pa.home_y);

    //上升至巡航高度
    geometry_msgs::Pose hover_pose;
    hover_pose.position.x = 0.0;
    hover_pose.position.y = 0.0;
    hover_pose.position.z = pa.cruise_altitude;
    hover_pose.orientation.w = 1.0; 

    //执行垂起上升至18m的运动指令
    while (ros::ok() && current_pose.pose.position.z < pa.cruise_altitude - 0.5) {
        hover_pose.position.z = std::min(pa.cruise_altitude, current_pose.pose.position.z + 3.0); //每秒升3m
        cmd_pose_pub.publish(hover_pose);
        ros::spinOnce();
        rate.sleep();
    }

    //切换为固定翼模式
    std_msgs::String cmd_msg;
    cmd_msg.data = "plane";
    cmd_pub.publish(cmd_msg);
    ROS_INFO("\n[vtol_offboard_node] 已切换至固定翼模式\n\n");
    ros::Duration(3.0).sleep(); //等待模式切换完成

    //设置搜寻区域参数
    LawnmowerParameter lpa;
    lpa.scan_width = zones[1].center_x - zones[0].center_x - 2 * 200.0;
    double start_x = zones[0].center_x + 200.0 + lpa.scan_spacing / 2;
    double start_y = 0.0;

    //1.从起点飞到扫描区域附近，预留转弯角度
    executeFlight(cmd_vel_pub, cmd_pose_pub, pa.home_x, pa.home_y, start_x - pa.correction_radius, start_y - lpa.scan_height / 2 - pa.correction_radius, pa, rate, zones, createSafePath, false);

    //2.启动搜寻识别定位模型
    std::string identify_pkg_path = ros::package::getPath("identify_pkg");
    if (identify_pkg_path.empty()) {
        ROS_ERROR("\n[vtol_offboard_node] 错误: 未找到identify_pkg功能包!\n\n");
    }
    else {
        std::string cmd =
            "chmod +x " + identify_pkg_path + "/scripts/identify_node.py; " //赋予可执行权限
            "python3 " + identify_pkg_path + "/scripts/identify_node.py & " //后台启动YOLO
            "rqt_image_view /yolov5/detection_image & "; //后台启动图像查看器

        ROS_INFO("\n[vtol_offboard_node] 执行命令:\n%s\n\n", cmd.c_str());
        int ret = system(cmd.c_str());
        if (ret == 0) {
            ROS_INFO("\n[vtol_offboard_node] YOLO识别节点已就绪\n\n");
        }
        else {
            ROS_WARN("[vtol_offboard_node] YOLO识别节点启动失败!\n\n");
        }
    }

    //3.从预备点飞到扫描区域起点
    executeFlight(cmd_vel_pub, cmd_pose_pub, start_x - pa.correction_radius, start_y - lpa.scan_height / 2 - pa.correction_radius, start_x, start_y - lpa.scan_height / 2, pa, rate, zones, createSafePath, false);

    //4.执行割草式扫描
    int passes = static_cast<int>(std::ceil(lpa.scan_width / lpa.scan_spacing));
    bool left_side = false;
    Point end_pose;
    while (!search_status.first_found || !search_status.second_found || !search_status.third_found) {
        end_pose = executeLawnmowerScan(cmd_vel_pub, cmd_pose_pub, start_x, start_y, lpa, pa, rate, zones, left_side);
        if (!search_status.first_found || !search_status.second_found || !search_status.third_found) {
            if (end_pose.y == start_y + lpa.scan_height / 2) left_side = true;
            else left_side = false;
            executeFlight(cmd_vel_pub, cmd_pose_pub, end_pose.x, end_pose.y, start_x + pa.correction_radius, left_side ? end_pose.y + pa.correction_radius : end_pose.y - pa.correction_radius, pa, rate, zones, createSafePath, false);
            executeFlight(cmd_vel_pub, cmd_pose_pub, start_x + pa.correction_radius, left_side ? end_pose.y + pa.correction_radius : end_pose.y - pa.correction_radius, start_x, left_side ? start_y + lpa.scan_height / 2 : start_y - lpa.scan_height / 2, pa, rate, zones, createSafePath, false);
        }
    }

    //5.从当前终点返航
    executeFlight(cmd_vel_pub, cmd_pose_pub, end_pose.x, end_pose.y, pa.home_x, pa.home_y, pa, rate, zones, createSafePath, true);

    //切换为多旋翼模式
    cmd_msg.data = "multirotor";
    cmd_pub.publish(cmd_msg);
    ROS_INFO("\n[vtol_offboard_node] 已切换至多旋翼模式\n\n");

    //降落准备
    geometry_msgs::Pose pose;
    pose.position.x = 0.0;
    pose.position.y = 0.0;
    pose.position.z = 0.0;
    pose.orientation.w = 1.0;

    //逐步降低高度
    double step = current_pose.pose.position.z;
    while (ros::ok() && current_pose.pose.position.z > 5.0) {
        step -= 2.0;
        if (step < 5.0) step = 3.0;
        hover_pose.position.z = step;
        cmd_pose_pub.publish(hover_pose);
        ros::spinOnce();
        rate.sleep();
    }

    //自动降落
    cmd_msg.data = "AUTO.LAND";
    cmd_pub.publish(cmd_msg);
    ros::Duration(1.0).sleep();

    //等待模式切换成功
    while (ros::ok() && current_state.mode != "AUTO.LAND") {
        cmd_pub.publish(cmd_msg);
        ros::spinOnce();
        rate.sleep();
    }

    //等待降落完成
    while (ros::ok()) {
        cmd_pose_pub.publish(pose);
        ros::spinOnce();
        rate.sleep();
        if (current_pose.pose.position.z < 0.3) {
            ROS_INFO("\n[vtol_offboard_node] 已成功降落\n\n");
            break;
        }
    }

    //锁桨
    ros::Duration(2.0).sleep();
    cmd_msg.data = "DISARM";
    cmd_pub.publish(cmd_msg);
    ros::Duration(1.0).sleep();
    ROS_INFO("\n[vtol_offboard_node] 任务A执行完成\n\n");

    //等待锁桨指令
    ROS_INFO("\n[vtol_offboard_node] 等待来自/xtdrone/standard_vtol_0/cmd的锁桨指令\n\n");
    while (ros::ok() && !has_received_disarm) {
        ros::spinOnce();  //持续执行回调，等待接收DISARM指令
        rate.sleep();
    }

    //通知主控制节点任务完成
    status_msg.status = "completed";  //状态：任务完成
    status_msg.progress = 1.0;        //进度：100%
    status_pub.publish(status_msg);
    ROS_INFO("\n[vtol_offboard_node] 已成功锁桨，并通知主控制器\n\n");

    return 0;
}

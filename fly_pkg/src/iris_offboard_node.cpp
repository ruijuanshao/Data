#include <ros/ros.h>
#include <ros/package.h>
#include <geometry_msgs/Pose.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Twist.h>
#include <std_msgs/String.h>
#include <mavros_msgs/CommandBool.h>
#include <mavros_msgs/SetMode.h>
#include <mavros_msgs/State.h>
#include <mavros_msgs/ParamSet.h>
#include <mavros_msgs/ParamGet.h>
#include <nav_msgs/Path.h>
#include <cmath>
#include <vector>
#include <queue>
#include <unordered_map>
#include <algorithm>
#include <tf2/utils.h>
#include <string>
#include <fly_pkg/ControlCommand.h>
#include <fly_pkg/NodeStatus.h>

static mavros_msgs::State current_state;        //飞控当前模式/解锁状态
static geometry_msgs::PoseStamped current_pose; //当前里程计数据，速度/位置
static geometry_msgs::PoseStamped start_pose;   //记录起点全局坐标
static geometry_msgs::Pose downtown_pose;       //禁飞区数据

//起飞许可标志位  
bool takeoff_permission = false;

//健康人员追踪标志位
bool healthy_track_completed = false;
//危重人员追踪标志位
bool severe_track_completed = false;

//接受情况全局结构体
struct ReceivedStatus {
    bool received_downtown = false;
    bool received_healthy = false;
    bool received_bad = false;
    double healthy_x;
    double healthy_y;
    double bad_x;
    double bad_y;
} received_status;

//禁飞区结构体
struct NoFlyZone {   
    double center_x;                            //禁飞区圆心x轴坐标
    double center_y;                            //禁飞区圆心y轴坐标
    double radius;                              //禁止区圆半径
};

static constexpr double switch_radius = 200.0;  //可自行调整该阈值
inline double weight(double dist_to_goal)       //dist_to_goal是当前节点到终点的距离
{
    return (dist_to_goal < switch_radius) ? 0.8 : 2.0;
}

//A*算法中的节点结构体
struct Node {
    double x, y;                                //节点在地图上的坐标
    double g;                                   //从起点到此节点的代价
    double h;                                   //此节点到终点的启发式代价
    Node* parent;                               //指向父节点，用于回溯路径
    bool operator<(const Node& o) const {       //重载小于运算符，用于优先队列排序
        double w = weight(h);
        double ow = weight(o.h);
        return (g + w * h) > (o.g + ow * o.h);
    }
};

//所有参数结构体
struct Parameter {
    double grid_res = 10.0;                     //栅格分辨率(m)
    double cruise_altitude = 18.0;              //固定飞行高度(m)
    double reach_r = 1.5;                       //航点到达阈值(m)
    double precise_r = 1.0;                     //航点精确到达阈值(m)
    double safety_distance = 10.0;              //安全距离(m)
    double hover_seconds = 1.0;                 //悬停时间(s)
    double position_tolerance = 0.03;           //位置容忍误差(m)
};

//回调函数更新状态
void state_callback(const mavros_msgs::State::ConstPtr& msg) {
    current_state = *msg;
}

void pose_callback(const geometry_msgs::PoseStamped::ConstPtr& msg) {
    current_pose = *msg;
}

void start_pose_callback(const geometry_msgs::PoseStamped::ConstPtr& msg) {
    start_pose = *msg;
}

//回调函数更新接受情况
void downtown_callback(const geometry_msgs::Pose::ConstPtr& msg){
    downtown_pose = *msg;
    received_status.received_downtown = true;
}

void healthy_callback(const geometry_msgs::Pose::ConstPtr& msg) { 
    received_status.received_healthy = true; 
    received_status.healthy_x = msg->position.x;
    received_status.healthy_y = msg->position.y;
    ROS_INFO("\n[iris_offboard_node] 收到健康人员目标位置：(%.2f, %.2f)\n\n", msg->position.x, msg->position.y);
}

void bad_callback(const geometry_msgs::Pose::ConstPtr& msg) { 
    received_status.received_bad = true; 
    received_status.bad_x = msg->position.x;
    received_status.bad_y = msg->position.y;
    ROS_INFO("\n[iris_offboard_node] 收到危重人员目标位置：(%.2f, %.2f)\n\n", msg->position.x, msg->position.y);
}

//订阅主控制节点的起飞许可指令
void takeoff_permission_callback(const fly_pkg::ControlCommand::ConstPtr& msg) {
    if (msg->node_name == "iris_offboard_node" && msg->command == "takeoff") {
        ROS_INFO("\n[iris_offboard_node] 收到来自主控制器的起飞许可指令\n\n");
        takeoff_permission = true;
    }
}

//健康人员追踪完成回调函数
void healthy_track_complete_callback(const std_msgs::String::ConstPtr& msg) {
    if (msg->data == "completed") {
        ROS_INFO("\n[iris_offboard_node] 收到健康人员追踪完成信号，准备前往危重人员所在位置\n\n");
        healthy_track_completed = true; //置位健康人员追踪完成标志
    }
}

//危重人员追踪完成回调函数
void severe_track_complete_callback(const std_msgs::String::ConstPtr& msg) {
    if (msg->data == "completed") {
        ROS_INFO("\n[iris_offboard_node] 收到危重人员追踪完成信号，准备返回起始点\n\n");
        severe_track_completed = true; //置位危重人员追踪完成标志
    }
}

//距离计算函数
double distance(double x1, double y1, double x2, double y2) {
    return hypot(x2 - x1, y2 - y1); //二维欧氏距离
}

//判断目标点是否在禁飞区函数
bool inNoFlyZone(double x, double y, const std::vector<NoFlyZone>& zones,const Parameter& pa) {
    for (const auto& zone : zones) {
        if (distance(x, y, zone.center_x, zone.center_y) < (zone.radius+pa.safety_distance)) { //判断点是否在圆内
            return true;
        }
    }

    return false;
}

//判断无人机是否在禁飞区函数
bool irisInNoFlyZone(double x, double y, const std::vector<NoFlyZone>& zones,const Parameter& pa) {
    for (const auto& zone : zones) {
        if (distance(x, y, zone.center_x, zone.center_y) < zone.radius+pa.safety_distance/2) { //判断点是否在圆内
            return true;
        }
    }

    return false;
}

//检查两点之间的连线是否穿过禁飞区
bool isLineOfSightClear(double x1, double y1, double x2, double y2,const std::vector<NoFlyZone>& zones, const Parameter& pa) {
    double dx = x2 - x1;
    double dy = y2 - y1;
    double dist = std::hypot(dx, dy);

    //在连线上采样足够多的点进行检查
    int steps = static_cast<int>(dist / (pa.grid_res / 2.0)); //采样密度可以调整

    for (int i = 0; i <= steps; ++i) {
        double t = (steps > 0) ? static_cast<double>(i) / steps : 0.0;
        double check_x = x1 + t * dx;
        double check_y = y1 + t * dy;
        if (inNoFlyZone(check_x, check_y, zones, pa)) {
            return false; 
        }
    }
    return true; 
}

//A*算法路径规划函数
std::vector<geometry_msgs::PoseStamped> astarPlan(double sx, double sy, double gx, double gy, const std::vector<NoFlyZone>& zones,const Parameter& pa) {
    std::priority_queue<Node> open;           //优先队列
    std::unordered_map<int64_t, Node*> nodes; //哈希表，存储所有已访问的节点

    //将二维栅格坐标转换为唯一的64位整数键
    auto key = [&pa](double x, double y) -> int64_t {
        int64_t xi = static_cast<int64_t>(std::round(x / pa.grid_res));
        int64_t yi = static_cast<int64_t>(std::round(y / pa.grid_res));
        return (xi << 32) | (yi & 0xFFFFFFFF);
    };

    //将起点和终点坐标吸附到最近的栅格点上
    sx = std::round(sx / pa.grid_res) * pa.grid_res;
    sy = std::round(sy / pa.grid_res) * pa.grid_res;
    gx = std::round(gx / pa.grid_res) * pa.grid_res;
    gy = std::round(gy / pa.grid_res) * pa.grid_res;

    //创建起始节点
    Node* start = new Node{sx, sy, 0, std::hypot(sx - gx, sy - gy), nullptr};
    
    //将起始节点加入优先队列和节点哈希表
    open.push(*start);
    nodes[key(sx, sy)] = start;

    //定义8个移动方向，依次为右、左、上、下、右下、右上、左上、左下
    const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dy8[8] = {0, 0, 1, -1, -1, 1, 1, -1};

    //A*主循环
    while (!open.empty()) {
        //从优先队列中取出f值最小的节点
        Node cur = open.top();
        open.pop();

        //检查是否到达终点
        if (std::hypot(cur.x - gx, cur.y - gy) < 1e-3) {
            //回溯生成原始路径
            std::vector<Node*> raw_path_nodes;
            Node* current_node_ptr = nodes[key(cur.x, cur.y)]; 
            for (Node* n = current_node_ptr; n != nullptr; n = n->parent) {
                raw_path_nodes.push_back(n);
            }
            std::reverse(raw_path_nodes.begin(), raw_path_nodes.end());

            //路径平滑处理
            std::vector<geometry_msgs::PoseStamped> final_path;
            if (raw_path_nodes.size() > 1) {
                final_path.clear();
                Node* current_wp = raw_path_nodes.front();
                
                geometry_msgs::PoseStamped p_start;
                p_start.pose.position.x = current_wp->x;
                p_start.pose.position.y = current_wp->y;
                p_start.pose.position.z = pa.cruise_altitude;
                final_path.push_back(p_start);

                for (size_t i = 1; i < raw_path_nodes.size(); ++i) {
                    if (!isLineOfSightClear(current_wp->x, current_wp->y, raw_path_nodes[i]->x, raw_path_nodes[i]->y, zones, pa)) {
                        current_wp = raw_path_nodes[i - 1];
                        geometry_msgs::PoseStamped p;
                        p.pose.position.x = current_wp->x;
                        p.pose.position.y = current_wp->y;
                        p.pose.position.z = pa.cruise_altitude;
                        final_path.push_back(p);
                    }
                }
                Node* last_wp = raw_path_nodes.back();
                geometry_msgs::PoseStamped p_end;
                p_end.pose.position.x = last_wp->x;
                p_end.pose.position.y = last_wp->y;
                p_end.pose.position.z = pa.cruise_altitude;
                final_path.push_back(p_end);
            } 
            else if (!raw_path_nodes.empty()) {
                geometry_msgs::PoseStamped p;
                p.pose.position.x = raw_path_nodes.front()->x;
                p.pose.position.y = raw_path_nodes.front()->y;
                p.pose.position.z = pa.cruise_altitude;
                final_path.push_back(p);
            }
            
            //释放内存
            for(auto const& [key, val] : nodes) {
                delete val;
            }
            
            return final_path;
        }
        
        //探索当前节点的邻居
        for (int i = 0; i < 8; i++) {
            //计算邻居节点的坐标
            double nx = cur.x + dx8[i] * pa.grid_res;
            double ny = cur.y + dy8[i] * pa.grid_res;

            //检查邻居节点是否在碰撞区内
            if (inNoFlyZone(nx, ny,zones,pa)) {
                continue; //如果碰撞，则忽略此邻居
            }

            //计算从起点到这个邻居的新g值
            double new_g = cur.g + pa.grid_res*std::hypot(dx8[i],dy8[i]);
            int64_t k = key(nx, ny);
            auto it = nodes.find(k);

            //如果邻居节点未被访问过，或者找到了更优的路径，则入队
            if (it == nodes.end() || new_g < it->second->g) {
                Node* parent_ptr = nodes[key(cur.x, cur.y)]; 
                Node* nn = new Node{nx, ny, new_g, std::hypot(nx - gx, ny - gy), parent_ptr}; 
                open.push(*nn); 
                nodes[k] = nn; 
            }
        }
    }

    //如果Open Set为空仍未找到路径，则规划失败
    ROS_WARN("\n[iris_offboard_node] A*路径规划失败！\n\n");

    //清理内存
    for(auto const& [key, val] : nodes) {
        delete val;
    }

    return {}; 
}


//垂直起飞到指定高度函数
void takeoffToAlt(ros::Publisher& cmd_pose_pub, geometry_msgs::PoseStamped& current_pose, double target_z, const Parameter& pa) {
    ros::Rate rate(30);

    //从位置上进行飞控，实现垂起上升
    geometry_msgs::Pose pose_msg;
    pose_msg.position.x = current_pose.pose.position.x;
    pose_msg.position.y = current_pose.pose.position.y;
    pose_msg.position.z = target_z;
    pose_msg.orientation.w = 1.0;

    double step = current_pose.pose.position.y + 3.0;
    while (ros::ok()) {
        pose_msg.position.z = std::min(step, target_z);
        cmd_pose_pub.publish(pose_msg);
        step += 3.0;
        ros::spinOnce();
        rate.sleep();
        if (std::abs(start_pose.pose.position.z - target_z) < 0.3) {
            ROS_INFO("\n[iris_offboard_node] 已到达目标高度%.1f米\n\n", target_z);
            break;
        }
    }
}

//垂直降落到指定高度函数
void downToAlt(ros::NodeHandle& nh, ros::Publisher& cmd_vel_pub, geometry_msgs::PoseStamped& current_pose, double target_z, const Parameter& pa) {
    ros::Rate rate(30);

    //越界保护
    if (current_pose.pose.position.z <= target_z) {
        ROS_WARN("\n[iris_offboard_node] 当前高度已低于目标高度，跳过下降流程\n\n");
        return;
    }

    //构造下降速度指令
    geometry_msgs::Twist vel_msg;
    vel_msg.linear.x = 0.0;
    vel_msg.linear.y = 0.0;
    vel_msg.linear.z = -3.9;

    ros::Time start = ros::Time::now();
    while (ros::ok()) {
        cmd_vel_pub.publish(vel_msg);
        ros::spinOnce();
        rate.sleep();
        if(start_pose.pose.position.z <= target_z + 1.0) {
            vel_msg.linear.z = -0.5;
        }
        else if(start_pose.pose.position.z <= target_z + 2.0) {
            vel_msg.linear.z = -1.0;
        }
        else if(start_pose.pose.position.z <= target_z + 4.0) {
            vel_msg.linear.z = -2.0;
        }

        //用实时高度判断是否到达
        if (target_z - start_pose.pose.position.z  > 0.1) {
            vel_msg.linear.z = 0.0;
            ROS_INFO("\n[iris_offboard_node] 已达目标高度%.1f米\n\n", target_z);
            break;
        }
    }

    //悬停
    vel_msg.linear.z = 0.0;
    cmd_vel_pub.publish(vel_msg);
    ros::Time end = ros::Time::now();
}

void landToAlt(ros::NodeHandle& nh, ros::Publisher& cmd_vel_pub, geometry_msgs::PoseStamped& current_pose, double target_z, const Parameter& pa) {
    ros::Rate rate(30);

    //越界保护
    if (current_pose.pose.position.z <= target_z) {
        ROS_WARN("\n[iris_offboard_node] 当前高度已低于目标高度，跳过下降流程\n\n");
        return;
    }

    //构造下降速度指令
    geometry_msgs::Twist vel_msg;
    vel_msg.linear.x = 0.0;
    vel_msg.linear.y = 0.0;
    vel_msg.linear.z = -2.9;

    ros::Time start = ros::Time::now();
    while (ros::ok()) {
        cmd_vel_pub.publish(vel_msg);
        ros::spinOnce();
        rate.sleep();

        if(start_pose.pose.position.z<=target_z+2.0){
            vel_msg.linear.z = -1.0;
        }

        //用实时高度判断是否到达
        if (target_z - start_pose.pose.position.z  > 0.1) {
            vel_msg.linear.z = 0.0;
            ROS_INFO("\n[iris_offboard_node] 已达目标高度%.1f米\n\n", target_z);
            break;
        }
    }

    //悬停
    vel_msg.linear.z = 0.0;
    cmd_vel_pub.publish(vel_msg);
    ros::Time end = ros::Time::now();
}

//悬停在指定高度函数
void hoverForSeconds(ros::Publisher& position_pub, geometry_msgs::PoseStamped& current_pose, double seconds,double height) {
    ros::Rate rate(30);
    ros::Time t0 = ros::Time::now();

    //从位置上进行飞控，实现悬停
    geometry_msgs::Pose pose_msg;
    pose_msg.position.x = current_pose.pose.position.x;
    pose_msg.position.y = current_pose.pose.position.y;
    pose_msg.position.z = height;  
    pose_msg.orientation.w = 1.0;

    ROS_INFO("\n[iris_offboard_node] 悬停%.1f秒\n\n", seconds);
    while (ros::ok() && (ros::Time::now() - t0).toSec() < seconds) {
        position_pub.publish(pose_msg);
        ros::spinOnce();
        rate.sleep();
    }
}

//降落函数
void land(ros::NodeHandle& nh, ros::Publisher& position_pub, ros::Publisher& cmd_pub, geometry_msgs::PoseStamped& current_pose) {
    ros::Rate rate(30.0);

    //持续发送当前位置作为setpoint
    geometry_msgs::Pose pose_msg;
    pose_msg.position.x = current_pose.pose.position.x;
    pose_msg.position.y = current_pose.pose.position.y;
    pose_msg.position.z = 0.0;
    pose_msg.orientation.w = 1.0;

    //尝试自动降落
    std_msgs::String cmd_msg;
    cmd_msg.data = "AUTO.LAND";
    cmd_pub.publish(cmd_msg);
    ros::Duration(0.5).sleep();

    //等待模式切换成功
    while (ros::ok() && current_state.mode != "AUTO.LAND") {
        cmd_pub.publish(cmd_msg);
        ros::spinOnce();
        rate.sleep();
    }

    //等待降落完成
    while (ros::ok()) {
        position_pub.publish(pose_msg);
        ros::spinOnce();
        rate.sleep();
        if (current_pose.pose.position.z < 0.2) {
            ROS_INFO("\n[iris_offboard_node] 降落成功\n\n");
            break;
        }
        
    }

    //尝试锁桨
    ros::Duration(2.0).sleep();
    cmd_msg.data = "DISARM";
    cmd_pub.publish(cmd_msg);
    ros::Duration(1.0).sleep();
    ROS_INFO("\n[iris_offboard_node] 多旋翼无人机已锁桨\n\n");
}

int main(int argc, char* argv[]) {
    setlocale(LC_CTYPE, "zh_CN.utf8");

    //初始化节点
    ros::init(argc, argv, "iris_offboard_node");
    ros::NodeHandle nh;

    //优先初始化状态发布器，立即发布idle并持续发送
    ros::Publisher status_pub = nh.advertise<fly_pkg::NodeStatus>("/node_status", 10);
    fly_pkg::NodeStatus status_msg;
    status_msg.node_name = "iris_offboard_node";
    status_msg.status = "idle";
    status_msg.progress = 0.0;

    //持续发布idle，直到主控制节点确认或超时
    ros::Rate pub_rate(10);
    int pub_count = 0;
    while (ros::ok() && pub_count < 100) { //最多发布100次
        status_pub.publish(status_msg);
        
        //只在第一次发布时打印日志
        if (pub_count == 0) {
            ROS_INFO("\n[iris_offboard_node] 已向主控制器发布就绪状态\n\n");
        }
        
        pub_count++;
        pub_rate.sleep();
        ros::spinOnce();
    }

    //初始化参数
    Parameter pa;

    //订阅话题
    ros::Subscriber state_sub = nh.subscribe<mavros_msgs::State>("/iris_0/mavros/state", 10, state_callback);
    ros::Subscriber pose_sub = nh.subscribe<geometry_msgs::PoseStamped>("/iris_0/mavros/local_position/pose", 10, pose_callback);
    ros::Subscriber start_pose_sub = nh.subscribe("/iris_0/mavros/vision_pose/pose", 10, start_pose_callback);
    ros::Subscriber downtown_sub = nh.subscribe<geometry_msgs::Pose>("/zhihang/downtown", 10, downtown_callback);
    ros::Subscriber bad_sub = nh.subscribe("/zhihang2025/first_man/pose",  10, bad_callback);
    ros::Subscriber healthy_sub = nh.subscribe("/zhihang2025/third_man/pose",  10, healthy_callback);
    ros::Subscriber takeoff_sub = nh.subscribe("/control_command", 10, takeoff_permission_callback);
    
    //订阅追踪完成信号
    ros::Subscriber healthy_track_complete_sub = nh.subscribe<std_msgs::String>("/healthy_track_complete", 10, healthy_track_complete_callback);
    ros::Subscriber severe_track_complete_sub = nh.subscribe<std_msgs::String>("/severe_track_complete", 10, severe_track_complete_callback);
    
    //发布话题
    ros::Publisher cmd_pose_pub = nh.advertise<geometry_msgs::Pose>("/xtdrone/iris_0/cmd_pose_enu", 10);
    ros::Publisher cmd_vel_pub = nh.advertise<geometry_msgs::Twist>("/xtdrone/iris_0/cmd_vel_enu", 10);
    ros::Publisher cmd_pub = nh.advertise<std_msgs::String>("/xtdrone/iris_0/cmd", 10);

    //接受目标点
    ros::Rate rate(20.0); 
    while (ros::ok() && (!received_status.received_healthy || !received_status.received_bad)) {
        ros::spinOnce(); //执行回调，等待healthy_callback和bad_callback更新数据
        rate.sleep();
    }

    //设定起点，终点参数
    double sx, sy, gx, gy, startx, starty, startz;
    nh.param("start_x", sx, 0.0);
    nh.param("start_y", sy, 0.0);
    nh.param("goal_x",  gx, received_status.healthy_x);
    nh.param("goal_y",  gy, received_status.healthy_y);

    //确保通过MAVROS成功连接到PX4飞控
    while (ros::ok() && !current_state.connected) {
        ros::spinOnce();
        rate.sleep();
    }
    ROS_INFO("\n[iris_offboard_node] 已连接PX4飞控\n\n");

    //等待有效的位姿数据
    while (ros::ok() && std::isnan(current_pose.pose.position.z)) {
        ros::spinOnce();
        rate.sleep();
    }
    ROS_INFO("\n[iris_offboard_node] 已获取有效位姿数据\n\n");

    //初始化禁飞区
    std::vector<NoFlyZone> zones;

    while (ros::ok() && !received_status.received_downtown) {
        ros::spinOnce(); //执行回调，等待downtown_callback更新数据
        rate.sleep();
    }

    //居民区1
    double zone1_x = downtown_pose.position.x;
    double zone1_y = downtown_pose.position.y;
    ROS_INFO("\n[iris_offboard_node] zone1_x = %.1f, zone1_y = %.1f\n\n", zone1_x, zone1_y);
    
    //居民区2
    double zone2_x = downtown_pose.orientation.x;
    double zone2_y = downtown_pose.orientation.y;
    ROS_INFO("\n[iris_offboard_node] zone2_x = %.1f, zone2_y = %.1f\n\n", zone2_x, zone2_y);

    //加入禁飞区并排序
    zones.push_back({zone1_x, zone1_y, 200.0});
    zones.push_back({zone2_x, zone2_y, 200.0});

    //在进入OFFBOARD前，先发送一些setpoint消息
    geometry_msgs::Pose init_pose;
    init_pose.position.x = current_pose.pose.position.x;
    init_pose.position.y = current_pose.pose.position.y;
    init_pose.position.z = 0.5;
    init_pose.orientation.w = 1.0; //保持水平
    for (int i = 0; i < 40; i++) {
        cmd_pose_pub.publish(init_pose);
        ros::spinOnce();
        rate.sleep();
    }
    
    //等待主控制节点的起飞许可
    ROS_INFO("\n[iris_offboard_node] 等待主控制器发送起飞许可\n\n");
    while (ros::ok() && !takeoff_permission) {
        //持续发送初始位置setpoint，保持与飞控连接但不起飞
        cmd_pose_pub.publish(init_pose);
        ros::spinOnce();
        rate.sleep();
    }

    //收到起飞指令后，才发布running状态
    status_msg.status = "running";
    status_msg.progress = 0.1; 
    status_pub.publish(status_msg);
    ROS_INFO("\n[iris_offboard_node] 已向主控制器上报运行状态\n\n");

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
        cmd_pose_pub.publish(init_pose); //持续发setpoint，防止飞控进入failsafe
        ros::spinOnce();
        rate.sleep();
    }
    ROS_INFO("\n[iris_offboard_node] 已设置OFFBOARD模式并解锁\n\n");
    
    //更新禁飞区、终点坐标、飞行高度
    startx = start_pose.pose.position.x;
    ROS_INFO("\n[iris_offboard_node] startx = %f\n\n", startx);
    starty = start_pose.pose.position.y;
    ROS_INFO("\n[iris_offboard_node] starty = %f\n\n", starty);
    startz = start_pose.pose.position.z;
    ROS_INFO("\n[iris_offboard_node] startz = %f\n\n", startz);
    pa.cruise_altitude -= startz;
    for(int i = 0; i < zones.size(); i++) {
        zones[i].center_y -= starty;
        zones[i].center_x -= startx;
    }
    gx -= startx;
    gy -= starty;
    
    //前往健康人员，A*路径规划
    auto path = astarPlan(sx, sy, gx, gy, zones, pa);
    if (path.empty()) {
        ROS_ERROR("\n[iris_offboard_node] A*路径规划失败！\n\n");

        return -1;
    }
    ros::Publisher path_pub = nh.advertise<nav_msgs::Path>("global_path", 10, true);
    nav_msgs::Path path_msg;
    path_msg.header.frame_id = "map";
    path_msg.poses = path;
    path_pub.publish(path_msg);

    //起飞到指定高度
    takeoffToAlt(cmd_pose_pub, current_pose, pa.cruise_altitude-startz, pa);

    //悬停
    hoverForSeconds(cmd_pose_pub, current_pose, pa.hover_seconds, pa.cruise_altitude);

    //沿航迹飞行
    for (const auto& wp : path) {
        ROS_INFO("\n[iris_offboard_node] 前往航点(%.1f, %.1f)\n\n", wp.pose.position.x, wp.pose.position.y);

        while (ros::ok()) {
            //实时检测是否进入禁飞区
            if (irisInNoFlyZone(current_pose.pose.position.x,  current_pose.pose.position.y, zones, pa)){
                ROS_WARN("\n[iris_offboard_node] 违规进入禁飞区！正在(%.1f,%.1f)位置紧急降落\n\n", current_pose.pose.position.x, current_pose.pose.position.y);
                land(nh, cmd_pose_pub, cmd_pub, current_pose);
                return 0;
            }

            geometry_msgs::Pose pose_msg;
            pose_msg.position.x = wp.pose.position.x;
            pose_msg.position.y = wp.pose.position.y;
            pose_msg.position.z = wp.pose.position.z;;
            pose_msg.orientation.w = 1.0;
            cmd_pose_pub.publish(pose_msg);
            ros::spinOnce();
            rate.sleep();

            //检查是否到达航点
            double dx = wp.pose.position.x - current_pose.pose.position.x;
            double dy = wp.pose.position.y - current_pose.pose.position.y;
            if (std::hypot(dx, dy) < pa.reach_r) {
                break;
            }
        }
    }

    
    //栅格分辨率受限，再次精确飞向目标点
    ROS_INFO("\n[iris_offboard_node] 前往目标点(%.1f, %.1f)\n\n", gx + startx, gy + starty);
    while (ros::ok()) {
        if (irisInNoFlyZone(current_pose.pose.position.x,  current_pose.pose.position.y, zones, pa)){
            ROS_WARN("\n[iris_offboard_node] 违规进入禁飞区！正在(%.1f,%.1f)位置紧急降落\n\n", current_pose.pose.position.x, current_pose.pose.position.y);
            land(nh, cmd_pose_pub, cmd_pub, current_pose);
            return 0;
        }
        geometry_msgs::Pose pose_msg;
        pose_msg.position.x = gx;
        pose_msg.position.y = gy;
        pose_msg.position.z = pa.cruise_altitude;
        pose_msg.orientation.w = 1.0;
        cmd_pose_pub.publish(pose_msg);
        ros::spinOnce();
        rate.sleep();

        //检查是否到达航点
        double dx = gx - current_pose.pose.position.x;
        double dy = gy - current_pose.pose.position.y;
        if (std::hypot(dx, dy) < pa.precise_r) {
            break;
        }
    }
    ROS_INFO("\n[iris_offboard_node] 实际抵达点(%.1f, %.1f)\n\n", current_pose.pose.position.x, current_pose.pose.position.y);

    //启动健康人员追踪脚本
    ROS_INFO("\n[iris_offboard_node] 启动健康人员追踪脚本，等待追踪完成\n\n");
    std::string track_pkg_path = ros::package::getPath("track_pkg");
    std::string cmd = "python3 " + track_pkg_path + "/scripts/healthy_track_node.py &";
    system(cmd.c_str());

    //等待健康人员追踪完成信号
    ros::Rate wait_rate(10);
    healthy_track_completed = false; //重置标志位
    while (ros::ok() && !healthy_track_completed) {
        ros::spinOnce();
        wait_rate.sleep();
    }

    hoverForSeconds(cmd_pose_pub, current_pose, 1.0, 0.7-startz);
    takeoffToAlt(cmd_pose_pub, current_pose, pa.cruise_altitude-startz, pa);

    //前往危重人员,再次A*规划
    sx = current_pose.pose.position.x;
    sy = current_pose.pose.position.y;
    gx = received_status.bad_x - startx, gy = received_status.bad_y - starty;
    auto path2 = astarPlan(sx, sy, gx, gy, zones, pa);
    if (path2.empty()) {
        ROS_ERROR("\n[iris_offboard_node] A*路径规划失败！\n\n");
        return -1;
    }
    ros::Publisher path_pub2 = nh.advertise<nav_msgs::Path>("global_path2", 10, true);
    nav_msgs::Path path_msg2;
    path_msg2.header.frame_id = "map";
    path_msg2.poses = path2;
    path_pub2.publish(path_msg2);
    
    //再次沿轨迹飞行
    for (const auto& wp : path2) {
        ROS_INFO("\n[iris_offboard_node] 前往航点(%.1f, %.1f)\n\n", wp.pose.position.x, wp.pose.position.y);

        while (ros::ok()) {
            if (irisInNoFlyZone(current_pose.pose.position.x,  current_pose.pose.position.y, zones, pa)){
                ROS_WARN("\n[iris_offboard_node] 违规进入禁飞区！正在(%.1f,%.1f)位置紧急降落\n\n", current_pose.pose.position.x, current_pose.pose.position.y);
                land(nh, cmd_pose_pub, cmd_pub, current_pose);
                return 0;
            }
            geometry_msgs::Pose pose_msg;
            pose_msg.position.x = wp.pose.position.x;
            pose_msg.position.y = wp.pose.position.y;
            pose_msg.position.z = wp.pose.position.z;
            pose_msg.orientation.w = 1.0;
            cmd_pose_pub.publish(pose_msg);
            ros::spinOnce();
            rate.sleep();

            //检查是否到达航点
            double dx = wp.pose.position.x - current_pose.pose.position.x;
            double dy = wp.pose.position.y - current_pose.pose.position.y;
            if (std::hypot(dx, dy) < pa.reach_r) {
                break;
            }
        }
    }

    //栅格分辨率受限，再次精确飞向目标点
    ROS_INFO("\n[iris_offboard_node] 前往目标点(%.1f, %.1f)\n\n", gx + startx, gy + starty);
    while (ros::ok()) {
        if (irisInNoFlyZone(current_pose.pose.position.x,  current_pose.pose.position.y, zones, pa)){
            ROS_WARN("\n[iris_offboard_node] 违规进入禁飞区！正在(%.1f,%.1f)位置紧急降落\n\n", current_pose.pose.position.x, current_pose.pose.position.y);
            land(nh, cmd_pose_pub, cmd_pub, current_pose);
            return 0;
        }
        geometry_msgs::Pose pose_msg;
        pose_msg.position.x = gx;
        pose_msg.position.y = gy;
        pose_msg.position.z = pa.cruise_altitude;
        pose_msg.orientation.w = 1.0;
        cmd_pose_pub.publish(pose_msg);
        ros::spinOnce();
        rate.sleep();

        //检查是否到达航点
        double dx = gx - current_pose.pose.position.x;
        double dy = gy - current_pose.pose.position.y;
        if (std::hypot(dx, dy) < pa.precise_r) {
            break;
        }
    }
    ROS_INFO("\n[iris_offboard_node] 实际抵达点(%.1f, %.1f)\n\n", current_pose.pose.position.x, current_pose.pose.position.y);

    //启动危重人员追踪脚本
    ROS_INFO("\n[iris_offboard_node] 启动危重人员追踪脚本，等待追踪完成\n\n");
    cmd = "python3 " + track_pkg_path + "/scripts/severe_track_node.py &";
system(cmd.c_str());

    //等待危重人员追踪完成信号
    severe_track_completed = false; //重置标志位
    while (ros::ok() && !severe_track_completed) {
        ros::spinOnce();
        wait_rate.sleep();
    }
    
    //追踪完成后悬停
    hoverForSeconds(cmd_pose_pub, current_pose, 1.0, 0.5 - startz); 
    takeoffToAlt(cmd_pose_pub, current_pose, pa.cruise_altitude-startz, pa);
    
    //开始返回起点流程
    ROS_INFO("\n[iris_offboard_node] 正在返回起始点\n\n");
    sx = current_pose.pose.position.x;
    sy = current_pose.pose.position.y;
    gx = 0.0, gy = 0.0;
    auto path3 = astarPlan(sx, sy, gx, gy,zones,pa);
    if (path3.empty()) {
        ROS_ERROR("\n[iris_offboard_node] A*路径规划失败！\n\n");
        return -1;
    }
    ros::Publisher path_pub3 = nh.advertise<nav_msgs::Path>("global_path3", 10, true);
    nav_msgs::Path path_msg3;
    path_msg3.header.frame_id = "map";
    path_msg3.poses = path3;
    path_pub3.publish(path_msg3);

    //再次沿轨迹飞行
    for (const auto& wp : path3) {
        ROS_INFO("\n[iris_offboard_node] 前往航点(%.1f, %.1f)\n\n", wp.pose.position.x, wp.pose.position.y);

        while (ros::ok()) {
            if (irisInNoFlyZone(current_pose.pose.position.x,  current_pose.pose.position.y, zones, pa)){
                ROS_WARN("\n[iris_offboard_node] 违规进入禁飞区！正在(%.1f,%.1f)位置紧急降落\n\n", current_pose.pose.position.x, current_pose.pose.position.y);
                land(nh, cmd_pose_pub, cmd_pub, current_pose);
                return 0;
            }
            geometry_msgs::Pose ps;
            ps.position.x = wp.pose.position.x;
            ps.position.y = wp.pose.position.y;
            ps.position.z = wp.pose.position.z;
            ps.orientation.w = 1.0;
            cmd_pose_pub.publish(ps);
            ros::spinOnce();
            rate.sleep();

            //检查是否到达航点
            double dx = wp.pose.position.x - current_pose.pose.position.x;
            double dy = wp.pose.position.y - current_pose.pose.position.y;
            if (std::hypot(dx, dy) < pa.reach_r) {
                break;
            }
        }
    }

    //降落 
    ROS_INFO("\n[iris_offboard_node] 开始降落\n\n");
    landToAlt(nh,cmd_vel_pub, current_pose, 10.0, pa);
    land(nh, cmd_pose_pub, cmd_pub, current_pose);
    ROS_INFO("\n[iris_offboard_node] 任务B执行完成\n\n");

    //任务完成后发布completed状态
    status_msg.status = "completed";
    status_msg.progress = 1.0;
    status_pub.publish(status_msg);
    ROS_INFO("\n[iris_offboard_node] 已向主控制器上报任务完成状态\n\n");

    return 0;
}

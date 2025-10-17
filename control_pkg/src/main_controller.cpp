#include <ros/ros.h>
#include <stdlib.h>
#include <fly_pkg/ControlCommand.h>
#include <fly_pkg/NodeStatus.h>

//全局变量：固定翼和四旋翼状态
std::string vtol_status = "not_started";
std::string iris_status = "not_started";  

//记录上一次状态，用于判断状态是否变化
std::string last_vtol_status = "";
std::string last_iris_status = "";

//回调函数：接收状态（仅在状态变化时打印日志）
void vtol_status_callback(const fly_pkg::NodeStatus::ConstPtr& msg) {
    if (msg->node_name == "vtol_offboard_node") {
        if (vtol_status != msg->status) {
            vtol_status = msg->status;
            ROS_INFO("\n[main_controller] [固定翼] %s\n\n", msg->status.c_str()); 
            last_vtol_status = vtol_status;
        }
    }
    else if (msg->node_name == "iris_offboard_node") {
        if (iris_status != msg->status) {
            iris_status = msg->status;
            ROS_INFO("\n[main_controller] [四旋翼] %s\n\n", msg->status.c_str()); 
            last_iris_status = iris_status;
        }
    }
}

//启动固定翼节点
bool start_vtol_node() {
    ROS_INFO("\n[main_controller] 准备启动固定翼节点\n\n");  
    std::string command = "roslaunch fly_pkg vtol_offboard.launch &";  
    int ret = system(command.c_str());
    
    if (ret == 0) {
        ROS_INFO("\n[main_controller] 固定翼节点启动命令执行成功\n\n");
        return true;
    } else {
        ROS_ERROR("\n[main_controller] 固定翼节点启动命令执行失败（返回码: %d）\n\n", ret);
        return false;
    }
}

//启动四旋翼节点
bool start_iris_node() {
    ROS_INFO("\n[main_controller] 准备启动四旋翼节点\n\n");
    std::string command = "roslaunch fly_pkg iris_offboard.launch &";
    int ret = system(command.c_str());
    
    if (ret == 0) {
        ROS_INFO("\n[main_controller] 四旋翼节点启动命令执行成功\n\n");
        return true;
    } else {
        ROS_ERROR("\n[main_controller] 四旋翼节点启动命令执行失败（返回码: %d）\n\n", ret);
        return false;
    }
}

//发送控制指令
void send_command(ros::Publisher& cmd_pub, const std::string& target_node, const std::string& cmd) {
    fly_pkg::ControlCommand msg;
    msg.node_name = target_node;
    msg.command = cmd;
    cmd_pub.publish(msg);
    ROS_INFO("\n[main_controller] 已向%s发送指令: %s\n\n", target_node.c_str(), cmd.c_str());
}

//等待目标状态
bool wait_for_node_state(const std::string& node_name, const std::string& target_state, double timeout = 30.0) {
    ros::Rate rate(10);
    double elapsed = 0.0;
    ROS_INFO("\n[main_controller] 开始等待%s进入%s状态（超时时间: %.1f秒）\n\n", 
             node_name.c_str(), target_state.c_str(), timeout);
    
    while (ros::ok() && elapsed < timeout) {
        if ((node_name == "vtol_offboard_node" && vtol_status == target_state) ||
            (node_name == "iris_offboard_node" && iris_status == target_state)) {
            ROS_INFO("\n[main_controller] %s已成功进入%s状态\n\n", node_name.c_str(), target_state.c_str());
            return true;
        }
        rate.sleep();
        elapsed += 0.1;
        ros::spinOnce();
    }
    
    ROS_ERROR("\n[main_controller] 等待%s进入%s状态超时（已等待: %.1f秒）\n\n", 
             node_name.c_str(), target_state.c_str(), elapsed);
    return false;
}

int main(int argc, char**argv) {
    setlocale(LC_CTYPE, "zh_CN.utf8");//防止中文乱码
    ros::init(argc, argv, "main_controller");
    ros::NodeHandle nh;

    //初始化订阅者和发布者
    ros::Subscriber status_sub = nh.subscribe("/node_status", 10, vtol_status_callback);
    ros::Publisher cmd_pub = nh.advertise<fly_pkg::ControlCommand>("/control_command", 10);
    ROS_INFO("\n[main_controller] 主控制节点初始化完成，开始协调各任务节点\n\n");

    //步骤1：启动四旋翼节点
    bool iris_started = start_iris_node();
    if (!iris_started) {
        ROS_FATAL("\n[main_controller] 四旋翼节点启动失败，无法继续执行任务流程，程序将退出\n\n");
        return 1;
    }

    //步骤2：等待四旋翼初始化完成
    bool iris_ready = wait_for_node_state("iris_offboard_node", "idle", 60.0);
    if (!iris_ready) {
        ROS_FATAL("\n[main_controller] 四旋翼节点未能完成初始化，任务流程中断，程序将退出\n\n");
        return 1;
    }

    //步骤3：启动固定翼节点
    bool vtol_started = start_vtol_node();
    if (!vtol_started) {
        ROS_FATAL("\n[main_controller] 固定翼节点启动失败，任务流程中断，程序将退出\n\n");
        return 1;
    }

    //步骤4：等待固定翼初始化完成
    bool vtol_ready = wait_for_node_state("vtol_offboard_node", "idle", 60.0);
    if (!vtol_ready) {
        ROS_FATAL("\n[main_controller] 固定翼节点未能完成初始化，任务流程中断，程序将退出\n\n");
        return 1;
    }

    //步骤5：启动固定翼任务
    send_command(cmd_pub, "vtol_offboard_node", "start");
    bool vtol_running = wait_for_node_state("vtol_offboard_node", "running", 30.0);
    if (!vtol_running) {
        ROS_FATAL("\n[main_controller] 固定翼任务未能启动，任务流程中断，程序将退出\n\n");
        return 1;
    }

    //监控固定翼任务执行
    ROS_INFO("\n[main_controller] 开始监控固定翼任务执行过程\n\n");
    ros::Rate rate(10);
    while (ros::ok() && vtol_status != "completed") {
        ros::spinOnce();
        rate.sleep();
    }

    if (vtol_status != "completed") {
        ROS_FATAL("\n[main_controller] 固定翼任务未正常完成，程序将退出\n\n");
        return 1;
    }
    ROS_INFO("\n[main_controller] 固定翼任务已成功完成\n\n");

    //步骤6：启动四旋翼任务
    send_command(cmd_pub, "iris_offboard_node", "takeoff");
    bool iris_running = wait_for_node_state("iris_offboard_node", "running", 60.0);
    if (!iris_running) {
        ROS_FATAL("\n[main_controller] 四旋翼任务未能启动，任务流程中断，程序将退出\n\n");
        return 1;
    }

    //监控四旋翼任务执行
    ROS_INFO("\n[main_controller] 开始监控四旋翼任务执行过程\n\n");
    while (ros::ok() && iris_status != "completed") {
        ros::spinOnce();
        rate.sleep();
    }

    if (iris_status != "completed") {
        ROS_FATAL("\n[main_controller] 四旋翼任务未正常完成，程序将退出\n\n");
        return 1;
    }
    ROS_INFO("\n[main_controller] 四旋翼任务已成功完成\n\n");

    //所有任务完成
    ROS_INFO("\n[main_controller] 所有节点任务均已成功完成，主控制节点退出\n\n");
    return 0;
}
    

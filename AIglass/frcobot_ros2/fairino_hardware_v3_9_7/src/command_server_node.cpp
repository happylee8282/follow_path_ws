#include "fairino_hardware/command_server.hpp"
#include "rclcpp/rclcpp.hpp"

int main(int argc, char *argv[]) {
    rclcpp::init(argc, argv);
    try {
        // The command node already publishes SDK feedback. Do not start the
        // legacy CNDE node, which reconfigures the controller UDP stream.
        auto node = std::make_shared<robot_command_thread>("fr_command_server");
        // Two threads: the state timer has its own callback group and keeps publishing while
        // a command blocks; commands stay serialized in the node's default callback group.
        rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
        executor.add_node(node);
        executor.spin();
    } catch (const std::exception &error) {
        RCLCPP_ERROR(rclcpp::get_logger("fr_command_server"), "%s", error.what());
        if (rclcpp::ok()) rclcpp::shutdown();
        return 1;
    } catch (...) {
        // e.g. XmlRpc::XmlRpcException from the SDK, which is not a std::exception
        RCLCPP_ERROR(rclcpp::get_logger("fr_command_server"), "non-standard exception");
        if (rclcpp::ok()) rclcpp::shutdown();
        return 1;
    }
    if (rclcpp::ok()) rclcpp::shutdown();
    return 0;
}

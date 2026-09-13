// Continuous read-only camera/LowState/RobotState feed. No control publishers/services.
#include <igris_c_sdk/channel_factory.hpp>
#include <igris_c_sdk/igris_c_msgs.hpp>
#include <igris_c_sdk/subscriber.hpp>
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;
using namespace igris_c_sdk;
namespace msg = igris_c::msg::dds;
std::atomic<bool> running{true};
void stop(int) { running = false; }
double now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc != 4) return 1; // DOMAIN NAMESPACE OUTPUT_DIRECTORY; XML from environment.
    fs::path out(argv[3]); fs::create_directories(out);
    std::signal(SIGINT, stop); std::signal(SIGTERM, stop);
    auto channel = ChannelFactory::Instance();
    channel->Init(std::stoi(argv[1]), argv[2]);
    if (!channel->IsInitialized()) return 1;
    std::mutex mutex;
    msg::CompressedMessage image, depth;
    msg::LowState low;
    msg::RobotState robot;
    double image_time=0, depth_time=0, low_time=0, robot_time=0;
    size_t images=0, depths=0, lows=0, robots=0, saved=0;
    Subscriber<msg::CompressedMessage> camera("sensor/d435_color", QosProfile::SensorData());
    Subscriber<msg::CompressedMessage> depth_camera("sensor/d435_depth", QosProfile::SensorData());
    Subscriber<msg::LowState> joints("rt/lowstate", QosProfile::SensorData());
    Subscriber<msg::RobotState> state("rt/robotstate");
    if (!camera.init([&](const auto& m) { std::lock_guard<std::mutex> l(mutex); image=m; image_time=now(); ++images; }) ||
        !depth_camera.init([&](const auto& m) { std::lock_guard<std::mutex> l(mutex); depth=m; depth_time=now(); ++depths; }) ||
        !joints.init([&](const auto& m) { std::lock_guard<std::mutex> l(mutex); low=m; low_time=now(); ++lows; }) ||
        !state.init([&](const auto& m) { std::lock_guard<std::mutex> l(mutex); robot=m; robot_time=now(); ++robots; })) return 1;
    while (running) {
        {
            std::lock_guard<std::mutex> l(mutex);
            if (images != saved && image.format() == "jpeg") {
                std::ofstream f(out/"camera.tmp", std::ios::binary);
                f.write(reinterpret_cast<const char*>(image.image_data().data()), image.image_data().size());
                f.close();
                if (!f) return 1;
                fs::rename(out/"camera.tmp", out/"camera.jpg"); saved=images;
            }
            std::ostringstream f; f << std::setprecision(17);
            f << "{\"generated_unix_s\":" << now()
              << ",\"camera_received_unix_s\":" << image_time
              << ",\"camera_frames\":" << images << ",\"jpeg_frames_saved\":" << saved
              << ",\"camera_source_sec\":" << image.header().sec()
              << ",\"camera_source_nanosec\":" << image.header().nanosec()
              << ",\"camera_source_seq\":" << image.header().seq()
              << ",\"depth_received_unix_s\":" << depth_time
              << ",\"depth_frames\":" << depths
              << ",\"depth_source_sec\":" << depth.header().sec()
              << ",\"depth_source_nanosec\":" << depth.header().nanosec()
              << ",\"depth_source_seq\":" << depth.header().seq()
              << ",\"depth_format\":" << std::quoted(depth.format())
              << ",\"color_payload_bytes\":" << image.image_data().size()
              << ",\"depth_payload_bytes\":" << depth.image_data().size()
              << ",\"low_received_unix_s\":" << low_time << ",\"low_samples\":" << lows
              << ",\"low_source_sec\":" << low.header().sec()
              << ",\"low_source_nanosec\":" << low.header().nanosec()
              << ",\"low_source_seq\":" << low.header().seq()
              << ",\"robot_received_unix_s\":" << robot_time << ",\"robot_samples\":" << robots
              << ",\"robot_state_code\":" << static_cast<int>(robot.state())
              << ",\"robot_environment_code\":" << static_cast<int>(robot.environment())
              << ",\"q\":[";
            for (size_t i=0;i<31;++i) { if(i) f << ','; f << low.joint_state()[i].q(); }
            f << "],\"dq\":[";
            for (size_t i=0;i<31;++i) { if(i) f << ','; f << low.joint_state()[i].dq(); }
            f << "],\"actuation_commands_sent\":0,\"camera_settings_changed\":false}";
            std::ofstream status(out/"observation.tmp"); status << f.str();
            status.close(); if (!status) return 1;
            fs::rename(out/"observation.tmp", out/"observation.json");
            // One rename publishes image bytes and their joint/source metadata together.
            // This is host-receive pairing, not verified exposure-clock synchronization.
            if (saved && image.format() == "jpeg") {
                std::ofstream packet(out/"frame.tmp", std::ios::binary);
                packet << f.str() << '\n';
                packet.write(reinterpret_cast<const char*>(image.image_data().data()), image.image_data().size());
                packet.write(reinterpret_cast<const char*>(depth.image_data().data()), depth.image_data().size());
                packet.close(); if (!packet) return 1;
                fs::rename(out/"frame.tmp", out/"frame.packet");
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    camera.stop(); depth_camera.stop(); joints.stop(); state.stop(); channel->Release();
}

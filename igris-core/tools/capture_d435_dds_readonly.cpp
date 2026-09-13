// Subscribe to an already running D435 publisher; no publishers or services.
#include <igris_c_sdk/channel_factory.hpp>
#include <igris_c_sdk/igris_c_msgs.hpp>
#include <igris_c_sdk/subscriber.hpp>
#include <chrono>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>

int main(int argc, char** argv) {
    if (argc != 4) return 1; // DOMAIN NAMESPACE OUTPUT_PREFIX; XML from environment.
    using namespace igris_c_sdk;
    using Message = igris_c::msg::dds::CompressedMessage;
    auto channel = ChannelFactory::Instance();
    channel->Init(std::stoi(argv[1]), argv[2]);
    if (!channel->IsInitialized()) return 1;
    Message last;
    std::mutex mutex;
    size_t count = 0;
    Subscriber<Message> sub("sensor/d435_color", QosProfile::SensorData());
    if (!sub.init([&](const Message& msg) {
            std::lock_guard<std::mutex> guard(mutex);
            last = msg; ++count;
        })) return 1;
    std::this_thread::sleep_for(std::chrono::seconds(6));
    sub.stop();
    channel->Release();
    std::ofstream meta(std::string(argv[3])+".txt");
    meta << "frames_received=" << count << "\ncommands_sent=0\n"
         << "format=" << last.format() << "\n"
         << "source_seq=" << last.header().seq() << "\n"
         << "source_sec=" << last.header().sec() << "\n"
         << "source_nanosec=" << last.header().nanosec() << "\n";
    if (count) {
        std::ofstream frame(std::string(argv[3])+".bin", std::ios::binary);
        frame.write(reinterpret_cast<const char*>(last.image_data().data()), last.image_data().size());
        if (!frame) return 1;
    }
    std::cout << "frames_received=" << count << " commands_sent=0\n";
    return count ? 0 : 2;
}

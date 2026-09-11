// Bounded, read-only subscription. Never constructs a command publisher.
#include <dds/dds.hpp>
#include <igris_c_sdk/igris_c_msgs.hpp>
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>
int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    const std::string stream=argc==3?argv[2]:"d435_color";
    if(stream!="d435_color" && stream!="eyes_stereo") return 2;
    using Message = igris_c::msg::dds::CompressedMessage;
    dds::domain::DomainParticipant participant(0);
    dds::topic::Topic<Message> topic(participant,"igris_c_IG17/sensor/"+stream);
    dds::sub::Subscriber subscriber(participant);
    auto qos=subscriber.default_datareader_qos();
    qos << dds::core::policy::Reliability::BestEffort()
        << dds::core::policy::Durability::Volatile()
        << dds::core::policy::History::KeepLast(1);
    dds::sub::DataReader<Message> reader(subscriber,topic,qos);
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(20);
    while(std::chrono::steady_clock::now()<deadline) {
        auto samples=reader.take();
        for(const auto& sample:samples) {
            if(!sample.info().valid() || sample.data().image_data().empty()) continue;
            const auto& m=sample.data();
            std::ofstream file(argv[1],std::ios::binary);
            file.write(reinterpret_cast<const char*>(m.image_data().data()),m.image_data().size());
            file.close();
            if(!file) return 3;
            std::cout << "format=" << m.format() << " bytes=" << m.image_data().size()
                      << " seq=" << m.header().seq() << " stamp=" << m.header().sec()
                      << "." << m.header().nanosec() << std::endl;
            return 0;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::cerr << "No camera samples within 20 seconds\n";
    return 4;
}

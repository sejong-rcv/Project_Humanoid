// Sends only the explicitly approved RealSense configuration request.
#include <dds/dds.hpp>
#include <igris_c_sdk/igris_c_msgs.hpp>
#include <chrono>
#include <iostream>
#include <thread>
int main() {
    using Request=igris_c::msg::dds::RealsenseConfigRequest;
    using Response=igris_c::msg::dds::ServiceResponse;
    dds::domain::DomainParticipant participant(0);
    dds::topic::Topic<Request> topic(participant,"igris_c_IG17/sensor/realsense_config_request");
    dds::topic::Topic<Response> reply(participant,"igris_c_IG17/sensor/camera_config_response");
    dds::pub::Publisher pub(participant);
    dds::sub::Subscriber sub(participant);
    dds::pub::DataWriter<Request> writer(pub,topic);
    dds::sub::DataReader<Response> reader(sub,reply);
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);
    while(writer.publication_matched_status().current_count()==0) {
        if(std::chrono::steady_clock::now()>deadline) return 2;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    Request r;
    std::string id="codex_depth_"+std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    r.request_id(id); r.d_435_width(640); r.d_435_height(480);
    r.d_435_fps(30); r.d_435_jpeg_quality(40);
    r.enable_color(true); r.enable_depth(true); r.enable_ir(false);
    writer.write(r);
    std::cout<<"SENT "<<id<<std::endl;
    const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(35);
    while(std::chrono::steady_clock::now()<end) {
        for(const auto& s:reader.take()) {
            if(s.info().valid() && s.data().request_id()==id) {
                std::cout<<"success="<<s.data().success()<<" message="<<s.data().message()
                         <<" error_code="<<s.data().error_code()<<std::endl;
                return s.data().success()?0:4;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::cerr<<"ACK timeout; inspect remote state before retry\n";
    return 3;
}

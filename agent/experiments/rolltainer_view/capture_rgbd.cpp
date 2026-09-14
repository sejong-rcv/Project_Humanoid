// Receives existing color/depth publications only; does not open the camera.
#include <dds/dds.hpp>
#include <igris_c_sdk/igris_c_msgs.hpp>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <thread>
int main(int argc,char**argv) {
    if(argc!=2) return 2;
    std::filesystem::path out(argv[1]);
    if(std::filesystem::exists(out)) {std::cerr<<"Output already exists\n";return 2;}
    std::filesystem::create_directories(out);
    using Message=igris_c::msg::dds::CompressedMessage;
    dds::domain::DomainParticipant p(0);
    dds::sub::Subscriber sub(p);
    auto qos=sub.default_datareader_qos();
    qos<<dds::core::policy::Reliability::BestEffort()<<dds::core::policy::History::KeepLast(5);
    dds::topic::Topic<Message> tc(p,"igris_c_IG17/sensor/d435_color"),td(p,"igris_c_IG17/sensor/d435_depth");
    dds::sub::DataReader<Message> rc(sub,tc,qos),rd(sub,td,qos);
    std::ofstream meta(out/"frames.tsv");
    meta<<"stream\tindex\tseq\tsec\tnanosec\tformat\tbytes\tfile\n";
    int nc=0,nd=0;
    auto drain=[&](dds::sub::DataReader<Message>& reader,const std::string& stream,int& n){
        for(const auto&s:reader.take()) {
            if(!s.info().valid()||s.data().image_data().empty()||n>=20)continue;
            const auto&m=s.data();
            std::string name=stream+"_"+std::to_string(n)+".bin";
            std::ofstream f(out/name,std::ios::binary);
            f.write(reinterpret_cast<const char*>(m.image_data().data()),m.image_data().size());
            f.close(); if(!f)throw std::runtime_error("write failed");
            meta<<stream<<'\t'<<n<<'\t'<<m.header().seq()<<'\t'<<m.header().sec()<<'\t'<<m.header().nanosec()
                <<'\t'<<m.format()<<'\t'<<m.image_data().size()<<'\t'<<name<<'\n';
            n++;
        }
    };
    auto end=std::chrono::steady_clock::now()+std::chrono::seconds(20);
    while(std::chrono::steady_clock::now()<end&&(nc<20||nd<20)) {
        drain(rc,"color",nc);drain(rd,"depth",nd);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::cout<<"color="<<nc<<" depth="<<nd<<std::endl;
    return nc&&nd?0:4;
}

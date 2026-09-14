// TOW3 MasterArmState subscriber only. No command publishers or service clients.
#include <igris_c_sdk/channel_factory.hpp>
#include <igris_c_sdk/igris_c_msgs.hpp>
#include <igris_c_sdk/subscriber.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <sys/prctl.h>
#include <thread>
namespace msg=igris_c::msg::dds;
using namespace igris_c_sdk;
std::atomic<bool> running{true};
void stop_signal(int){running=false;}
long long mono(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
long long wall(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
std::string escaped(const std::string& s){
 std::ostringstream o;o<<'"';
 for(unsigned char c:s){if(c=='"'||c=='\\')o<<'\\'<<c;else if(c<32)o<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<int(c)<<std::dec;else o<<c;}
 o<<'"';return o.str();
}
void number(std::ostream& o,double v){if(std::isfinite(v))o<<v;else o<<"null";}
template<class V>void array(std::ostream& o,const V& v){o<<'[';bool comma=false;for(auto x:v){if(comma)o<<',';number(o,x);comma=true;}o<<']';}
void header(std::ostream& o,const msg::Header& h){auto f=h.frame_id();std::string id(f.begin(),std::find(f.begin(),f.end(),'\0'));
 o<<"{\"sequence\":"<<h.seq()<<",\"timestamp\":{\"sec\":"<<h.sec()<<",\"nanosec\":"<<h.nanosec()<<"},\"frame_id\":"<<escaped(id)<<'}';}
struct Sample{msg::MasterArmState data;long long received_ns,wall_ns;};
void emit(const Sample& s,unsigned long long dropped){
 const auto& m=s.data;std::ostringstream o;o<<std::setprecision(17);
 o<<"{\"record_type\":\"sample\",\"stream\":\"tow3_masterarmstate\",\"source\":\"cyclonedds\",\"host_receive_monotonic_ns\":"<<s.received_ns
  <<",\"host_receive_wall_time_ns\":"<<s.wall_ns<<",\"native_queue_dropped_total\":"<<dropped<<",\"source_header\":";header(o,m.header());
 o<<",\"data\":{\"state\":"<<int(m.state())<<",\"joint_state\":[";
 for(size_t i=0;i<31;i++){if(i)o<<',';const auto& j=m.joint_state()[i];o<<"{\"q\":";number(o,j.q());o<<",\"dq\":";number(o,j.dq());o<<",\"tau_est\":";number(o,j.tau_est());o<<",\"status_bits\":"<<j.status_bits()<<'}';}
 o<<"],\"motor_state\":[";
 for(size_t i=0;i<31;i++){if(i)o<<',';const auto& j=m.motor_state()[i];o<<"{\"q\":";number(o,j.q());o<<",\"dq\":";number(o,j.dq());o<<",\"tau_est\":";number(o,j.tau_est());o<<",\"temperature\":"<<j.temperature()<<",\"status_bits\":"<<j.status_bits()<<'}';}
 o<<"],\"imu_state\":{\"quaternion\":";array(o,m.imu_state().quaternion());o<<",\"gyroscope\":";array(o,m.imu_state().gyroscope());o<<",\"accelerometer\":";array(o,m.imu_state().accelerometer());o<<",\"rpy\":";array(o,m.imu_state().rpy());
 o<<"},\"joy_state\":{\"source_header\":";header(o,m.joy_state().header());o<<",\"axes\":";array(o,m.joy_state().axes());o<<",\"buttons\":";array(o,m.joy_state().buttons());o<<"}}}";
 std::cout<<o.str()<<'\n'<<std::flush;
}
int main(int argc,char** argv){
 if(argc==2 && std::string(argv[1])=="--self-test"){
  msg::MasterArmState m;m.header().seq(42);m.header().sec(123);m.header().nanosec(456);m.state(msg::MasterArmConnState::INITIALIZED);
  m.joint_state()[15].q(.125f);m.motor_state()[15].temperature(24);m.joy_state().buttons({0,1});emit({m,1,2},0);return 0;
 }
 if(argc!=3){std::cerr<<"usage: tow3_masterarm_feed DOMAIN NAMESPACE\n";return 2;}
 std::signal(SIGINT,stop_signal);std::signal(SIGTERM,stop_signal);prctl(PR_SET_PDEATHSIG,SIGTERM);
 // Keep SDK diagnostic stdout separate from the sample pipe.
 auto* stdout_buffer=std::cout.rdbuf(std::cerr.rdbuf());
 auto c=ChannelFactory::Instance();c->Init(std::stoi(argv[1]),argv[2]);if(!c->IsInitialized())return 3;
 std::mutex mutex;std::condition_variable ready;std::deque<Sample> queue;std::atomic<unsigned long long> dropped{0};
 auto qos=QosProfile::SensorData();qos.depth=1024;
 Subscriber<msg::MasterArmState> sub("rt/masterarmstate",qos);
 if(!sub.init([&](const auto& m){
  Sample s{m,mono(),wall()};{std::lock_guard<std::mutex> l(mutex);if(queue.size()>=4096){++dropped;return;}queue.push_back(std::move(s));}ready.notify_one();
 }))return 4;
 std::cout.rdbuf(stdout_buffer);
 while(running){Sample s;{std::unique_lock<std::mutex> l(mutex);ready.wait_for(l,std::chrono::milliseconds(100),[&]{return !queue.empty()||!running;});if(queue.empty())continue;s=std::move(queue.front());queue.pop_front();}emit(s,dropped.load());if(!std::cout)break;}
 std::cout.rdbuf(std::cerr.rdbuf());sub.stop();c->Release();
 std::cerr<<"native_queue_dropped_total="<<dropped.load()<<'\n';
 return 0;
}

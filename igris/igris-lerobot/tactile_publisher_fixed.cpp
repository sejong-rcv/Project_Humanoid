// tactile_publisher
//
// Ports /home/igrisc/workspace/tactile/tactile_zmq_sender.py (Arduino tactile
// matrix over USB serial -> ZMQ PUB) onto the robot's CycloneDDS topic
// structure, without modifying the original script.
//
// Pipeline (updated for the current binary firmware):
//   0xAA 0x55 + 12 rows * (32 one-hot uint16 + 1 all-high-sum uint16)
//   raw_all = all_high_sum / 16
//   denom = EMA(max(1023 - raw_all, 2)), alpha=0.3
//   g = one_hot / denom
//   -> initial 31-frame per-pixel median baseline
//   -> normalized = clip((g - median - THRESHOLD) / NOISE_SCALE, 0, 1)
//   -> float32 12x32 in [0,1]
//
// Published as igris_c::msg::dds::ImageFrame (encoding "32FC1", height=12,
// width=32, step=128) on <namespace>/sensor/<worker>, BEST_EFFORT/VOLATILE —
// same QoS family as the stock camera streams.
//
// Timing model: the publish loop runs at a fixed --rate (default 100 Hz,
// matching the original sender), but header.stamp is the CLOCK_REALTIME
// instant the frame finished parsing off the wire and header.seq is the
// sensor frame counter. Re-sent (unchanged) frames carry the same stamp/seq,
// so consumers can both align against camera/robot-state stamps (same host
// clock) and deduplicate. --rate 0 publishes once per sensor frame instead.
//
// Device identity: the two tactile sensors carry identical FTDI serial
// numbers, so (as with the wrist cameras) identity comes from the USB port:
// use /dev/serial/by-path/... paths, mapped per worker in tactile_map.conf.

#include "igris_c_sdk/channel_factory.hpp"
#include "igris_c_sdk/igris_c_msgs.hpp"
#include "igris_c_sdk/publisher.hpp"

#include <fcntl.h>
#include <linux/serial.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using ImageFrame = igris_c::msg::dds::ImageFrame;

std::atomic<bool> g_running{true};
void handle_signal(int) { g_running = false; }

struct Options {
    std::string worker;           // rcv_tactile_left / rcv_tactile_right (also frame_id)
    std::string topic;            // default: sensor/<worker>
    std::string device;           // /dev/serial/by-path/... ; --map fills it per worker
    std::string map_file;         // worker=device lines; --device wins over it
    std::string ns;               // DDS namespace prefix, e.g. igris_c_IG17
    int domain       = 0;
    int baud         = 2000000;
    int rows         = 12;
    int cols         = 32;
    double threshold = 0.05;
    double noise_scale = 3.0;
    int calib_frames = 31;
    double rate      = 100.0;     // fixed publish rate; 0 = publish per sensor frame
    bool reliable    = false;
};

void usage() {
    std::cout <<
        "usage: tactile_publisher --worker NAME [options]\n"
        "  --worker NAME        publisher identity, used as frame_id (required)\n"
        "  --topic T            output topic before namespace (default: sensor/<worker>)\n"
        "  --device DEV         serial device (prefer /dev/serial/by-path/...)\n"
        "  --map FILE           worker=device mapping file; --device wins\n"
        "  --namespace NS       DDS namespace prefix (default: none)\n"
        "  --domain N           DDS domain id (default: 0)\n"
        "  --baud N             serial baud rate (default: 2000000)\n"
        "  --rate HZ            fixed publish rate; 0 = per sensor frame (default: 100)\n"
        "  --threshold N        g-domain contact threshold (default: 0.05)\n"
        "  --noise-scale N      g-domain normalization divisor (default: 3.0)\n"
        "  --calib-frames N     median baseline frame count (default: 31)\n"
        "  --reliable           publish RELIABLE instead of BEST_EFFORT\n";
}

std::optional<Options> parse_args(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        if (a == "--worker") { if (auto v = next()) o.worker = v; }
        else if (a == "--topic") { if (auto v = next()) o.topic = v; }
        else if (a == "--device") { if (auto v = next()) o.device = v; }
        else if (a == "--map") { if (auto v = next()) o.map_file = v; }
        else if (a == "--namespace") { if (auto v = next()) o.ns = v; }
        else if (a == "--domain") { if (auto v = next()) o.domain = std::stoi(v); }
        else if (a == "--baud") { if (auto v = next()) o.baud = std::stoi(v); }
        else if (a == "--rate") { if (auto v = next()) o.rate = std::stod(v); }
        else if (a == "--threshold") { if (auto v = next()) o.threshold = std::stod(v); }
        else if (a == "--noise-scale") { if (auto v = next()) o.noise_scale = std::stod(v); }
        else if (a == "--calib-frames") { if (auto v = next()) o.calib_frames = std::stoi(v); }
        else if (a == "--reliable") { o.reliable = true; }
        else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
        else { std::cerr << "unknown arg: " << a << "\n"; return std::nullopt; }
    }
    if (o.worker.empty()) { usage(); return std::nullopt; }
    if (o.topic.empty()) o.topic = "sensor/" + o.worker;
    if (o.device.empty() && !o.map_file.empty()) {
        std::ifstream mf(o.map_file);
        if (!mf) { std::cerr << "cannot read map file: " << o.map_file << "\n"; return std::nullopt; }
        std::string line;
        while (std::getline(mf, line)) {
            auto h = line.find('#');
            if (h != std::string::npos) line.erase(h);
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            auto trim = [](std::string s) {
                s.erase(0, s.find_first_not_of(" \t\r"));
                s.erase(s.find_last_not_of(" \t\r") + 1);
                return s;
            };
            if (trim(line.substr(0, eq)) == o.worker) { o.device = trim(line.substr(eq + 1)); break; }
        }
        if (o.device.empty()) { std::cerr << "no entry for \"" << o.worker << "\" in " << o.map_file << "\n"; return std::nullopt; }
    }
    if (o.device.empty()) { std::cerr << "no --device and no --map entry\n"; return std::nullopt; }
    return o;
}

speed_t baud_constant(int baud) {
    switch (baud) {
        case 115200:  return B115200;
        case 230400:  return B230400;
        case 460800:  return B460800;
        case 921600:  return B921600;
        case 1000000: return B1000000;
        case 2000000: return B2000000;
        case 3000000: return B3000000;
        default:      return 0;
    }
}

// ---------------------------------------------------------------------------
// Serial port (raw, non-canonical)
// ---------------------------------------------------------------------------
class SerialPort {
  public:
    ~SerialPort() { close_dev(); }

    bool open_dev(const std::string &device, int baud, std::string &err) {
        speed_t sp = baud_constant(baud);
        if (sp == 0) { err = "unsupported baud " + std::to_string(baud); return false; }
        fd_ = ::open(device.c_str(), O_RDONLY | O_NOCTTY);
        if (fd_ < 0) { err = "open " + device + ": " + std::strerror(errno); return false; }

        termios tio{};
        if (tcgetattr(fd_, &tio) != 0) { err = std::string("tcgetattr: ") + std::strerror(errno); close_dev(); return false; }
        cfmakeraw(&tio);
        cfsetispeed(&tio, sp);
        cfsetospeed(&tio, sp);
        tio.c_cflag |= CLOCAL | CREAD;
        tio.c_cc[VMIN]  = 0;   // with VTIME: block up to 0.1 s, return what arrived
        tio.c_cc[VTIME] = 1;
        if (tcsetattr(fd_, TCSANOW, &tio) != 0) { err = std::string("tcsetattr: ") + std::strerror(errno); close_dev(); return false; }

        // FTDI latency timer defaults to 16 ms; ASYNC_LOW_LATENCY (allowed for
        // non-root) drops it to 1 ms so frame stamps track wire arrival.
        serial_struct ser{};
        if (ioctl(fd_, TIOCGSERIAL, &ser) == 0) {
            ser.flags |= ASYNC_LOW_LATENCY;
            ioctl(fd_, TIOCSSERIAL, &ser);  // best effort
        }
        tcflush(fd_, TCIFLUSH);
        return true;
    }

    // Returns bytes read (0 on timeout), -1 on error.
    ssize_t read_some(uint8_t *buf, size_t len) { return ::read(fd_, buf, len); }

    void close_dev() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }

  private:
    int fd_ = -1;
};

// Latest processed tactile frame, shared serial thread -> publish loop.
struct TactileSlot {
    std::mutex m;
    std::vector<float> data;   // rows*cols, row-major
    timespec stamp{};          // CLOCK_REALTIME at frame parse completion
    uint32_t seq = 0;          // sensor frame counter (post-calibration)
    bool have = false;
};

// Parses the Arduino binary protocol and applies calibration/normalization,
// mirroring the current LeRobot receiver.
class TactileParser {
  public:
    TactileParser(const Options &o) : o_(o), denom_(o.rows, 0.0f) {}

    bool calibrated() const { return calibrated_; }
    uint32_t frames_seen() const { return seq_; }

    // Feed raw serial bytes; on each completed sensor frame updates the slot.
    void feed(const uint8_t *buf, size_t n, TactileSlot &slot) {
        static constexpr uint8_t header[] = {0xAA, 0x55};
        bytes_.insert(bytes_.end(), buf, buf + n);
        const size_t frame_bytes = 2 + static_cast<size_t>(o_.rows) * (o_.cols + 1) * 2;

        while (true) {
            auto h = std::search(bytes_.begin(), bytes_.end(), header, header + 2);
            if (h == bytes_.end()) {
                bool keep_aa = !bytes_.empty() && bytes_.back() == 0xAA;
                bytes_.clear();
                if (keep_aa) bytes_.push_back(0xAA);
                return;
            }
            if (h != bytes_.begin()) bytes_.erase(bytes_.begin(), h);
            if (bytes_.size() < frame_bytes) return;
            if (parse_frame(bytes_.data() + 2)) {
                complete_frame(slot);
                bytes_.erase(bytes_.begin(), bytes_.begin() + frame_bytes);
            } else {
                bytes_.erase(bytes_.begin(), bytes_.begin() + 2);
            }
        }
    }

  private:
    static uint16_t read_u16_le(const uint8_t *p) {
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    }

    bool parse_frame(const uint8_t *p) {
        std::vector<std::vector<float>> rows(o_.rows, std::vector<float>(o_.cols));
        std::vector<uint16_t> all_high_sum(static_cast<size_t>(o_.rows));
        for (int r = 0; r < o_.rows; ++r) {
            for (int c = 0; c < o_.cols; ++c) {
                const uint16_t value = read_u16_le(p);
                p += 2;
                if (value > 1023) return false;
                rows[r][c] = static_cast<float>(value);
            }
            const uint16_t sum = read_u16_le(p);
            p += 2;
            if (sum > 1023 * 16) return false;
            all_high_sum[static_cast<size_t>(r)] = sum;
        }

        for (int r = 0; r < o_.rows; ++r) {
            float current = std::max(1023.0f - all_high_sum[r] / 16.0f, 2.0f);
            denom_[r] = have_denom_ ? 0.3f * current + 0.7f * denom_[r] : current;
            for (float &value : rows[r]) value /= denom_[r];
        }
        have_denom_ = true;
        rows_ = std::move(rows);
        return true;
    }

    void complete_frame(TactileSlot &slot) {
        const size_t px = static_cast<size_t>(o_.rows) * o_.cols;
        std::vector<float> raw(px);
        for (int r = 0; r < o_.rows; ++r)
            std::copy(rows_[r].begin(), rows_[r].end(), raw.begin() + static_cast<size_t>(r) * o_.cols);

        if (!calibrated_) {
            calib_.push_back(std::move(raw));
            if (static_cast<int>(calib_.size()) >= o_.calib_frames) {
                median_.resize(px);
                std::vector<float> col(calib_.size());
                for (size_t i = 0; i < px; ++i) {
                    for (size_t f = 0; f < calib_.size(); ++f) col[f] = calib_[f][i];
                    size_t mid = col.size() / 2;
                    std::nth_element(col.begin(), col.begin() + mid, col.end());
                    float m = col[mid];
                    if (col.size() % 2 == 0) {  // numpy median averages the middle pair
                        float lo = *std::max_element(col.begin(), col.begin() + mid);
                        m = (lo + m) / 2.0f;
                    }
                    median_[i] = m;
                }
                calib_.clear();
                calibrated_ = true;
                std::printf("[parser] calibration complete (%d-frame median)\n", o_.calib_frames);
                std::fflush(stdout);
            }
            return;
        }

        for (size_t i = 0; i < px; ++i) {
            float v = (raw[i] - median_[i] - static_cast<float>(o_.threshold)) /
                      static_cast<float>(o_.noise_scale);
            raw[i] = std::min(std::max(v, 0.0f), 1.0f);
        }

        timespec ts{};
        clock_gettime(CLOCK_REALTIME, &ts);
        {
            std::lock_guard<std::mutex> lk(slot.m);
            slot.data  = std::move(raw);
            slot.stamp = ts;
            slot.seq   = ++seq_;
            slot.have  = true;
        }
    }

    const Options &o_;
    std::vector<uint8_t> bytes_;
    std::vector<float> denom_;
    bool have_denom_ = false;
    std::vector<std::vector<float>> rows_;
    std::vector<std::vector<float>> calib_;
    std::vector<float> median_;
    bool calibrated_ = false;
    uint32_t seq_    = 0;
};

void serial_loop(const Options &o, TactileSlot &slot) {
    while (g_running) {
        SerialPort port;
        std::string err;
        if (!port.open_dev(o.device, o.baud, err)) {
            std::fprintf(stderr, "[%s] %s; retrying in 3s\n", o.worker.c_str(), err.c_str());
            for (int i = 0; i < 30 && g_running; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }
        std::printf("[%s] reading %s @ %d baud, collecting %d calibration frames...\n",
                    o.worker.c_str(), o.device.c_str(), o.baud, o.calib_frames);
        std::fflush(stdout);

        // Fresh parser per (re)connect: a re-plugged sensor needs a new baseline.
        TactileParser parser(o);
        {
            std::lock_guard<std::mutex> lk(slot.m);
            slot.have = false;
        }

        uint8_t buf[4096];
        while (g_running) {
            ssize_t n = port.read_some(buf, sizeof(buf));
            if (n > 0) { parser.feed(buf, static_cast<size_t>(n), slot); continue; }
            if (n < 0 && errno != EINTR && errno != EAGAIN) {
                std::fprintf(stderr, "[%s] serial read: %s; reopening\n", o.worker.c_str(), std::strerror(errno));
                break;
            }
            // n == 0: VTIME timeout, just poll again
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    auto opts = parse_args(argc, argv);
    if (!opts) return 2;
    const Options &o = *opts;

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    if (const char *uri = std::getenv("CYCLONEDDS_URI"))
        std::printf("[%s] using CYCLONEDDS_URI: %s\n", o.worker.c_str(), uri);

    auto *factory = igris_c_sdk::ChannelFactory::Instance();
    factory->Init(o.domain, o.ns);
    std::printf("[%s] domain %d namespace=\"%s\" topic: %s -> %s (%dx%d 32FC1, rate=%s)\n",
                o.worker.c_str(), o.domain, o.ns.c_str(), o.topic.c_str(), factory->resolve(o.topic).c_str(),
                o.cols, o.rows, o.rate > 0 ? (std::to_string(o.rate) + "Hz fixed").c_str() : "per-frame");
    std::fflush(stdout);

    igris_c_sdk::QosProfile qos;
    qos.reliability = o.reliable ? igris_c_sdk::QosProfile::Reliability::Reliable : igris_c_sdk::QosProfile::Reliability::BestEffort;
    qos.durability  = igris_c_sdk::QosProfile::Durability::Volatile;
    qos.history     = igris_c_sdk::QosProfile::History::KeepLast;
    qos.depth       = 5;

    igris_c_sdk::Publisher<ImageFrame> pub(o.topic, qos);
    if (!pub.init()) {
        std::fprintf(stderr, "[%s] failed to init publisher on %s\n", o.worker.c_str(), o.topic.c_str());
        factory->Release();
        return 1;
    }

    TactileSlot slot;
    std::thread reader(serial_loop, std::cref(o), std::ref(slot));

    ImageFrame f;
    f.height(static_cast<uint32_t>(o.rows));
    f.width(static_cast<uint32_t>(o.cols));
    f.encoding("32FC1");
    f.is_bigendian(false);
    f.step(static_cast<uint32_t>(o.cols) * 4u);
    {
        std::array<char, 256> id{};
        std::snprintf(id.data(), id.size(), "%s", o.worker.c_str());
        f.header().frame_id(id);
    }

    const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(o.rate > 0 ? 1.0 / o.rate : 0.002));
    auto next_tick = std::chrono::steady_clock::now();

    uint64_t pubs = 0, sensor_frames = 0;
    uint32_t last_seq = 0;
    auto stat_t0 = std::chrono::steady_clock::now();

    std::vector<float> data;
    while (g_running) {
        next_tick += period;
        std::this_thread::sleep_until(next_tick);
        if (std::chrono::steady_clock::now() > next_tick + std::chrono::seconds(1))
            next_tick = std::chrono::steady_clock::now();  // don't replay a stall as a burst

        timespec stamp{};
        uint32_t seq = 0;
        bool have = false;
        {
            std::lock_guard<std::mutex> lk(slot.m);
            if (slot.have) {
                data  = slot.data;
                stamp = slot.stamp;
                seq   = slot.seq;
                have  = true;
            }
        }
        if (!have) continue;                       // calibration still running / sensor down
        if (o.rate <= 0 && seq == last_seq) continue;  // per-frame mode: only new frames

        if (seq != last_seq) {
            sensor_frames += (last_seq == 0) ? 1 : (seq - last_seq);
            last_seq = seq;
        }

        f.header().seq(seq);
        f.header().sec(static_cast<uint32_t>(stamp.tv_sec));
        f.header().nanosec(static_cast<uint32_t>(stamp.tv_nsec));
        auto &payload = f.image_data();
        payload.resize(data.size() * sizeof(float));
        std::memcpy(payload.data(), data.data(), payload.size());
        if (pub.write(f)) ++pubs;

        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - stat_t0).count();
        if (dt >= 2.0) {
            // max of the current frame: pressing the sensor makes it jump to ~1.0,
            // which identifies physical left/right in the journal without extra tools
            float maxv = *std::max_element(data.begin(), data.end());
            std::printf("[stats] %s pub=%.1fHz sensor=%.1ffps seq=%u max=%.2f\n", o.worker.c_str(), pubs / dt, sensor_frames / dt, seq, maxv);
            std::fflush(stdout);
            pubs = sensor_frames = 0;
            stat_t0 = now;
        }
    }

    reader.join();
    pub.stop();
    factory->Release();
    std::printf("[%s] stopped\n", o.worker.c_str());
    return 0;
}

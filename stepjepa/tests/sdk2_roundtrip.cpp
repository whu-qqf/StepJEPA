// Offline IDL format test only. No DDS participant, no motor enable, no CRC.
// stdin: one 29-joint frame at a time, q, bias, kp, kd in SDK slot order.
#include <unitree/idl/hg/LowCmd_.hpp>
#include <org/eclipse/cyclonedds/core/cdr/basic_cdr_ser.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

int main() {
    namespace cdr = org::eclipse::cyclonedds::core::cdr;
    using Message = unitree_hg::msg::dds_::LowCmd_;
    std::array<unsigned char, 4096> buffer{};
    size_t frames = 0;
    double max_error[4]{};
    while (std::cin >> std::ws && !std::cin.eof()) {
        Message source{}, decoded{};
        static_assert(std::tuple_size_v<std::decay_t<decltype(source.motor_cmd())>> == 35);
        for (size_t j = 0; j < 29; ++j) {
            double x[4];
            for (size_t k = 0; k < 4; ++k) {
                if (!(std::cin >> x[k]) || !std::isfinite(static_cast<float>(x[k]))) return 2;
                max_error[k] = std::max(max_error[k], std::abs(x[k] - static_cast<float>(x[k])));
            }
            auto& slot = source.motor_cmd()[j];
            slot.q(x[0]);
            slot.tau(x[1]);
            slot.kp(x[2]);
            slot.kd(x[3]);
        }
        cdr::basic_cdr_stream writer, reader;
        writer.set_buffer(buffer.data(), buffer.size());
        if (!cdr::write(writer, source, false)) return 3;
        reader.set_buffer(buffer.data(), writer.position());
        if (!cdr::read(reader, decoded, false) || reader.position() != writer.position()
            || decoded != source) return 4;
        ++frames;
    }
    if (!frames || !std::cin.eof()) return 5;
    std::cout << "{\"frames\":" << frames << ",\"max_abs_float32_error_q_bias_kp_kd\":["
              << max_error[0] << "," << max_error[1] << "," << max_error[2] << ","
              << max_error[3] << "]}\n";
}

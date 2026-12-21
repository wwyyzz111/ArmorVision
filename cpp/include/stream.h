#pragma once
// ============================================================================
//  stream.h —— HTTP MJPEG 推流 (对应 Python stream_server.py)
//
//  用法:
//      StreamServer s;
//      if (s.start(8080)) ...
//      s.publish(frame);      // 主循环每帧调用, 非阻塞
//
//  接口:
//      GET /         -> 简单网页 (<img src=/stream>)
//      GET /stream   -> multipart/x-mixed-replace 连续 JPEG
// ============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <opencv2/core.hpp>
#include <string>
#include <thread>
#include <vector>

namespace armor {

class StreamServer {
public:
    StreamServer() = default;
    ~StreamServer();

    // 启动 HTTP 服务器(后台线程), 成功返回 true
    bool start(int port, int max_width = 640, int quality = 60);

    // 提交一帧(BGR)。非阻塞: 只是拷贝引用并唤醒编码线程。
    void publish(const cv::Mat& bgr);

    // 停止服务(关闭监听、结束线程)
    void close();

    bool running() const { return running_.load(); }

private:
    void accept_loop();
    void encode_loop();
    void serve_client(int fd);
    std::vector<uchar> encode(const cv::Mat& bgr);

    int listen_fd_ = -1;
    int port_ = 0;
    int max_width_ = 640;
    int quality_ = 60;

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::atomic<int> client_count_{0};   // 在线观看客户端数(0=不编码, 省 CPU)

    std::thread accept_thread_;
    std::thread encode_thread_;

    // publish -> encode
    std::mutex mtx_;
    std::condition_variable cv_;
    cv::Mat pending_;
    bool has_pending_ = false;

    // encode -> clients
    std::mutex frame_mtx_;
    std::condition_variable frame_cv_;
    std::vector<uchar> jpeg_;
    uint64_t frame_seq_ = 0;
};

}  // namespace armor

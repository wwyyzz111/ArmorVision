// ============================================================================
//  stream.cpp —— HTTP MJPEG 推流实现 (对应 Python stream_server.py)
// ============================================================================

#include "stream.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace armor {

namespace {

const char* kIndexHtml =
    "<!doctype html><html><head><meta charset='utf-8'>"
    "<title>ArmorVision C++ Stream</title></head>"
    "<body style='margin:0;background:#111;'>"
    "<div style='display:flex;justify-content:center'>"
    "<img src='/stream' style='max-width:100%;height:auto'>"
    "</div></body></html>";

bool send_all(int fd, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    while (len > 0) {
        ssize_t w = ::send(fd, p, len, MSG_NOSIGNAL);
        if (w <= 0) return false;
        p += w;
        len -= static_cast<size_t>(w);
    }
    return true;
}

}  // namespace

StreamServer::~StreamServer() { close(); }

bool StreamServer::start(int port, int max_width, int quality) {
    if (running_.load()) return true;

    port_ = port;
    max_width_ = max_width;
    quality_ = quality;

    std::signal(SIGPIPE, SIG_IGN);

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) return false;

    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(port));

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 8) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    stop_ = false;
    running_ = true;
    accept_thread_ = std::thread(&StreamServer::accept_loop, this);
    encode_thread_ = std::thread(&StreamServer::encode_loop, this);
    return true;
}

void StreamServer::publish(const cv::Mat& bgr) {
    if (!running_.load() || bgr.empty()) return;
    // 没有客户端在线时直接丢弃: 编码线程逐帧 resize + JPEG 在 ARM 上很贵,
    // 没人看的时候这些计算全是白烧 CPU(真机 80fps 调优关键点)。
    if (client_count_.load() <= 0) return;
    // 零拷贝: 只拷贝 Mat 头(引用计数 +1), 像素数据由 cv::Mat 共享(引用计数保活);
    // 编码线程只读不写, 主线程下一帧不会原地改上一帧像素, 安全。
    {
        std::lock_guard<std::mutex> lk(mtx_);
        pending_ = bgr;          // 浅拷贝, 覆盖上一帧未编码的旧图(最新帧优先)
        has_pending_ = true;
    }
    cv_.notify_one();
}

void StreamServer::close() {
    if (!running_.exchange(false)) return;
    stop_ = true;
    cv_.notify_all();
    frame_cv_.notify_all();

    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    if (encode_thread_.joinable()) encode_thread_.join();
}

void StreamServer::accept_loop() {
    while (!stop_.load()) {
        sockaddr_in cli{};
        socklen_t len = sizeof(cli);
        int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &len);
        if (fd < 0) {
            if (stop_.load()) break;
            continue;
        }
        client_count_.fetch_add(1);
        std::thread(&StreamServer::serve_client, this, fd).detach();
    }
}

void StreamServer::encode_loop() {
    while (!stop_.load()) {
        cv::Mat img;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this] { return stop_.load() || has_pending_; });
            if (stop_.load()) break;
            img = pending_;
            pending_.release();
            has_pending_ = false;
        }
        if (client_count_.load() <= 0) continue;   // 最后一刻没客户端了, 跳过 JPEG(省 CPU)
        std::vector<uchar> jpg = encode(img);
        {
            static std::atomic<int> dbg{0};
            const int dc = ++dbg;
            if (dc <= 3 || dc % 60 == 0)
                std::fprintf(stderr, "\n[stream-dbg] encode #%d size=%zu\n", dc, jpg.size());
        }
        if (!jpg.empty()) {
            {
                std::lock_guard<std::mutex> lk(frame_mtx_);
                jpeg_ = std::move(jpg);
                frame_seq_++;
            }
            frame_cv_.notify_all();
        }
    }
}

std::vector<uchar> StreamServer::encode(const cv::Mat& bgr) {
    cv::Mat resized;
    const cv::Mat* src = &bgr;
    if (max_width_ > 0 && bgr.cols > max_width_) {
        // 缩小到 max_width 再做 JPEG 编码(CPU 上缩小用 INTER_LINEAR 足够快, 原 INTER_AREA 在缩小倍数大时较慢)
        double scale = static_cast<double>(max_width_) / bgr.cols;
        cv::resize(bgr, resized, cv::Size(), scale, scale, cv::INTER_LINEAR);
        src = &resized;
    }
    std::vector<uchar> buf;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, quality_};
    cv::imencode(".jpg", *src, buf, params);
    return buf;
}

void StreamServer::serve_client(int fd) {
    char req[2048];
    ssize_t n = ::recv(fd, req, sizeof(req) - 1, 0);
    if (n <= 0) {
        client_count_.fetch_sub(1);
        ::close(fd);
        return;
    }
    req[n] = '\0';

    const bool is_stream = (std::strstr(req, "/stream") != nullptr);

    if (!is_stream) {
        std::string body(kIndexHtml);
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n";
        send_all(fd, hdr.data(), hdr.size());
        send_all(fd, body.data(), body.size());
        client_count_.fetch_sub(1);
        ::close(fd);
        return;
    }

    static const char* kStreamHdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n";
    if (!send_all(fd, kStreamHdr, std::strlen(kStreamHdr))) {
        client_count_.fetch_sub(1);
        ::close(fd);
        return;
    }

    uint64_t last_seq = 0;
    while (!stop_.load()) {
        std::vector<uchar> jpg;
        {
            std::unique_lock<std::mutex> lk(frame_mtx_);
            frame_cv_.wait_for(lk, std::chrono::milliseconds(200),
                               [this, last_seq] {
                                   return stop_.load() || frame_seq_ != last_seq;
                               });
            if (stop_.load()) break;
            if (frame_seq_ == last_seq) continue;
            last_seq = frame_seq_;
            jpg = jpeg_;
        }
        if (jpg.empty()) continue;

        char part[160];
        int m = std::snprintf(
            part, sizeof(part),
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
            jpg.size());
        if (!send_all(fd, part, static_cast<size_t>(m)) ||
            !send_all(fd, jpg.data(), jpg.size()) ||
            !send_all(fd, "\r\n", 2)) {
            break;
        }
    }
    client_count_.fetch_sub(1);
    ::close(fd);
}

}  // namespace armor

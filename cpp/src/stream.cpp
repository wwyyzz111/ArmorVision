// ============================================================================
//  stream.cpp —— HTTP MJPEG 推流实现 (对应 Python stream_server.py)
// ============================================================================

#include "stream.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sched.h>
#include <sys/resource.h>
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
    {
        std::lock_guard<std::mutex> lk(mtx_);
        pending_ = bgr;          // 浅拷贝, 覆盖上一帧未编码的旧图(最新帧优先)
        has_pending_ = true;
        pending_hud_ = HudSnapshot{};   // 无 HUD
    }
    cv_.notify_one();
}

void StreamServer::publish(const cv::Mat& bgr, const HudSnapshot& hud) {
    if (!running_.load() || bgr.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        pending_ = bgr;
        has_pending_ = true;
        pending_hud_ = hud;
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
    // 编码线程是"可选后台活": 1440 原图 JPEG 每帧 ~16ms, 和检测主循环抢 6 个核
    // 会把主循环从 85fps 拖到 ~50fps(refine 3.4 -> 9.6ms)。这里降优先级(nice 19),
    // Linux CFS 下主循环/线程池的空闲核优先给它们, 编码只吃富余算力。
    ::setpriority(PRIO_PROCESS, 0, 19);
    // 再绑定到最后一个核: 主循环+线程池(6 线程)优先在 0..N-2 上跑, 编码只吃第 N-1 核,
    // 彻底不抢 refine/PnP 的 CPU(否则 1440 推流下主循环只能 50fps 出头)。
    {
        const int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu > 1) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(ncpu - 1, &set);
            ::sched_setaffinity(0, sizeof(set), &set);
        }
    }
    // 不再用 SCHED_IDLE: 实测它会让推流跌到 46fps(编码线程几乎被饿死)。
    // nice 19 + 绑最后一个核 + 主循环线程池留 1 核(见 main.cpp) 是折中:
    //   1.9GHz 下 640 推流 主循环 83fps / 推流 83fps;
    //   1440 原图推流 主循环 80fps / 推流 75fps(未优化前 48fps 主循环)。
    while (!stop_.load()) {
        cv::Mat img;
        HudSnapshot hud;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this] { return stop_.load() || has_pending_; });
            if (stop_.load()) break;
            img = pending_;
            pending_.release();
            has_pending_ = false;
            hud = pending_hud_;
        }
        std::vector<uchar> jpg = encode(img, &hud);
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

// 在缩放后的图上画 HUD(编码线程里做, 不占主线程时间)。
// snap 里的坐标是原图坐标, 这里统一乘 s 换算到缩放图。
static void draw_refine_debug(cv::Mat& img, const HudSnapshot& snap) {
    if (snap.refine_debug.empty()) return;
    const int rows = std::min((int)snap.refine_debug.size(), 3);
    const int cols = 5;
    const int tile = std::max(48, std::min(64, img.cols / 10));
    const int label_h = 14;
    const int gap = 4;
    const int panel_w = cols * tile + (cols - 1) * gap + 2 * gap;
    const int panel_h = rows * (tile + label_h) + (rows - 1) * gap + 2 * gap;
    int x0 = 8;
    int y0 = img.rows - panel_h - 8;
    if (y0 < 0) y0 = 0;
    cv::rectangle(img, cv::Rect(x0, y0, panel_w, panel_h), cv::Scalar(0, 0, 0), -1);
    for (int r = 0; r < rows; ++r) {
        const auto& rd = snap.refine_debug[r];
        for (int c = 0; c < cols; ++c) {
            if (c >= (int)rd.candidates.size()) continue;
            const auto& d = rd.candidates[c];
            const int tx = x0 + gap + c * (tile + gap);
            const int ty = y0 + gap + r * (tile + label_h + gap) + label_h;
            int w = tile, h = tile, ox = tx, oy = ty;
            if (!d.binary.empty()) {
                const double sc = std::min((double)tile / d.binary.cols,
                                           (double)tile / d.binary.rows);
                w = std::max(1, (int)std::lround(d.binary.cols * sc));
                h = std::max(1, (int)std::lround(d.binary.rows * sc));
                cv::Mat small, bgr;
                cv::resize(d.binary, small, cv::Size(w, h), 0, 0, cv::INTER_NEAREST);
                cv::cvtColor(small, bgr, cv::COLOR_GRAY2BGR);
                ox = tx + (tile - w) / 2;
                oy = ty + (tile - h) / 2;
                bgr.copyTo(img(cv::Rect(ox, oy, w, h)));
                if (d.selected && d.has_quad) {
                    cv::Point qp[4];
                    for (int k = 0; k < 4; ++k) {
                        qp[k] = cv::Point(
                            ox + (int)std::lround(d.quad[k].x * (double)w / d.binary.cols),
                            oy + (int)std::lround(d.quad[k].y * (double)h / d.binary.rows));
                    }
                    const cv::Point* qpp[1] = {qp};
                    int npt[1] = {4};
                    cv::polylines(img, qpp, npt, 1, true, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
                }
            }
            cv::rectangle(img, cv::Rect(ox - 1, oy - 1, w + 2, h + 2),
                          d.selected ? cv::Scalar(0, 255, 255) : cv::Scalar(80, 80, 80), 1);
            cv::putText(img, d.label, cv::Point(tx, ty - 3),
                        cv::FONT_HERSHEY_SIMPLEX, 0.28,
                        d.selected ? cv::Scalar(0, 255, 255) : cv::Scalar(220, 220, 220),
                        1, cv::LINE_8);
        }
    }
}

static void draw_hud_on(cv::Mat& img, const HudSnapshot& snap, double s) {
    for (const auto& bx : snap.boxes) {
        cv::Point p0((int)(bx.box[0] * s), (int)(bx.box[1] * s));
        cv::Point p1((int)(bx.box[2] * s), (int)(bx.box[3] * s));
        cv::rectangle(img, p0, p1, cv::Scalar(255, 128, 0), 1, cv::LINE_8);
        for (int k = 0; k < 4; ++k) {
            cv::Point pt((int)(bx.kp[k].x * s), (int)(bx.kp[k].y * s));
            cv::circle(img, pt, 2, cv::Scalar(0, 0, 255), -1, cv::LINE_8);
            char num[8];
            std::snprintf(num, sizeof(num), "%d", k);
            cv::putText(img, num, cv::Point(pt.x + 3, pt.y - 3),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5 * 0.444 / s, cv::Scalar(0, 0, 255), 1, cv::LINE_8);
        }
        cv::Point quad[4];
        for (int k = 0; k < 4; ++k)
            quad[k] = cv::Point((int)(bx.quad[k].x * s), (int)(bx.quad[k].y * s));
        const cv::Point* qp[1] = {quad};
        int npt[1] = {4};
        cv::polylines(img, qp, npt, 1, true,
                      bx.quad_ok ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 255, 255),
                      bx.quad_ok ? 2 : 1, cv::LINE_8);
    }
    for (const auto& d : snap.dots) {
        cv::circle(img, cv::Point((int)(d.x * s), (int)(d.y * s)),
                   4, cv::Scalar(255, 140, 205), -1, cv::LINE_8);
    }
    for (const auto& pl : snap.plates) {
        cv::Point q[4];
        for (int k = 0; k < 4; ++k)
            q[k] = cv::Point((int)(pl.quad[k].x * s), (int)(pl.quad[k].y * s));
        const cv::Point* qp[1] = {q};
        int npt[1] = {4};
        // 当前瞄准板(matched)画黄色加粗, 其余板画粉色
        cv::Scalar c = pl.is_matched ? cv::Scalar(0, 255, 255) : cv::Scalar(255, 140, 205);
        int thick = pl.is_matched ? 3 : 2;
        cv::polylines(img, qp, npt, 1, true, c, thick, cv::LINE_AA);
    }
    // 字号/行距按缩放系数反比: 640 图上 0.62, 1440 原图上 ~1.4, 视觉占比一致
    const double fsz = 0.62 * (0.444444 / s);   // s=0.444(640) -> 0.62 ; s=1(1440) -> 1.40
    int ybase = (int)(22 * 0.444444 / s);
    for (const auto& ln : snap.lines) {
        cv::putText(img, ln, cv::Point((int)(8 * 0.444444 / s), ybase), cv::FONT_HERSHEY_SIMPLEX, fsz,
                    cv::Scalar(0, 0, 0), (int)std::max(1.0, 3 * 0.444444 / s), cv::LINE_8);
        cv::putText(img, ln, cv::Point((int)(8 * 0.444444 / s), ybase), cv::FONT_HERSHEY_SIMPLEX, fsz,
                    cv::Scalar(255, 255, 255), (int)std::max(1.0, 1 * 0.444444 / s), cv::LINE_8);
        ybase += (int)(25 * 0.444444 / s);
    }
    draw_refine_debug(img, snap);
}

std::vector<uchar> StreamServer::encode(const cv::Mat& bgr, const HudSnapshot* hud) {
    cv::Mat resized;
    const cv::Mat* src = &bgr;
    double s = 1.0;
    if (max_width_ > 0 && bgr.cols > max_width_) {
        // 缩小到 max_width 再做 JPEG 编码(CPU 上缩小用 INTER_LINEAR 足够快, 原 INTER_AREA 在缩小倍数大时较慢)
        s = static_cast<double>(max_width_) / bgr.cols;
        cv::resize(bgr, resized, cv::Size(), s, s, cv::INTER_LINEAR);
        src = &resized;
    }
    if (hud && hud->enabled && !src->empty()) {
        // 在缩放图上画 HUD(1440->640 后画, 字更清晰, 且完全不占主线程时间)
        if (src == &bgr) { bgr.copyTo(resized); src = &resized; }
        draw_hud_on(resized, *hud, s);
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

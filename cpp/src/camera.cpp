// ============================================================================
//  camera.cpp —— 相机取流实现
//  对应 Python HikCamera.py (海康 MV-CS016-10UC)
//
//  两套实现：
//    HAVE_MVS_SDK 定义时 -> 海康 MVS C++ SDK (MvCameraControl.h)
//    否则              -> OpenCV VideoCapture 兜底
//  通过 CMake 的 HAVE_MVS_SDK 选项切换，见 CMakeLists.txt。
// ============================================================================

#include "camera.h"
#include "serial.h"

#include <opencv2/videoio.hpp>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef HAVE_MVS_SDK
#include "MvCameraControl.h"
#endif

namespace armor {

struct HikCamera::Impl {
#ifdef HAVE_MVS_SDK
    void* cam = nullptr;             // MvCamera 句柄(void*)
    bool handle_created = false;
    bool device_opened = false;
    bool grabbing = false;
    unsigned int payload_size = 0;
    std::vector<unsigned char> raw_buf;
    std::vector<unsigned char> bgr_buf;
    size_t bgr_size = 0;
    MV_FRAME_OUT_INFO_EX frame_info;
    MV_CC_PIXEL_CONVERT_PARAM convert;
#endif
    cv::VideoCapture cap;            // 兜底: OpenCV
    bool use_mvs = false;
};

HikCamera::HikCamera(const CameraParams& p) : params_(p) {
    impl_ = new Impl();
}

HikCamera::~HikCamera() {
    close();
    delete impl_;
    impl_ = nullptr;
}

#ifdef HAVE_MVS_SDK

// ———— 海康 MVS SDK 实现 ————
bool HikCamera::open() {
    std::lock_guard<std::mutex> lock(io_lock_);
    if (impl_->cam) return true;

    // 1. 枚举 USB + GigE 设备
    MV_CC_DEVICE_INFO_LIST device_list;
    memset(&device_list, 0, sizeof(device_list));
    int ret = MV_CC_EnumDevices(MV_USB_DEVICE | MV_GIGE_DEVICE, &device_list);
    if (ret != 0) {
        std::fprintf(stderr, "[camera] MVS 枚举设备失败: 0x%08x\n", ret);
        return false;
    }
    if (device_list.nDeviceNum <= 0) {
        std::fprintf(stderr, "[camera] MVS 没有枚举到 USB/GigE 相机\n");
        return false;
    }
    MV_CC_DEVICE_INFO* dev_info = device_list.pDeviceInfo[0];

    // 2. 创建句柄并打开
    ret = MV_CC_CreateHandle(&impl_->cam, dev_info);
    if (ret != 0) {
        std::fprintf(stderr, "[camera] MVS 创建句柄失败: 0x%08x\n", ret);
        impl_->cam = nullptr;
        return false;
    }
    impl_->handle_created = true;

    ret = MV_CC_OpenDevice(impl_->cam, MV_ACCESS_Control, 0);
    if (ret != 0) {
        std::fprintf(stderr, "[camera] MVS 打开相机失败: 0x%08x\n", ret);
        MV_CC_DestroyHandle(impl_->cam);
        impl_->cam = nullptr;
        impl_->handle_created = false;
        return false;
    }
    impl_->device_opened = true;

    // 3. 连续采集 + 手动曝光/增益
    MV_CC_SetEnumValue(impl_->cam, "TriggerMode", 0);
    MV_CC_SetEnumValue(impl_->cam, "ExposureAuto", 0);
    MV_CC_SetEnumValue(impl_->cam, "GainAuto", 0);
    MV_CC_SetFloatValue(impl_->cam, "ExposureTime", static_cast<float>(params_.exposure_us));
    MV_CC_SetFloatValue(impl_->cam, "Gain", static_cast<float>(params_.gain_db));

    // Gamma(部分固件需先开 GammaEnable)
    MV_CC_SetBoolValue(impl_->cam, "GammaEnable", true);
    MV_CC_SetFloatValue(impl_->cam, "Gamma", static_cast<float>(params_.gamma));

    // 手动白平衡: 关掉自动, 直接设 R/G/B 增益
    // BalanceRatio 是整数(绿色基准 1024, 上限 16376)
    // 以下为室内灯光下相机当前的一组值, 偏色就调这三个数
    {
        const int wb_ratio[3] = {2050, 924, 2650};   // Red, Green, Blue
        MV_CC_SetEnumValue(impl_->cam, "BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_OFF);
        for (int sel = 0; sel < 3; ++sel) {
            MV_CC_SetEnumValue(impl_->cam, "BalanceRatioSelector", sel);
            MV_CC_SetIntValue(impl_->cam, "BalanceRatio", wb_ratio[sel]);
        }
    }

    // 4. 分辨率 -> 像素格式 -> 帧率(顺序敏感: 分辨率影响 PayloadSize)
    MV_CC_SetIntValue(impl_->cam, "Width", params_.width);
    MV_CC_SetIntValue(impl_->cam, "Height", params_.height);
    MV_CC_SetEnumValue(impl_->cam, "PixelFormat", PixelType_Gvsp_BayerRG8);
    // 帧率上限: 用 target_fps 限速(不限速会 USB 溢出 -> endpoint halt/reset)
    MV_CC_SetBoolValue(impl_->cam, "AcquisitionFrameRateEnable", true);
    MV_CC_SetFloatValue(impl_->cam, "AcquisitionFrameRate", static_cast<float>(params_.target_fps));

    // 5. PayloadSize(一帧原始图像最大字节数)
    MVCC_INTVALUE_EX payload;
    memset(&payload, 0, sizeof(payload));
    MV_CC_GetIntValueEx(impl_->cam, "PayloadSize", &payload);
    impl_->payload_size = payload.nCurValue;

    impl_->raw_buf.resize(impl_->payload_size);
    impl_->bgr_size = static_cast<size_t>(params_.width) * params_.height * 3;
    impl_->bgr_buf.resize(impl_->bgr_size);
    memset(&impl_->frame_info, 0, sizeof(impl_->frame_info));
    memset(&impl_->convert, 0, sizeof(impl_->convert));

    // 6. 启动取流
    ret = MV_CC_StartGrabbing(impl_->cam);
    if (ret != 0) {
        std::fprintf(stderr, "[camera] MVS 启动取流失败: 0x%08x\n", ret);
        MV_CC_CloseDevice(impl_->cam);
        MV_CC_DestroyHandle(impl_->cam);
        impl_->cam = nullptr;
        impl_->device_opened = false;
        impl_->handle_created = false;
        return false;
    }
    impl_->grabbing = true;
    impl_->use_mvs = true;
    opened_ = true;

    std::fprintf(stderr, "[camera] 海康 MVS 已打开 %dx%d @ %d fps, payload=%u\n",
                 params_.width, params_.height, params_.target_fps, impl_->payload_size);
    return true;
}

bool HikCamera::read(cv::Mat& frame, double& timestamp) {
    std::lock_guard<std::mutex> lock(io_lock_);
    if (!impl_->cam || !impl_->grabbing || impl_->payload_size <= 0)
        return false;

    memset(&impl_->frame_info, 0, sizeof(impl_->frame_info));

    int ret = MV_CC_GetOneFrameTimeout(
        impl_->cam, impl_->raw_buf.data(), impl_->payload_size,
        &impl_->frame_info, params_.grab_timeout_ms);
    if (ret != 0) return false;

    timestamp = monotonic_seconds();

    int w = static_cast<int>(impl_->frame_info.nWidth);
    int h = static_cast<int>(impl_->frame_info.nHeight);

    unsigned char* image_buffer;
    if (impl_->frame_info.enPixelType == PixelType_Gvsp_BGR8_Packed) {
        image_buffer = impl_->raw_buf.data();
    } else {
        memset(&impl_->convert, 0, sizeof(impl_->convert));
        impl_->convert.nWidth = w;
        impl_->convert.nHeight = h;
        impl_->convert.pSrcData = impl_->raw_buf.data();
        impl_->convert.nSrcDataLen = impl_->frame_info.nFrameLen;
        impl_->convert.enSrcPixelType = impl_->frame_info.enPixelType;
        impl_->convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
        impl_->convert.pDstBuffer = impl_->bgr_buf.data();
        impl_->convert.nDstBufferSize = static_cast<unsigned int>(impl_->bgr_size);

        ret = MV_CC_ConvertPixelType(impl_->cam, &impl_->convert);
        if (ret != 0) return false;
        image_buffer = impl_->bgr_buf.data();
    }

    // 零拷贝: 直接包装内部缓冲(下一帧会覆盖, 调用方在本帧处理完前不得保存引用)。
    // 原实现 tmp.copyTo(frame) 每帧额外 memcpy 1440*1080*3 字节。
    frame = cv::Mat(h, w, CV_8UC3, image_buffer);
    return true;
}

void HikCamera::close() {
    std::lock_guard<std::mutex> lock(io_lock_);
    if (impl_->cam) {
        if (impl_->grabbing) {
            MV_CC_StopGrabbing(impl_->cam);
            impl_->grabbing = false;
        }
        if (impl_->device_opened) {
            MV_CC_CloseDevice(impl_->cam);
            impl_->device_opened = false;
        }
        if (impl_->handle_created) {
            MV_CC_DestroyHandle(impl_->cam);
            impl_->handle_created = false;
        }
        impl_->cam = nullptr;
    }
    impl_->payload_size = 0;
    impl_->raw_buf.clear();
    impl_->bgr_buf.clear();
    opened_ = false;
}

#else  // ———— 无 MVS SDK: OpenCV 兜底 ————

bool HikCamera::open() {
    std::lock_guard<std::mutex> lock(io_lock_);
    impl_->cap.open(0, cv::CAP_V4L2);
    if (!impl_->cap.isOpened()) impl_->cap.open(0);
    if (!impl_->cap.isOpened()) {
        std::fprintf(stderr, "[camera] OpenCV 打开相机失败(无 MVS SDK, 请检查设备)\n");
        return false;
    }
    impl_->cap.set(cv::CAP_PROP_FRAME_WIDTH, params_.width);
    impl_->cap.set(cv::CAP_PROP_FRAME_HEIGHT, params_.height);
    impl_->cap.set(cv::CAP_PROP_FPS, params_.target_fps);
    impl_->use_mvs = false;
    opened_ = true;
    std::fprintf(stderr, "[camera] OpenCV 兜底打开 %dx%d @ %d fps (无 MVS SDK)\n",
                 params_.width, params_.height, params_.target_fps);
    return true;
}

bool HikCamera::read(cv::Mat& frame, double& timestamp) {
    std::lock_guard<std::mutex> lock(io_lock_);
    if (!opened_) return false;
    timestamp = monotonic_seconds();
    return impl_->cap.read(frame);
}

void HikCamera::close() {
    std::lock_guard<std::mutex> lock(io_lock_);
    if (opened_) impl_->cap.release();
    opened_ = false;
}

#endif

void HikCamera::report(int sample) {
    (void)sample;
    std::fprintf(stderr, "[camera] 曝光 %.0f us 增益 %.1f dB 目标 %d fps %dx%d gamma %.2f\n",
                 params_.exposure_us, params_.gain_db, params_.target_fps,
                 params_.width, params_.height, params_.gamma);
}

} // namespace armor

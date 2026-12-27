#pragma once
// ============================================================================
//  aim.h —— 瞄准输出 + 开火裁决 + IMU 参考系变换
//  对应 Python main.py 的 aim_from_result / fire_decision / FireArbiter /
//  angle_delta_from_imu_reference / imu_transform_to_ref
// ============================================================================

#include "common.h"
#include "tracker.h"

namespace armor {

// IMU 四元数 -> 相机局部 EKF -> 静止参考 EKF 的刚体变换
// 对应 imu_transform_to_ref()
void imu_transform_to_ref(const std::array<double, 4>& q,
                          const Mat3& R_cam2chip, const Vec3& t_cam2chip,
                          Mat3& rotation, Vec3& translation);

// 从跟踪结果生成瞄准量(含标准差与 trusted)
// 对应 aim_from_result()
Aim aim_from_result(const TrackResult& track, int armor_id = -1);

// 目标 yaw/pitch 增量(相对当前 IMU 姿态)
// 对应 angle_delta_from_imu_reference()
bool angle_delta_from_imu_reference(const TrackResult& track,
                                    const std::array<double, 4>& q,
                                    int armor_id, double& yaw_delta, double& pitch_delta);

// 预测瞄准: 帧龄补偿 + (可选)弹丸飞行时间 + 重力下坠, 输出相对当前 IMU 姿态的 yaw/pitch 增量
//  v0_mps <= 0 时退化为「只补帧龄/处理延迟」的匀速预测
bool angle_delta_from_imu_reference_predict(const TrackResult& track,
                                            const ArmorTracker* tracker,
                                            double v0_mps, double fly_time_override_s,
                                            double latency_s, double gravity_mps2,
                                            const std::array<double, 4>& q,
                                            int armor_id,
                                            double& yaw_delta, double& pitch_delta,
                                            double& fly_time_used);

// 完整瞄准管线(步兵场景):
//   帧龄/处理延迟 + 弹丸飞行时间(迭代) + 重力/空气阻力下坠 → 目标未来命中点
//   → 相对当前 IMU 姿态的 yaw/pitch 增量
// 返回值: 是否得到有效瞄准
// 说明:
//   - 目标位置 = tracker->predict_position(-1, lat + fly) (锚点=本帧观测板, 角速度圆弧外推)
//   - >5m 时用空气阻力模型(drag_k > 0), 否则纯重力
//   - fire 判定用的 aim 量由调用方按需从 TrackResult 生成(见 main.cpp)
bool aim_pipeline(const TrackResult& track, const ArmorTracker& tracker,
                  const std::array<double, 4>& quat,
                  double latency_s, double v0_mps, double gravity_mps2,
                  double drag_k, double target_dt_floor_s,
                  double& yaw_delta, double& pitch_delta,
                  double& fly_time_used, double& range_m,
                  double target_z_offset_m = 0.0,   // 瞄准点额外抬高(米): 实弹落点偏低时手动微调
                  bool aim_comp_enable = false,     // 是否启用按距离查表的实测落点补偿
                  double aim_comp_sign = 1.0,       // 实测数据符号: +1=数据里正=落点偏高(需要压低瞄准)
                  double aim_comp_range_offset_m = 0.0,  // EKF原点到炮口的水平前伸量: 查表距离用 range-此值
                  const AimCompTable* comp_table = nullptr);  // 外部拟合表(aim_comp.json); nullptr=内置曲线
// 兼容旧接口(只补帧龄/处理延迟 + 可选弹道), 内部转调 aim_pipeline
bool angle_delta_from_imu_reference_predict(const TrackResult& track,
                                            const ArmorTracker* tracker,
                                            double v0_mps, double fly_time_override_s,
                                            double latency_s, double gravity_mps2,
                                            const std::array<double, 4>& q,
                                            int armor_id,
                                            double& yaw_delta, double& pitch_delta,
                                            double& fly_time_used);

// 开火裁决器(去抖)
class FireArbiter {
public:
    bool update(bool should_fire);
    void reset();
    bool state() const { return state_; }
private:
    int on_count_ = 0;
    int off_count_ = 0;
    bool state_ = false;
};

// 逐帧判断是否满足开火条件
bool fire_decision(const Aim& aim, double yaw_delta, double pitch_delta);

} // namespace armor

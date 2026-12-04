/**
  ******************************************************************************
  * @file    BMI088.h
  * @brief   BMI088 六轴 SPI 驱动：初始化、轮询采集、故障恢复、静止零偏校准与欧拉角解算。
  *
  * 寄存器时序与初始化序列参考 pms67/LittleBrain-STM32F4-Sensorboard（commit
  * 9897958fa5efa6d005c80723d50bca13625ff116）的 Firmware/Core/{Src,Inc}/Drivers/BMI088.*。
  *
  * 硬件：SPI1（PA5 SCK / PA6 MISO / PA7 MOSI），加速度 CS=PA4（CS1_ACCEL），
  * 陀螺 CS=PB0（CS1_GYRO）。上层先初始化时钟、GPIO、DWT 和 SPI，再注册两个
  * 不同 CS 的 bsp_spi_t。SPI 必须为四线、8 bit、MSB first、模式 0 或 3，
  * SCK 不超过 10 MHz；当前 SPI1 由 CubeMX 配 /8（10.5 MHz），Src/spi.c 的
  * USER CODE 区改 /16 得到 5.25 MHz。驱动不修改总线参数，不写死句柄或引脚；
  * 两个 BSP 对象由上层持有且不可改配。同一总线所有器件的 CS 必须先拉高。
  *
  * 传输：同步阻塞的 HAL_SPI_Transmit/Receive，未使用 DMA、也不使用中断。
  * 一次采样 = 2 次 ID 校验 + 2 次数据读，共 4 笔事务（加速度读写 8 字节、
  * 陀螺 7 字节），单次 update 最坏耗时约 4 * timeout_ms 加 HAL 开销。
  * 两路数据顺序读取，不保证同一采样时刻；缓存时间戳是主机读完的时刻。
  * 加速度配 400 Hz ODR，陀螺取 0x02 档（1000 Hz ODR / 约 116 Hz 滤波带宽）；采集
 * 节拍是 BMI088_PERIOD_US 的 400 Hz：ODR 高于读取率时每拍都有新样本，不会重复读；
 * 反之就会读到重复数据。量程在 init 时选择，运行期不可改。
  *
  * 并发：所有接口仅限同一普通任务/主循环串行调用；禁止 ISR、禁止 1 kHz
  * 控制任务、禁止并发访问同一实例或同一 SPI 总线；is_busy 不是互斥锁。
  * 驱动不创建任务、不发串口、不自动校准（calibration_enable 只置自动请求）。
  *
  * 数据接口分工：read 给物理单位原始值，角速度始终不减零偏；read_calibrated
  * 的角速度减当前有效零偏；read_euler 给度制欧拉角，read_quaternion 给同一姿态的
  * 单位四元数（w 为标量部）；两者未校准也能返回 OK（此时零偏按 0 解算）。“只接受
  * 校准后姿态”的应用须另查 cal.state==DONE 与 bias_valid。所有 read/get 都不采样、
  * 不积分、不推进超时，必须持续 update。
  * rad/s 转 deg/s 乘 57.295779513f，欧拉角已是 deg，不要再转；read_calibrated
  * 的结果里不要再减一次 bias。
  *
  * 时间与生命周期：默认静止 0.5 s 后开始采集，至少 3 s 且至少 300 帧才提交，
  * 两条件同时满足；20 s 总超时从启动校准计时，含等待与重试，不含上层预热。
  * 运动或采样间隔超过 50 ms 会清窗口重等，总超时计时不重置；通信异常立即失败。
  * 零偏只存 RAM，deinit/掉电丢失；重校准失败保留上次有效零偏。校准期间欧拉角
  * 暂停发布，结束后重建参考：yaw 置 0、reference_id 递增，上层不得沿用旧 yaw
  * 目标。yaw 在 [-180,180) 回绕，是相对角，既不是连续圈数也不是磁北。
  * 输出为芯片坐标 XYZ，不旋转安装方向；原始测量不减零偏。DWT 须持续运行且
  * 不能在驱动使用中重置。
  * 调用方：只有 app/app_tasks.c 一个使用方。启动阶段 app_bmi088_init 调用
 * bmi088_init 一次（acc 6 g / gyr 2000 dps），之后 app_task_collect 每拍
 * （400 Hz）依次调用 update → is_online → get_error → read_euler →
 * get_calibration，结果打包进 s_bmi_snapshot 给调试任务。read / read_calibrated
 * / read_quaternion / deinit / start_gyro_calibration 目前没有外部调用者（后者只被
 * update 在首个有效帧之后自动触发一次），它们是留给 app 层的接口，改动前先 grep
 * 确认。
 *
 * 已知坑（接口侧）：
 * 1) 时间量单位统一是 µs（宏名带 _US），只有 timeout_ms / elapsed_ms 是毫秒；
 *    角度出参是"度"，角速度出参是 rad/s，别再互相换算一次。
 * 2) 读接口返回的是缓存副本，没有跨任务原子性：采集任务同时在写，跨任务混用
 *    角度和角速度时要自己比对 sequence，否则可能拼出两帧的数据。
 * 3) 调用顺序必须是先 update 再读：read_euler / read_quaternion 会拒绝"姿态落后
 *    于原始帧"（euler.sequence != data.sequence），反过来调只会拿到 STATE。
 * 4) yaw 是相对航向，reference_id 一变（重校准成功、断帧后重建参考）旧目标就
 *    失效，上层必须重新取零位。
 * 5) 零偏只存在 RAM：deinit 或复位后必须重新校准，否则 read_calibrated 一直
 *    返回 STATE；驱动不写 Flash。
 * 6) 配置宏必须在编译 BMI088.c 时生效（见 §A 说明），改宏之后要重新编译驱动。
 *
  ******************************************************************************
  */
#ifndef BMI088_H
#define BMI088_H

#include <stdint.h>
#include "bsp_spi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------- §A 配置宏 ------------------------------------ */
/* 全部宏都可以用 -D 或在 include 本头文件之前定义覆盖，但**必须作用到编译
 * BMI088.c 的那一次编译**（通常写进工程全局 define）；只在某个 .c 里先定义
 * 再 include 是无效的，驱动会按默认值走。时间类宏一律 µs，只有 *_MS 是毫秒；
 * 取值由 BMI088.c 顶部的编译期门禁检查，越界直接 #error，不会带病运行。
 */
#ifndef BMI088_INSTANCE_MAX
#define BMI088_INSTANCE_MAX          2U
#endif
#ifndef BMI088_PERIOD_US
#define BMI088_PERIOD_US             2500U   /* 400 Hz 采样节拍，须与采集任务周期一致。 */
#endif
#ifndef BMI088_OFFLINE_LIMIT
#define BMI088_OFFLINE_LIMIT         5U
#endif
#ifndef BMI088_RECOVER_LIMIT
#define BMI088_RECOVER_LIMIT         3U
#endif
#ifndef BMI088_RETRY_US
#define BMI088_RETRY_US              500000U
#endif
#ifndef BMI088_STALE_US
#define BMI088_STALE_US              100000U
#endif
#ifndef BMI088_MAX_TIMEOUT_MS
#define BMI088_MAX_TIMEOUT_MS        5U
#endif
#ifndef BMI088_DEV_WDG_TIMEOUT_MS
#define BMI088_DEV_WDG_TIMEOUT_MS    50U  /* 400 Hz 采样下约 20 个周期，兼顾调度抖动与失效响应。 */
#endif

/* 欧拉角算法参数（Mahony 型互补滤波，未做实机调参）；不修改传感器配置。
 * KP 决定重力修正速度；KI 用重力残差在线跟踪陀螺零偏（温漂），
 * 因此显式静止标定仍是初值来源，两者叠加使用。 */
#ifndef BMI088_EULER_KP
#define BMI088_EULER_KP              2.0f /* 重力方向比例修正增益，1/s。 */
#endif
#ifndef BMI088_EULER_KI
#define BMI088_EULER_KI              0.02f /* 零偏积分增益，1/s²；仅修正 roll/pitch（6 轴下 yaw 零偏不可观测），置 0 关闭在线跟踪。 */
#endif
#ifndef BMI088_EULER_INTEGRAL_MAX
#define BMI088_EULER_INTEGRAL_MAX    0.2f /* 积分项限幅，rad/s（≈11.5 °/s），防积分饱和。 */
#endif
#ifndef BMI088_AUTOZERO_GYR_DPS
#define BMI088_AUTOZERO_GYR_DPS      1.5f /* 三轴角速度模长低于此值才认为静止，deg/s。 */
#endif
#ifndef BMI088_AUTOZERO_ACC_TOL_G
#define BMI088_AUTOZERO_ACC_TOL_G    0.10f /* 加速度模长偏离 1 g 超过此比例视为有外力，不学习零偏。 */
#endif
#ifndef BMI088_AUTOZERO_HOLD_US
#define BMI088_AUTOZERO_HOLD_US      500000U /* 连续静止 0.5 s 后才开始跟踪，防抖动误判。 */
#endif
#ifndef BMI088_AUTOZERO_GAIN
#define BMI088_AUTOZERO_GAIN         0.2f /* 零偏一阶跟踪增益，1/s；时间常数 5 s，可跟住温漂。 */
#endif
#ifndef BMI088_AUTOZERO_MAX_RAD_S
#define BMI088_AUTOZERO_MAX_RAD_S    0.35f /* 零偏估计上限，rad/s（≈20 °/s），防把真实转动学成零偏。 */
#endif
#ifndef BMI088_EULER_ACC_MIN_G
#define BMI088_EULER_ACC_MIN_G       0.8f
#endif
#ifndef BMI088_EULER_ACC_MAX_G
#define BMI088_EULER_ACC_MAX_G       1.2f
#endif
#ifndef BMI088_EULER_MAX_DT_US
#define BMI088_EULER_MAX_DT_US       50000U /* 超过 50 ms 重建参考。 */
#endif

/* 统一返回码：所有对外接口只返回其中之一，含义与调用点无关。
 * OK=0，方便 if (bmi088_xxx(...) != BMI088_OK) 判错；PARAM 只表示传参/句柄
 * 有问题，与硬件无关；IO 是 SPI 事务失败或超时；ID 是读回 ID 不符（器件不在、
 * 接线或供电问题）；CONFIG 是编译期判据被改成非法值；STATE 是状态机尚未就绪
 * 或姿态参考还没建立；BUSY 是校准进行中或总线被占用（它不是锁，不能当互斥用）；
 * STALE 是缓存超过 BMI088_STALE_US。
 */
typedef enum
{
    BMI088_OK = 0,
    BMI088_ERR_PARAM,
    BMI088_ERR_IO,
    BMI088_ERR_ID,
    BMI088_ERR_CONFIG,
    BMI088_ERR_STATE,
    BMI088_ERR_BUSY,
    BMI088_ERR_STALE
} bmi088_status_e;

/* 加速度量程：枚举值就是 ACC_RANGE 寄存器的编码（0..3），同时直接用作驱动里
 * s_acc_range_g[] 的下标，所以不能重排、也不能插值。数值越大灵敏度越低
 * （3 g 最灵敏，24 g 量程最大）。 */
typedef enum
{
    BMI088_ACC_RANGE_3G = 0,
    BMI088_ACC_RANGE_6G,
    BMI088_ACC_RANGE_12G,
    BMI088_ACC_RANGE_24G
} bmi088_acc_range_e;

/* 陀螺量程：枚举值就是 GYR_RANGE 寄存器的编码，但顺序与量级相反
 * （0=±2000 dps 最大量程/最低灵敏度，4=±125 dps 最精细），同样被用作驱动查表
 * 下标，不能重排。单位是 deg/s，仅用来选档；数据接口仍出 rad/s。 */
typedef enum
{
    BMI088_GYR_RANGE_2000_DPS = 0,
    BMI088_GYR_RANGE_1000_DPS,
    BMI088_GYR_RANGE_500_DPS,
    BMI088_GYR_RANGE_250_DPS,
    BMI088_GYR_RANGE_125_DPS
} bmi088_gyr_range_e;

/* 实例配置：init 时整体拷进实例，之后驱动只读、不再改动它。
 * 两个 bus 必须挂在同一条 SPI 上（hspi 相同）、CS 有效且互不相同；总量程枚举
 * 越界时 init 直接返回 NULL，不会"就近取档"。timeout_ms 由 BSP 提供，必须在
 * 1..BMI088_MAX_TIMEOUT_MS(5) 之间——允许无限超时会让 400 Hz 任务在一次断线里
 * 卡死。带"行为"的字段只有两个：calibration_enable 非 0 表示首个有效帧后自动
 * 触发一次静止校准；watchdog_enable 非 0 表示注册器件级软看门狗。
 */
typedef struct
{
    bsp_spi_t *acc_bus;             /* 已注册加速度 SPI+CS，生命周期覆盖驱动实例。 */
    bsp_spi_t *gyr_bus;             /* 已注册陀螺 SPI+CS，须与 acc_bus 共用总线、不同 CS。 */
    bmi088_acc_range_e acc_range;   /* 仅允许上述 4 档；无隐式默认配置。 */
    bmi088_gyr_range_e gyr_range;   /* 仅允许上述 5 档；单位 deg/s，仅用于选择量程。 */
    uint8_t calibration_enable;     /* 非 0：首次 Ready 且获得有效帧后自动校准一次。 */
    uint8_t watchdog_enable;        /* 非 0：注册器件级软看门狗，超时 BMI088_DEV_WDG_TIMEOUT_MS。 */
} bmi088_cfg_t;

/* 一帧原始测量：芯片坐标，不减零偏、不做安装方向旋转、包含重力分量。
 * read 返回的是副本，内容只在 update 采到新帧时变；同一 sequence 重复读结果
 * 相同，sequence 变化才代表有新数据。
 */
typedef struct
{
    float acc_m_s2[3];              /* XYZ 加速度，m/s²，包含重力，不做方向变换。 */
    float gyr_rad_s[3];             /* XYZ 角速度，rad/s，不是 deg/s 或转每秒。 */
    uint32_t timestamp_us;          /* 主机采集完成的 DWT 时间戳，允许无符号回绕。 */
    uint32_t sequence;              /* 成功采集计数，重复 read 返回相同序号；允许回绕。 */
} bmi088_data_t;

/** 欧拉角采用 ZYX 分解 R=Rz(yaw)*Ry(pitch)*Rx(roll)，正方向遵循右手规则。
 * 使用芯片 XYZ，不映射车辆方向；静止 +Z 向上时 roll/pitch 为零。
 * yaw 为当前参考下的相对角，不是磁北/真北；零偏校准可减小漂移，不能消除长期漂移。
 */
typedef struct
{
    float roll_deg;                /* 横滚角，度，[-180,180)。 */
    float pitch_deg;               /* 俯仰角，度，[-90,90]。 */
    float yaw_deg;                 /* 相对偏航角，度，[-180,180)。 */
    uint32_t timestamp_us;         /* 对应成功采集帧的主机时间戳。 */
    uint32_t sequence;             /* 与原始数据同序号；重复读取不积分。 */
    uint32_t reference_id;         /* 姿态重建时递增；变化意味着 yaw 参考重置。 */
    uint8_t acc_correction_used;   /* 本帧使用了加速度倾斜初始化/修正。 */
    uint8_t near_gimbal_lock;      /* 1: pitch 接近 +/-90度，roll/yaw 不宜单独解释。 */
} bmi088_euler_t;

/** 单位四元数姿态：芯片坐标到参考坐标，q=[w,x,y,z]，w 为标量部。
 * 参考系与 bmi088_euler_t 相同：参考系 +Z 为静止比力方向（重力反方向），yaw 同为
 * 相对参考；reference_id 变化即表示参考被重建，上层不得沿用旧航向目标。
 * 驱动每帧归一化，模长≈1；同一帧的 sequence 与 bmi088_euler_t 一致，可直接混用。
 * 这是六轴互补滤波结果：无磁力计，yaw 零偏不可观测，长时间运动必然漂移。
 */
typedef struct
{
    float w;                       /* 标量部，旋转角半角的余弦，模长约束的主要来源。 */
    float x;                       /* 矢量部 X。 */
    float y;                       /* 矢量部 Y。 */
    float z;                       /* 矢量部 Z。 */
    uint32_t timestamp_us;         /* 对应成功采集帧的主机时间戳。 */
    uint32_t sequence;             /* 与原始数据/欧拉角同序号；重复读取不积分。 */
    uint32_t reference_id;         /* 姿态重建时递增；变化意味着姿态参考被重置。 */
} bmi088_quat_t;

/* 校准软件判据，不是芯片精度保证；修改后应重新验证。
 * SETTLE_US：连续稳定等待；COLLECT_US：采集窗口最短持续时间。
 * MIN_SAMPLES：最少帧数，与 COLLECT_US 同时满足才提交零偏。
 * TIMEOUT_US：整轮用时上限；MAX_GAP_US：相邻成功帧允许的最大间隔。
 * MAX_RATE_DPS：原始三轴角速度向量模长上限（deg/s）。
 * ACC_TOL_G：模长偏离 1g 的容差；ACC_CHANGE_G：相对窗口起点的向量变化上限。
 * GYR_STD_DPS / ACC_STD_G：逐轴标准差阈值（deg/s / g），20 帧起检查。
 * g 换算常数为 9.81 m/s²；这些判据不能识别所有慢速匀转。
 * 宏覆盖须对驱动 .c 一致生效，仅在调用者 include 前定义不会改变驱动配置。
 */
#ifndef BMI088_CAL_SETTLE_US
#define BMI088_CAL_SETTLE_US         500000U
#endif
#ifndef BMI088_CAL_COLLECT_US
#define BMI088_CAL_COLLECT_US        3000000U
#endif
#ifndef BMI088_CAL_TIMEOUT_US
#define BMI088_CAL_TIMEOUT_US        20000000U
#endif
#ifndef BMI088_CAL_MIN_SAMPLES
#define BMI088_CAL_MIN_SAMPLES       300U
#endif
#ifndef BMI088_CAL_MAX_GAP_US
#define BMI088_CAL_MAX_GAP_US        50000U
#endif
#ifndef BMI088_CAL_MAX_RATE_DPS
#define BMI088_CAL_MAX_RATE_DPS      3.0f
#endif
#ifndef BMI088_CAL_ACC_TOL_G
#define BMI088_CAL_ACC_TOL_G         0.10f
#endif
#ifndef BMI088_CAL_ACC_CHANGE_G
#define BMI088_CAL_ACC_CHANGE_G      0.05f
#endif
#ifndef BMI088_CAL_GYR_STD_DPS
#define BMI088_CAL_GYR_STD_DPS       0.15f
#endif
#ifndef BMI088_CAL_ACC_STD_G
#define BMI088_CAL_ACC_STD_G         0.02f
#endif

typedef enum
{
    BMI088_CAL_IDLE = 0,           /* 尚未启动。 */
    BMI088_CAL_WAIT_STILL,         /* 等待稳定。 */
    BMI088_CAL_COLLECTING,         /* 连续静止采集。 */
    BMI088_CAL_DONE,               /* 本轮成功，新零偏已应用。 */
    BMI088_CAL_FAILED              /* 本轮失败，查看 reason。 */
} bmi088_cal_state_e;

typedef enum
{
    BMI088_CAL_REASON_NONE = 0,
    BMI088_CAL_REASON_MOTION,      /* 运动/噪声判据不满足，重新等待。 */
    BMI088_CAL_REASON_GAP,         /* 采样间隔过长，重新等待。 */
    BMI088_CAL_REASON_TIMEOUT,     /* 总超时，需显式重启校准。 */
    BMI088_CAL_REASON_DATA         /* 通信或数据异常，本轮终止。 */
} bmi088_cal_reason_e;

/* 校准对外快照：get_calibration 的拷贝，字段由 bmi088_update 在采样路径里推进。
 * 只有 state==DONE 且 bias_valid==1 时 bias_rad_s 才是可信初值；FAILED 时旧零偏
 * 仍然保留、bias_valid 不会被清掉，所以"上次成功过"和"这次失败"能同时看到。
 * progress_percent 在窗口被运动/间隔打破时归零，只用来看进度，不能当判据。
 */
typedef struct
{
    bmi088_cal_state_e state;
    bmi088_cal_reason_e reason;
    bmi088_status_e sample_error; /* DATA 失败时的错误码，否则 OK。 */
    uint32_t samples;             /* 当前连续采集窗口帧数。 */
    uint32_t elapsed_ms;          /* 本轮用时；update 推进，终态冻结。 */
    uint8_t progress_percent;     /* 0..100，运动后归零。 */
    uint8_t bias_valid;           /* 有成功零偏；本轮失败时可仍为 1。 */
    float bias_rad_s[3];          /* 当前生效的芯片 XYZ 零偏，rad/s。 */
} bmi088_calibration_t;

typedef struct bmi088 bmi088_t;

/**
 * @brief 显式启动静止三轴陀螺零偏校准；不等待、不发 SPI。
 *
 * 启动前预热并放稳、全程保持不动。若配置 calibration_enable 非 0，驱动会在首次
 * Ready 且获得有效帧后自动请求一次校准，本函数用于手动重启。
 *
 * @param[in,out] dev 已初始化且原始数据在线、新鲜的实例。
 * @return 启动结果，OK 只表示请求已被接受；失败时沿用 bmi088_read 的错误码。
 * @retval BMI088_OK 校准已排队启动
 * @retval BMI088_ERR_PARAM 参数非法
 * @retval BMI088_ERR_BUSY 已在校准
 * @retval BMI088_ERR_CONFIG 判据非法
 * @note 同一普通任务/主循环串行调用，禁止 ISR。
 * @note 默认稳定 0.5 s 后累计至少 300 帧且至少 3 s；期间继续按 2.5 ms（400 Hz）
 *       节奏调用 update，采样由它喂进校准窗口。
 * @note 校准期间 read_euler/read_calibrated 返回 BUSY，原始采集错误优先报告。
 * @note 成功才替换零偏并重建姿态，yaw=0、reference_id 增加。
 * @note 重校准失败保留旧零偏；故障恢复保留零偏；deinit/掉电丢失，不写 Flash。
 * @warning 运动或间隔>50 ms 会清窗口重等；20 s 总超时；通信异常立即失败。
 *          极慢匀转可能通过静止判据。不校准加速度、温漂、安装方向，不保证 yaw
 *          长期无漂移。失败后下一有效帧也会重新建立姿态参考；检查 reference_id。
 */
bmi088_status_e bmi088_start_gyro_calibration(bmi088_t *dev);

/**
 * @brief 查询校准快照，不推进校准、不发 SPI。
 *
 * @param[in]  dev  有效实例。
 * @param[out] info 非 NULL，接收状态、进度、原因和当前零偏。
 * @return 查询结果；OK 只表示查询成功，不代表校准成功。
 * @retval BMI088_OK 查询成功
 * @retval BMI088_ERR_PARAM 参数非法，非空输出被清零
 * @note 离线也可查询原因；仅与 update 同一上下文串行调用，禁止 ISR。
 */
bmi088_status_e bmi088_get_calibration(const bmi088_t *dev, bmi088_calibration_t *info);

/**
 * @brief 读取补偿缓存：角速度=原始 rad/s-零偏，acc 仍为 m/s²、不变。
 *
 * @param[in]  dev  有效实例。
 * @param[out] data 非 NULL，时间戳/序号与原始 read 一致；失败时清零。
 * @return 补偿结果；失败时沿用 bmi088_read 的错误码。
 * @retval BMI088_OK 补偿数据有效
 * @retval BMI088_ERR_STATE 未成功校准过
 * @retval BMI088_ERR_BUSY 校准进行中
 * @note 原 bmi088_read 始终返回未补偿测量。重校准失败仍可用旧有效零偏。
 * @note 同一上下文串行调用，不发 SPI、不阻塞；查询 calibration 确认本轮结果。
 */
bmi088_status_e bmi088_read_calibrated(const bmi088_t *dev, bmi088_data_t *data);

/**
 * @brief 创建实例并启动初始化序列，后续由 update 完成复位、校验和配置。
 *
 * @param[in] cfg 非 NULL；两个 BSP 句柄须 used!=0，CS 有效且不同，SPI 相同；
 *                timeout_ms 为 1..BMI088_MAX_TIMEOUT_MS，不能使用无限超时。
 * @return 成功返回待初始化的实例句柄，失败返回 NULL。
 * @retval NULL 参数非法、池满，或资源被别的实例重复占用
 * @note 同一组句柄和量程重复 init 返回原句柄，不复位正在工作的器件。
 * @note 必须继续调用 update；is_online 为 1 才完成初始化及恢复确认。
 * @note 不可在 ISR 调用；本函数不发 SPI，不等待硬件；不负责初始化 BSP。
 */
bmi088_t *bmi088_init(const bmi088_cfg_t *cfg);

/**
 * @brief 推进初始化、采集、校准和姿态解算；连续失败离线后低频重试初始化。
 *
 * @param[in,out] dev init 返回的句柄；NULL 为空操作。
 * @note 必须按 BMI088_PERIOD_US（默认 2.5 ms / 400 Hz）的节奏周期调用，且与采集
 *       任务同一周期；调用频率低于节拍会丢帧，高于节拍只是空转返回。
 * @note 未到等待时间直接返回；同步 SPI 带有限超时；无 RTOS 依赖、无长忙等。
 * @note 当前调用失败即使尚未达到离线阈值，也立即使测量缓存失效。
 * @warning 禁止 ISR 或高频控制任务调用，一次掉线事务就可能把任务拖过采样节拍。
 */
void bmi088_update(bmi088_t *dev);

/**
 * @brief 读取最近一次有效缓存，不发 SPI，也不推进初始化。
 *
 * @param[in]  dev  有效句柄（NULL 返回 BMI088_ERR_PARAM）。
 * @param[out] data 非 NULL；出参单位固定：acc m/s²、gyr rad/s、timestamp µs，
 *                  失败时整体清零（零值不代表有效测量）。
 * @return 读取结果；IO/ID/CONFIG/BUSY 表示最近一次更新失败。
 * @retval BMI088_OK 数据有效
 * @retval BMI088_ERR_PARAM 空指针或失效句柄
 * @retval BMI088_ERR_STATE 尚未就绪
 * @retval BMI088_ERR_STALE 缓存超过 BMI088_STALE_US
 * @note 失败时 data（若非 NULL）清零，零值不是有效测量；检查返回值和 sequence。
 * @note 仅允许与 update 同一上下文串行调用，不可在 ISR 调用。
 */
bmi088_status_e bmi088_read(const bmi088_t *dev, bmi088_data_t *data);

/**
 * @brief 查询已就绪状态，不做总线探活。
 *
 * @param[in] dev 可为 NULL。
 * @return 在线标志。
 * @retval 1 已连续成功并处于 ST_READY
 * @retval 0 离线、初始化中、已释放或句柄无效
 * @note 在线去抖不代表每次读数有效；仍须检查 read 返回值。不可在 ISR 调用。
 */
uint8_t bmi088_is_online(const bmi088_t *dev);

/**
 * @brief 读取欧拉角缓存；由 bmi088_update 在成功新采样时自动解算。
 *
 * @param[in]  dev   有效驱动句柄。
 * @param[out] euler 非 NULL，接收度为单位的角度及质量标记；失败时清零输出。
 * @return 读取结果；其他错误沿用采集错误码。
 * @retval BMI088_OK 有效
 * @retval BMI088_ERR_PARAM 参数非法
 * @retval BMI088_ERR_STATE 原始数据未就绪或姿态尚未建立
 * @retval BMI088_ERR_STALE 原始帧过期
 * @retval BMI088_ERR_BUSY 校准进行中或总线忙
 * @note 与 update 同一上下文调用，不发 SPI、不积分，不可在 ISR 使用。
 * @note 未校准也可返回 OK；强制校准的应用需另查 cal.state==DONE 和 bias_valid。
 * @note 首次建立/故障恢复时应保持静止；仅有加速度幅值门限，不是静止检测。
 * @note 通信失败或 dt 超过 MAX_DT 后重建姿态，yaw 重置为零，reference_id 改变。
 * @warning 强线加速度会影响倾角；幅值门限内的运动仍可能被误当重力。pitch 接近
 *          +/-90度存在欧拉角奇异性，检查 near_gimbal_lock。无磁力计、手动航向
 *          归零或连续转角功能；yaw 不能长期无漂移。
 * @note 长时间停顿会破坏运动连续性；当前 DWT 时基也可能漏掉停顿期间的整圈回绕。
 * @note 需要 math.h 数学库（GCC 链接 -lm）；当前工程已链接，无需修改配置。
 */
bmi088_status_e bmi088_read_euler(const bmi088_t *dev, bmi088_euler_t *euler);

/**
 * @brief 读取四元数姿态缓存；由 bmi088_update 在成功新采样时自动解算。
 *
 * @param[in]  dev  有效驱动句柄。
 * @param[out] quat 非 NULL，接收单位四元数（w 为标量部）及时间戳/序号；失败时清零。
 * @return 读取结果；其他错误沿用采集错误码。
 * @retval BMI088_OK 有效
 * @retval BMI088_ERR_PARAM 参数非法
 * @retval BMI088_ERR_STATE 原始数据未就绪或姿态尚未建立
 * @retval BMI088_ERR_STALE 原始帧过期
 * @retval BMI088_ERR_BUSY 校准进行中或总线忙
 * @note 与 update 同一上下文调用，不发 SPI、不积分，不可在 ISR 使用。
 * @note 未校准也可返回 OK（零偏按 0 解算）；强制校准的应用需另查
 *       cal.state==DONE 和 bias_valid。
 * @note 与 bmi088_read_euler 使用同一条"姿态已跟上该帧"判据，成功时两者
 *       sequence、timestamp_us 相同，可同帧混用。
 * @warning 四元数是芯片坐标姿态，不做安装方向旋转；参考系沿用欧拉角约定。
 *          六轴无磁力计，yaw 会漂移；reference_id 变化后旧航向目标失效。
 */
bmi088_status_e bmi088_read_quaternion(const bmi088_t *dev, bmi088_quat_t *quat);

/**
 * @brief 查询最近驱动状态。
 *
 * @param[in] dev 可为 NULL。
 * @return 最近一次的错误码。
 * @retval BMI088_ERR_PARAM NULL 或已释放
 * @retval BMI088_ERR_STATE 初始化中
 * @retval BMI088_OK 成功更新后已清零
 * @note 缓存超龄不在这里体现，由 read 返回 STALE。不可在 ISR 调用。
 */
bmi088_status_e bmi088_get_error(const bmi088_t *dev);

/**
 * @brief 停止软件采集并释放实例，清缓存、拉高两个 CS。
 *
 * @param[in,out] dev 驱动实例。
 * @return 释放结果。
 * @retval BMI088_OK 已释放
 * @retval BMI088_ERR_PARAM 空指针或已释放
 * @retval BMI088_ERR_BUSY 总线忙，实例保持不变
 * @note 不发送掉电指令，不保证芯片断电；BSP 注册对象不释放，重新 init 可复用
 *       它们；不阻塞。
 * @warning 释放后旧指针不得继续使用；仅在总线空闲时串行调用。
 */
bmi088_status_e bmi088_deinit(bmi088_t *dev);

#ifdef __cplusplus
}
#endif
#endif /* BMI088_H */

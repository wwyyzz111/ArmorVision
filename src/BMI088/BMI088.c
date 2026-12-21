/**
  ******************************************************************************
  * @file    BMI088.c
  * @brief   状态机初始化、400 Hz 轮询采集、故障恢复、静止零偏校准与四元数/欧拉角解算。
  *
  * 寄存器时序与初始化序列参考 pms67/LittleBrain-STM32F4-Sensorboard（commit
  * 9897958fa5efa6d005c80723d50bca13625ff116）的 Drivers/BMI088.c；
  * 加速度复位后的 dummy read 另核对 Bosch BMI08x_SensorAPI/bmi08a.c。
  *
  * 经 BSP 访问总线、有限事务超时、严格 ID 校验、配置读回、失败不发布数据、
  * 离线去抖与自动恢复；六轴四元数互补融合 + 欧拉角，支持静止零偏校准；
  * 不创建 RTOS 对象。局部 SPI 字节数组最大 8 B。
  *
  * 调用方：只有 app/app_tasks.c 的 app_task_collect（FreeRTOS 普通任务，400 Hz，
  * 周期 APP_TASK_COLLECT_PERIOD_TICKS）。它在启动阶段 bmi088_init 一次，之后每拍
  * 依次 bmi088_update → bmi088_is_online → bmi088_get_error → bmi088_read_euler
  * → bmi088_get_calibration，把结果打包进 s_bmi_snapshot 供调试任务读取。
  * 本文件不创建任务、不开中断、不注册 FinSH 命令、不打印日志：所有可见输出
  * 都由 app 层负责，驱动只用返回码和实例内状态表达结果。
  *
  * 数据流/时序：update 是唯一推进状态机的入口。ST_INIT 每拍推进一步
  * s_init_steps（步与步之间至少等 wait_us，不等满直接返回），走完进入
  * ST_CONFIRM/ST_READY；此后每 BMI088_PERIOD_US 采一帧：2 次 ID 校验 + 2 次
  * 6 字节数据读（共 4 笔事务，全双工、CS 由 bsp_spi 在事务内拉低/拉高）。
  * 采样成功后立刻推进静止校准与姿态解算，read/read_euler/read_quaternion 只拷
  * 缓存、不再访问总线。
  * 全部为 HAL 同步阻塞调用：一次 update 最坏约 4 * timeout_ms 加 HAL 开销，
  * 因此只能在普通任务里串行调用，不能在 ISR 或 1 kHz 控制环里调用。
  *
  * 单位约定：acc_m_s2 = m/s²（含重力）；gyr_rad_s = rad/s（原始值，不减零偏）；
  * euler_*_deg = deg；时间统一用 µs（DWT），只有 elapsed_ms / timeout_ms 是 ms。
  * LSB 换算在本文件 bmi088_init 里一次算好：
  *   acc_scale = range_g * 9.81 / 32768    [m/s² per LSB]
  *   gyr_scale = range_dps * π/180 / 32768 [rad/s per LSB]
  *
  * 已知坑：
  * 1) 加速度计上电和软复位后必须先用一个 dummy 读事务把它切到 SPI 模式，否则
  *    读回全 0/0xFF；陀螺没有这个要求，所以读事务的 dummy 字节数不同（acc 多 1 个）。
  * 2) SPI 没有 ACK，HAL_OK 不代表器件还在，因此每帧都核对 ID；否则断线时的
  *    全 0 数据会被当成"静止"喂进积分器。
  * 3) 两路顺序读取，不是同一时刻的测量；timestamp_us 是主机读完的时刻。
  * 4) 六轴无磁力计：绕重力轴的零偏不可观测，yaw 只能靠静止自学习压漂移，
  *    长时间运动必然发散，这是物理限制而不是调参问题。
  * 5) 配置宏虽用 #ifndef 保护，但必须在编译本 .c 时生效；只在应用侧 include
  *    之前定义不会改变这里的行为（头文件里也有同样的说明）。
  ******************************************************************************
  */
#include "BMI088.h"
#include "bsp_dev_wdg.h"
#include "bsp_dwt.h"
#include <stddef.h>
#include <string.h>
#include <math.h>

/* 编译期配置门禁：NAN/越界宏会让运行期出现除零、查表越界或超时失控，这类错误
 * 在编译期报出来比在 400 Hz 任务里随机崩好定位。下限 2500 µs 对应 400 Hz 上限，
 * 上限 1 s 防止周期配置成"采样但永不更新"；STALE 必须不小于采样周期，否则每帧
 * 数据在被读到之前就过期；单次 SPI 超时压到 5 ms，保证一个周期内 4 笔事务
 * 不会把任务拖过采样节拍。
 */
#if (BMI088_INSTANCE_MAX < 1U) || (BMI088_PERIOD_US < 2500U) || \
    (BMI088_PERIOD_US > 1000000U) || (BMI088_OFFLINE_LIMIT < 1U) || \
    (BMI088_OFFLINE_LIMIT > 255U) || (BMI088_RECOVER_LIMIT < 1U) || \
    (BMI088_RECOVER_LIMIT > 255U) || (BMI088_RETRY_US < 10000U) || \
    (BMI088_RETRY_US > 10000000U) || (BMI088_STALE_US < BMI088_PERIOD_US) || \
    (BMI088_STALE_US > 10000000U) || (BMI088_MAX_TIMEOUT_MS < 1U) || \
    (BMI088_MAX_TIMEOUT_MS > 5U)
#error "BMI088 timing/pool configuration is outside the documented limits"
#endif

/* 校准判据的一致性检查：等待 + 采集必须严格短于总超时，否则窗口永远凑不满，
 * 校准会必然超时；MAX_GAP 必须不小于采样周期（否则每帧都被判"间隔过大"），
 * 又不大于 STALE（否则用过期的旧帧也能凑数）。
 */
#if (BMI088_CAL_MIN_SAMPLES < 20U) || (BMI088_CAL_MIN_SAMPLES > 100000U) || (BMI088_CAL_COLLECT_US < 100000U) || (BMI088_CAL_TIMEOUT_US > 60000000U) || (BMI088_CAL_SETTLE_US < 10000U) || (BMI088_CAL_SETTLE_US >= BMI088_CAL_TIMEOUT_US) || (BMI088_CAL_COLLECT_US >= BMI088_CAL_TIMEOUT_US - BMI088_CAL_SETTLE_US) || (BMI088_CAL_MAX_GAP_US < BMI088_PERIOD_US) || (BMI088_CAL_MAX_GAP_US > BMI088_STALE_US)
#error "BMI088 calibration timing configuration is invalid"
#endif

/* 寄存器细节只留在实现文件，不作为应用层 API。
 * 注意地址在加速度计和陀螺两个 die 上是重叠的：同一个 0x00，加速度计读回 0x1E，
 * 陀螺读回 0x0F，全靠各自独立的 CS 区分——这就是所有内部读写都要带 is_acc 的原因。
 * 两个软复位寄存器（acc 0x7E / gyr 0x14）都必须写 0xB6，这是手册规定的唯一复位字。
 * 地址最高位（0x80）是读标志；BMI088 没有"多字节自增"位，突发读靠连续时钟顺延，
 * 因此读多字节时地址只发一次，后面直接跟数据（加速度计还要多一个 dummy 字节）。
 */
#define BMI088_REG_ID                0x00U
#define BMI088_ACC_ID                0x1EU
#define BMI088_GYR_ID                0x0FU
#define BMI088_ACC_DATA               0x12U
#define BMI088_GYR_DATA               0x02U
#define BMI088_ACC_CONF               0x40U
#define BMI088_ACC_RANGE              0x41U
#define BMI088_ACC_INT1_IO            0x53U
#define BMI088_ACC_INT2_IO            0x54U
#define BMI088_ACC_INT_MAP            0x58U
#define BMI088_ACC_PWR_CONF           0x7CU
#define BMI088_ACC_PWR_CTRL           0x7DU
#define BMI088_ACC_RESET              0x7EU
#define BMI088_GYR_RANGE              0x0FU
#define BMI088_GYR_BW                 0x10U
#define BMI088_GYR_RESET              0x14U
#define BMI088_GYR_INT_CTRL           0x15U
#define BMI088_RESET_CMD              0xB6U
#define BMI088_READ_MASK              0x80U
#define BMI088_BYTE_MASK              0xFFU
/* ACC_CONF 位域：bit7 固定置 1，bit5:4 为 bwp（0b10=normal），bit3:0 为 ODR；
 * 0xAA = 400 Hz + normal。GYR_BW 低 4 位选“ODR/滤波带宽”档位组合，按手册：
 * 0x00=2000/532 Hz、0x01=2000/230、0x02=1000/116、0x03=400/47、0x04=200/23、
 * 0x05=100/12（另有 0x06/0x07 两组 200/100 Hz 的窄带档）。
 * 本工程取 0x02 = 1000 Hz ODR + 116 Hz 带宽，高于 400 Hz 的采集节拍，
 * 保证每拍都能读到新样本；宏名里的 1000HZ 与手册档位一致，不是笔误。 */
#define BMI088_ACC_CONF_400HZ         0xAAU
#define BMI088_GYR_BW_1000HZ          0x02U
#define BMI088_ACC_ENABLE            0x04U
/* 初始化序列里的"至少等待"时长（µs），来自数据手册的上电/复位/配置生效时间：
 * 上电 50 ms 等电源和内部振荡器稳定，软复位 50 ms / 陀螺 250 ms（陀螺复位最慢，
 * 少等会读到旧配置），普通寄存器写入 10 ms，dummy 事务 1 ms。这些都是下限而不是
 * 精确延时，实现上不在函数里死等，而是记到 wait_us 由下一次 update 判断。
 */
#define BMI088_WAIT_1MS_US            1000U
#define BMI088_WAIT_10MS_US           10000U
#define BMI088_WAIT_50MS_US           50000U
#define BMI088_WAIT_250MS_US          250000U
/* 32768 = 2^15：BMI088 输出 16 位有符号计数值，满量程对应 ±32768 LSB，所以
 * "量程 / 32768" 就是每个 LSB 的物理量。g→m/s² 用 9.81，dps→rad/s 用 π/180，
 * 两者都是本工程约定的常数，不引入 float64。
 */
#define BMI088_GRAVITY_M_S2           9.81f
#define BMI088_RAD_PER_DEG            0.01745329251f
#define BMI088_COUNTS_PER_FULL_SCALE  32768.0f
#define BMI088_AXIS_COUNT             3U
#define BMI088_DATA_BYTES             6U

typedef enum
{
    ST_INIT = 0,
    ST_CONFIRM,
    ST_READY,
    ST_OFFLINE
} bmi088_state_e;

typedef enum
{
    OP_ACC_DUMMY = 0,
    OP_ACC_WRITE,
    OP_GYR_WRITE,
    OP_ACC_CHECK,
    OP_GYR_CHECK
} bmi088_op_e;

/* 初始化序列的一步（表驱动，避免把上百行 SPI 调用写死在状态机里）：
 *   op      —— 本步动作：加速度 dummy 读 / 写寄存器 / 读回校验；
 *   reg     —— 目标寄存器地址（不含读写位）；
 *   value   —— 写入值或校验期望值；量程寄存器在 bmi088_init_step 里用 cfg 覆盖，
 *              表里写 0 只是占位，真正取值来自 bmi088_cfg_t；
 *   mask    —— 校验时参与比较的位，0xFF 为整字节比较，0x03/0x07/0x0F 只比低位
 *              有效配置位（高位是保留位，写 0 读回未必是 0，不能整字节比）；
 *   wait_us —— 本步完成后至少等待多久再执行下一步（0 表示可以立刻继续）。
 */
typedef struct
{
    bmi088_op_e op;
    uint8_t reg;
    uint8_t value;
    uint8_t mask;
    uint32_t wait_us;
} bmi088_step_t;

/* 每步之后的 1/10/50/250 ms 都是“至少等待”，不用循环忙等。
 * 上电用完整 dummy SPI 事务产生 CS 上升沿，代替跨调用保持 CS 低；
 * 每次 update 返回时 CS 均释放。软复位后再次 dummy read 恢复加速度 SPI，
 * 再读有效 ID。轮询方式不使用中断：INT_MAP 与两路 INT_IO/INT_CTRL 都写 0，
 * 板上 INT_ACC/INT_GYRO 虽被 GPIO 配成下降沿 EXTI 输入，本驱动不依赖它。
 */
static const bmi088_step_t s_init_steps[] =
{
    { OP_ACC_DUMMY, BMI088_REG_ID, 0U, 0U, BMI088_WAIT_50MS_US },
    { OP_ACC_DUMMY, BMI088_REG_ID, 0U, 0U, BMI088_WAIT_1MS_US },
    { OP_ACC_WRITE, BMI088_ACC_RESET, BMI088_RESET_CMD, 0U, BMI088_WAIT_50MS_US },
    { OP_ACC_DUMMY, BMI088_REG_ID, 0U, 0U, BMI088_WAIT_10MS_US },
    { OP_ACC_CHECK, BMI088_REG_ID, BMI088_ACC_ID, BMI088_BYTE_MASK, BMI088_WAIT_10MS_US },
    { OP_ACC_WRITE, BMI088_ACC_CONF, BMI088_ACC_CONF_400HZ, 0U, BMI088_WAIT_10MS_US },
    { OP_ACC_WRITE, BMI088_ACC_RANGE, 0U, 0U, BMI088_WAIT_10MS_US },
    { OP_ACC_WRITE, BMI088_ACC_INT1_IO, 0U, 0U, BMI088_WAIT_10MS_US },
    { OP_ACC_WRITE, BMI088_ACC_INT2_IO, 0U, 0U, BMI088_WAIT_10MS_US },
    { OP_ACC_WRITE, BMI088_ACC_INT_MAP, 0U, 0U, BMI088_WAIT_10MS_US },
    { OP_ACC_WRITE, BMI088_ACC_PWR_CONF, 0U, 0U, BMI088_WAIT_10MS_US },
    { OP_ACC_WRITE, BMI088_ACC_PWR_CTRL, BMI088_ACC_ENABLE, 0U, BMI088_WAIT_10MS_US },
    { OP_ACC_CHECK, BMI088_ACC_CONF, BMI088_ACC_CONF_400HZ, BMI088_BYTE_MASK, 0U },
    { OP_ACC_CHECK, BMI088_ACC_RANGE, 0U, 0x03U, 0U },
    { OP_ACC_CHECK, BMI088_ACC_PWR_CONF, 0U, 0x03U, 0U },
    { OP_ACC_CHECK, BMI088_ACC_PWR_CTRL, BMI088_ACC_ENABLE, BMI088_ACC_ENABLE, 0U },
    { OP_GYR_WRITE, BMI088_GYR_RESET, BMI088_RESET_CMD, 0U, BMI088_WAIT_250MS_US },
    { OP_GYR_CHECK, BMI088_REG_ID, BMI088_GYR_ID, BMI088_BYTE_MASK, BMI088_WAIT_10MS_US },
    { OP_GYR_WRITE, BMI088_GYR_RANGE, 0U, 0U, BMI088_WAIT_10MS_US },
    { OP_GYR_WRITE, BMI088_GYR_BW, BMI088_GYR_BW_1000HZ, 0U, BMI088_WAIT_10MS_US },
    { OP_GYR_WRITE, BMI088_GYR_INT_CTRL, 0U, 0U, BMI088_WAIT_10MS_US },
    { OP_GYR_CHECK, BMI088_GYR_RANGE, 0U, 0x07U, 0U },
    { OP_GYR_CHECK, BMI088_GYR_BW, BMI088_GYR_BW_1000HZ, 0x0FU, 0U }
};

/* 量程表：下标与 bmi088_acc_range_e / bmi088_gyr_range_e 的枚举值严格一一对应，
 * 也是芯片量程寄存器里写的编码（加速度 0..3 = 3/6/12/24 g，陀螺 0..4 =
 * 2000/1000/500/250/125 dps）。陀螺的量程编码是"越大越灵敏"的反序，别按直觉改。
 * 单位：g 和 deg/s，只用于算 LSB 系数，不参与数据换算路径。
 */
static const float s_acc_range_g[] = { 3.0f, 6.0f, 12.0f, 24.0f };
static const float s_gyr_range_dps[] = { 2000.0f, 1000.0f, 500.0f, 250.0f, 125.0f };

/* --------------------------- §B 句柄私有域 ------------------------------- */
/* 实例私有域。所有可变状态都在池里的实例内，模块级只有只读常量表，
 * 因此多个实例互不干扰、也不需要锁；同一实例的串行访问由调用方保证。
 * 按用途分组便于定位：
 *   配置与换算 —— cfg、acc_scale、gyr_scale（LSB→物理量，init 时算一次就定死）；
 *   采集与在线去抖 —— state、error、data、valid、fail_streak、ok_streak、
 *                    last_sample_us、wait_start_us、wait_us、init_step；
 *   姿态解算 —— q[4]、euler_integral[3]、euler、attitude_time_us、
 *              attitude_reference、attitude_ready、still_us；
 *   静止校准 —— cal、cal_start_us、cal_window_us、cal_last_us、cal_has_last、
 *              cal_anchor_acc[3]、cal_mean[6]、cal_m2[6]（Welford 在线统计，
 *              不存采样数组，省 RAM）；
 *   生命周期 —— used（池槽占用）、auto_calibration_started（自动校准只触发一次）、
 *              dev_wdg（任务侧喂狗，超时说明采集任务被卡住）。
 * 语义要点：sequence 只增不清，用于判断缓存是否被刷新过；attitude_reference 每次
 * 重建姿态加一，上层看到变化就必须丢弃旧的相对航向目标；valid=1 才允许 read 发布。
 */
struct bmi088
{
    bmi088_cfg_t cfg;
    bmi088_state_e state;
    bmi088_status_e error;
    bmi088_data_t data;
    float q[4];
    float euler_integral[3];       /* Mahony 积分项，rad/s；吸收未建模的陀螺零偏。 */
    bmi088_euler_t euler;
    uint32_t attitude_time_us;
    uint32_t still_us;             /* 连续静止累计时间，用于静止零偏自学习。 */
    uint32_t attitude_reference;
    uint8_t attitude_ready;
    bmi088_calibration_t cal;
    uint32_t cal_start_us;
    uint32_t cal_window_us;
    uint32_t cal_last_us;
    uint8_t cal_has_last;
    float cal_anchor_acc[3];
    float cal_mean[6];             /* 前三轴 gyro rad/s，后三轴 acc m/s²。 */
    float cal_m2[6];               /* Welford 平方偏差，无采样数组。 */
    float acc_scale;
    float gyr_scale;
    uint32_t wait_start_us;
    uint32_t wait_us;
    uint32_t last_sample_us;
    uint16_t init_step;
    uint8_t used;
    uint8_t valid;
    uint8_t fail_streak;
    uint8_t ok_streak;
    uint8_t auto_calibration_started;
    bsp_dev_wdg_t *dev_wdg;
};

static bmi088_t s_bmi088_pool[BMI088_INSTANCE_MAX];
static const char s_bmi088_wdg_name[] = "BMI088";

/* --------------------------- §C 底层读写钩子 ------------------------------ */
/**
 * @brief 校验一路 BSP SPI 句柄能否被本驱动使用。
 *
 * 未注册、hspi 为空、超时为 0 或超过 BMI088_MAX_TIMEOUT_MS、CS 未配置
 * （BSP_PIN_NONE）或不在 GPIO 表里，都判为不可用。
 *
 * @param[in] bus 待校验的 BSP 实例，允许为 NULL。
 * @return 1 表示可用，0 表示不可用。
 * @note 只读 bus->cfg 和 GPIO 表，不发 SPI、不改任何状态，不阻塞。
 * @warning 超时上限必须在这里卡住：否则一次掉线事务可能把 400 Hz 任务拖死。
 */
static uint8_t bmi088_bus_valid(const bsp_spi_t *bus)
{
    if ((bus == NULL) || (bus->used == 0U) || (bus->cfg.hspi == NULL))
    {
        return 0U;
    }
    if ((bus->cfg.timeout_ms == 0U) ||
        (bus->cfg.timeout_ms > BMI088_MAX_TIMEOUT_MS) ||
        (bus->cfg.cs_pin == BSP_PIN_NONE))
    {
        return 0U;
    }
    return bsp_gpio_is_valid(bus->cfg.cs_pin);
}

/**
 * @brief 判断两路 BSP 是否占用同一个片选。
 *
 * 两个 die 共用总线时 CS 必须不同，否则一次事务会同时选中两颗芯片，读回的
 * 数据是线与结果。
 *
 * @param[in] a 已注册的 BSP 实例，调用方已保证非 NULL。
 * @param[in] b 已注册的 BSP 实例，调用方已保证非 NULL。
 * @return 1 表示同一片选，0 表示不同。
 * @note 只读 cfg，不发 SPI，不阻塞。
 */
static uint8_t bmi088_bus_same_cs(const bsp_spi_t *a, const bsp_spi_t *b)
{
    /* 使用项目命名 GPIO；不直接访问 HAL 引脚/寄存器。 */
    return (a->cfg.cs_pin == b->cfg.cs_pin) ? 1U : 0U;
}

/**
 * @brief 查询两路 SPI 总线是否仍有事务未结束。
 *
 * bsp_spi_is_busy 为 1 说明 HAL 仍占着外设（超时/异常残留），此时贸然发新事务
 * 会破坏别人的 CS 时序。
 *
 * @param[in] dev 驱动实例，不得为 NULL。
 * @return 1 表示忙，0 表示空闲。
 * @note 只读 BSP 状态，不发 SPI，不阻塞。
 */
static uint8_t bmi088_busy(const bmi088_t *dev)
{
    return (uint8_t)((bsp_spi_is_busy(dev->cfg.acc_bus) != 0U) ||
                     (bsp_spi_is_busy(dev->cfg.gyr_bus) != 0U));
}

/**
 * @brief 把两路 CS 都拉回高电平（器件未选中态）。
 *
 * 上电 dummy 事务前和 deinit 时调用；bsp_spi 的整包事务本身也会在结束时拉高
 * CS，这里是"确保总线回到已知空闲态"，防止上一次异常退出把某路 CS 留低、之后
 * 所有事务都读错芯片。
 *
 * @param[in] dev 驱动实例，不得为 NULL。
 * @note 只有两次 GPIO 写，不阻塞、不改实例状态。
 */
static void bmi088_release_cs(bmi088_t *dev)
{
    bsp_spi_cs_high(dev->cfg.acc_bus);
    bsp_spi_cs_high(dev->cfg.gyr_bus);
}

/**
 * @brief 按寄存器地址突发读 1..6 字节，整包一次 SPI 事务完成。
 *
 * 时序：首字节是 reg | 0x80（bit7 为读标志）；BMI088 没有多字节自增位，连续
 * 字节靠时钟顺延，所以地址只发一次。加速度计必须多一个 dummy 字节：它的 SPI
 * 接口在这一个字节期间才切到数据方向，少了它会整体错位一字节（读到的将是
 * 上一字节/无效值），这也是 offset 取 1 或 2 的唯一原因。bsp_spi 在事务内部
 * 自动拉低再拉高 CS。
 *
 * @param[in]  bus    已注册的 BSP 实例。
 * @param[in]  is_acc 非 0 表示加速度计，地址后多 1 个 dummy 字节。
 * @param[in]  reg    寄存器地址，不含读写位。
 * @param[out] data   输出缓冲，非 NULL；失败时内容无意义。
 * @param[in]  len    要读的字节数，1..6。
 * @return BMI088_OK 成功；BMI088_ERR_PARAM 指针/长度非法；BMI088_ERR_IO HAL 事务失败或超时。
 * @note 只写调用方给的 data 缓冲，不动实例状态。
 * @note HAL 同步阻塞，最长 bus->cfg.timeout_ms；事务中途不释放 CS，也不可重入。
 */
static bmi088_status_e bmi088_read_regs(bsp_spi_t *bus, uint8_t is_acc,
                                       uint8_t reg, uint8_t *data, uint8_t len)
{
    uint8_t tx[8] = {0U};
    uint8_t rx[8] = {0U};
    uint8_t offset = (is_acc != 0U) ? 2U : 1U;
    uint8_t i;

    if ((data == NULL) || (len == 0U) || (len > BMI088_DATA_BYTES))
    {
        return BMI088_ERR_PARAM;
    }
    tx[0] = (uint8_t)(reg | BMI088_READ_MASK);
    /* 地址、可选 dummy、数据一次事务完成，不能中途释放 CS。 */
    if (bsp_spi_transmit_receive(bus, tx, rx, (uint16_t)(len + offset)) != 0U)
    {
        return BMI088_ERR_IO;
    }
    for (i = 0U; i < len; i++)
    {
        data[i] = rx[i + offset];
    }
    return BMI088_OK;
}

/**
 * @brief 读一个寄存器并按 mask 比较期望值。
 *
 * 用于上电 ID 校验和配置读回确认。
 *
 * @param[in] bus      已注册的 BSP 实例，含义同 bmi088_read_regs。
 * @param[in] is_acc   非 0 表示加速度计，含义同 bmi088_read_regs。
 * @param[in] reg      寄存器地址，不含读写位。
 * @param[in] expected 期望值。
 * @param[in] mask     参与比较的位：0xFF 整字节比较，其余只比有效配置位。
 * @return BMI088_OK 匹配；BMI088_ERR_IO 读失败；BMI088_ERR_ID reg 为 0x00 且内容
 *         不符；BMI088_ERR_CONFIG 其他寄存器不符。
 * @note 一次同步 SPI 读事务，最长 timeout_ms；不改实例状态。
 */
static bmi088_status_e bmi088_check_reg(bsp_spi_t *bus, uint8_t is_acc,
                                       uint8_t reg, uint8_t expected, uint8_t mask)
{
    uint8_t value = 0U;
    bmi088_status_e st = bmi088_read_regs(bus, is_acc, reg, &value, 1U);
    if (st != BMI088_OK)
    {
        return st;
    }
    if ((uint8_t)(value & mask) != (uint8_t)(expected & mask))
    {
        return (reg == BMI088_REG_ID) ? BMI088_ERR_ID : BMI088_ERR_CONFIG;
    }
    return BMI088_OK;
}

/* ---------------------- 校准与六轴欧拉角解算 ------------------------------
 * 自编 Mahony 型互补滤波（比例 + 积分），重力误差叉积修正角速度；
 * 积分项吸收未建模的陀螺零偏，静止零偏校准只提供初值。
 * 方法参考 Mahony et al., IEEE TAC 2008, DOI:10.1109/TAC.2008.923738。
 * q=[w,x,y,z]：芯片坐标到参考坐标；参考系 +Z 为静止比力方向。
 */
/**
 * @brief 清空姿态解算状态，使下一帧重新建立参考。
 *
 * 四元数、Mahony 积分项、欧拉角缓存、静止计时全部归零，并清 attitude_ready，
 * 下一帧重新用加速度建立参考（yaw 回到 0）。
 *
 * @param[in] dev 驱动实例，调用方保证非 NULL。
 * @note 不发 SPI、不读时钟，不阻塞。
 * @warning 这里不动 attitude_reference，加一发生在 bmi088_attitude_update 重建
 *          姿态时；上层通过 reference_id 变化得知"航向参考已重置"，必须丢弃旧的
 *          相对角度目标。
 */
static void bmi088_attitude_reset(bmi088_t *dev)
{
    dev->attitude_ready = 0U;
    dev->still_us = 0U;
    memset(dev->euler_integral, 0, sizeof(dev->euler_integral));
    memset(&dev->euler, 0, sizeof(dev->euler));
}

/**
 * @brief 判断校准是否正在进行（WAIT_STILL 或 COLLECTING）。
 *
 * 校准只消费成功新帧，不额外增加总线事务、也不阻塞等待。这个判据在多处被复用
 * （暂停姿态解算、拒绝读补偿数据、暂停静止自学习），统一成函数是为了避免各处
 * 的"进行中"定义走样。
 *
 * @param[in] dev 驱动实例，不得为 NULL。
 * @return 1 表示校准正在进行，0 表示 IDLE/DONE/FAILED。
 * @note 只读 cal.state，不阻塞。
 */
static uint8_t bmi088_cal_active(const bmi088_t *dev)
{
    return (uint8_t)((dev->cal.state == BMI088_CAL_WAIT_STILL) ||
                     (dev->cal.state == BMI088_CAL_COLLECTING));
}

/**
 * @brief 作废当前校准窗口并退回 WAIT_STILL，重新等待静止。
 *
 * 仅清候选窗口，不重置整体 cal_start_us，也不改已生效的 bias；反复运动不会无限
 * 延长校准，失败不会丢失上次有效零偏。
 *
 * @param[in,out] dev    驱动实例，不得为 NULL。
 * @param[in]     reason 写入 cal.reason 的原因码（MOTION 或 GAP）。
 * @note 只写实例字段，不发 SPI，不阻塞。
 * @note 副作用：state 退回 WAIT_STILL，samples/progress/cal_has_last/anchor 与
 *       Welford 统计量清零，bias_rad_s 与 bias_valid 保持原值。
 */
static void bmi088_cal_restart(bmi088_t *dev, bmi088_cal_reason_e reason)
{
    dev->cal.state = BMI088_CAL_WAIT_STILL;
    dev->cal.reason = reason;
    dev->cal.samples = 0U;
    dev->cal.progress_percent = 0U;
    dev->cal_has_last = 0U;
    memset(dev->cal_mean, 0, sizeof(dev->cal_mean));
    memset(dev->cal_m2, 0, sizeof(dev->cal_m2));
}

/**
 * @brief 把进行中的校准置为终态 FAILED，并冻结 elapsed_ms 供上层显示。
 *
 * @param[in,out] dev    驱动实例，不得为 NULL。
 * @param[in]     reason 失败原因（TIMEOUT / DATA）。
 * @param[in]     error  关联的采集错误码，写入 cal.sample_error；成功路径保持 OK。
 * @note 不在进行中的话直接返回，所以 DONE/FAILED 不会被二次改写。
 * @note 不碰 bias_rad_s 和 bias_valid（重校准失败仍沿用上次有效零偏），但会复位
 *       姿态，迫使上层重新取参考；只写实例状态，不阻塞。
 */
static void bmi088_cal_fail(bmi088_t *dev, bmi088_cal_reason_e reason,
                            bmi088_status_e error)
{
    if (bmi088_cal_active(dev) == 0U) { return; }
    dev->cal.elapsed_ms = (uint32_t)(bsp_dwt_get_us() - dev->cal_start_us) / 1000U;
    dev->cal.state = BMI088_CAL_FAILED;
    dev->cal.reason = reason;
    dev->cal.sample_error = error;
    /* 失败不覆盖之前成功提交的零偏。 */
    bmi088_attitude_reset(dev);
}

/**
 * @brief 推进校准计时，累计用时达到总超时就把本轮判为失败。
 *
 * 由 bmi088_update 每拍无条件调用，因此即使总线挂了、再也采不到帧，校准也会在
 * 20 s 后确定性地进入 FAILED，而不是永远停在"进行中"把上层卡住。
 *
 * @param[in,out] dev    驱动实例，不得为 NULL。
 * @param[in]     now_us 本次 update 取的 DWT 微秒时基，与 cal_start_us 同一时基，
 *                       用无符号相减比较。
 * @note 刷新 elapsed_ms 后与 BMI088_CAL_TIMEOUT_US 比较；不发 SPI，不阻塞。
 */
static void bmi088_cal_tick(bmi088_t *dev, uint32_t now_us)
{
    if (bmi088_cal_active(dev) == 0U) { return; }
    dev->cal.elapsed_ms = (uint32_t)(now_us - dev->cal_start_us) / 1000U;
    if ((uint32_t)(now_us - dev->cal_start_us) >= BMI088_CAL_TIMEOUT_US)
    {
        bmi088_cal_fail(dev, BMI088_CAL_REASON_TIMEOUT, BMI088_OK);
    }
}

/**
 * @brief 用一帧新数据推进静止校准状态机。
 *
 * 状态流：IDLE --显式 start--> WAIT_STILL --> COLLECTING --> DONE。运动或过大
 * 帧间隔退回 WAIT_STILL 但总超时继续；超时/通信异常进入 FAILED。DONE/FAILED
 * 不自动重试。只用原始角速度估计均值，重校准不减旧零偏。
 *
 * @param[in,out] dev 驱动实例，使用 dev->data 的最新帧（acc m/s²、gyr rad/s、
 *                    timestamp_us µs）；结果写回 cal.state/reason/samples/
 *                    progress_percent/bias_rad_s/bias_valid。
 * @note 纯计算（sqrtf/fabsf），不发 SPI、不阻塞、不改变采样缓存。
 * @note 由 bmi088_sample 在每帧数据发布后调用，所以校准精度受采样率约束
 *       （400 Hz 下 300 帧约 0.75 s，再被 COLLECT_US 的 3 s 下限拉到 3 s 以上）。
 */
static void bmi088_cal_sample(bmi088_t *dev)
{
    float an2 = 0.0f, gn2 = 0.0f, change2 = 0.0f;
    uint32_t now = dev->data.timestamp_us;
    uint32_t span, sample_progress, time_progress;
    uint8_t i;
    bmi088_cal_tick(dev, now);
    if (bmi088_cal_active(dev) == 0U) { return; }
    for (i = 0U; i < BMI088_AXIS_COUNT; i++)
    {
        float a = dev->data.acc_m_s2[i];
        float g = dev->data.gyr_rad_s[i];
        if (!isfinite(a) || !isfinite(g))
        {
            bmi088_cal_fail(dev, BMI088_CAL_REASON_DATA, BMI088_ERR_STATE);
            return;
        }
        an2 += a * a;
        gn2 += g * g;
        change2 += (a - dev->cal_anchor_acc[i]) * (a - dev->cal_anchor_acc[i]);
    }
    /* 三条"还在静止吗"判据，任一不满足就作废当前窗口（不是整轮失败，只是重新等）：
     *   1) |加速度模长 - 1g| 超过 CAL_ACC_TOL_G（10%）→ 有外力/被拿着动；
     *   2) 三轴角速度向量模长超过 CAL_MAX_RATE_DPS（3 dps）→ 在转；
     *   3) 相对窗口起始帧的加速度向量变化超过 CAL_ACC_CHANGE_G（5%）→ 姿态在变。
     * 比较都用平方值，省掉一次开方；g→m/s² 与 dps→rad/s 在这里换算，
     * 保证判据宏保持"工程单位"而不要求调用者自己算。
     */
    if ((fabsf(sqrtf(an2) - BMI088_GRAVITY_M_S2) >
         BMI088_CAL_ACC_TOL_G * BMI088_GRAVITY_M_S2) ||
        (sqrtf(gn2) > BMI088_CAL_MAX_RATE_DPS * BMI088_RAD_PER_DEG) ||
        ((dev->cal_has_last != 0U) &&
         (sqrtf(change2) > BMI088_CAL_ACC_CHANGE_G * BMI088_GRAVITY_M_S2)))
    {
        bmi088_cal_restart(dev, BMI088_CAL_REASON_MOTION);
        return;
    }
    /* 帧间隔超过 CAL_MAX_GAP_US（50 ms）说明中间丢了帧（调度抖动或总线异常），
     * 缓冲里的样本不再连续，作废窗口重等；只清窗口不判整轮失败，总超时照旧推进。
     */
    if ((dev->cal_has_last != 0U) &&
        ((uint32_t)(now - dev->cal_last_us) > BMI088_CAL_MAX_GAP_US))
    {
        bmi088_cal_restart(dev, BMI088_CAL_REASON_GAP);
    }
    /* 本轮第一帧合法样本：记下窗口起点，并把当前加速度存成锚点（第三条判据的基准）。
     * 锚点只在窗口开始时取一次、之后不再更新，这样缓慢的姿态变化才会被检出。
     */
    if (dev->cal_has_last == 0U)
    {
        dev->cal_has_last = 1U;
        dev->cal_window_us = now;
        memcpy(dev->cal_anchor_acc, dev->data.acc_m_s2, sizeof(dev->cal_anchor_acc));
    }
    dev->cal_last_us = now;
    /* 稳定期结束，开始正式累计样本；窗口起点重置为"进入采集"的时刻，
     * 使 COLLECT_US 只统计采集阶段、不把 0.5 s 稳定期算进去。
     */
    if (dev->cal.state == BMI088_CAL_WAIT_STILL)
    {
        if ((uint32_t)(now - dev->cal_window_us) < BMI088_CAL_SETTLE_US) { return; }
        dev->cal.state = BMI088_CAL_COLLECTING;
        dev->cal.reason = BMI088_CAL_REASON_NONE;
        dev->cal_window_us = now;
    }
    /* Welford 在线均值/方差，无采样数组；m2/(n-1) 为样本方差。
     * 与标准差阈值的平方比较，避免额外开平方。
     */
    dev->cal.samples++;
    for (i = 0U; i < 6U; i++)
    {
        float value = (i < 3U) ? dev->data.gyr_rad_s[i] : dev->data.acc_m_s2[i - 3U];
        float delta = value - dev->cal_mean[i];
        float limit = (i < 3U) ? BMI088_CAL_GYR_STD_DPS * BMI088_RAD_PER_DEG :
                                BMI088_CAL_ACC_STD_G * BMI088_GRAVITY_M_S2;
        dev->cal_mean[i] += delta / (float)dev->cal.samples;
        dev->cal_m2[i] += delta * (value - dev->cal_mean[i]);
        if ((dev->cal.samples >= 20U) &&
            (dev->cal_m2[i] > limit * limit * (float)(dev->cal.samples - 1U)))
        {
            bmi088_cal_restart(dev, BMI088_CAL_REASON_MOTION);
            return;
        }
    }
    /* 进度取"帧数"和"时间"两条线的较小值：任一条件落后都不会提前显示 99% 以上；
     * COLLECT_US / 100 把"百分比 → 微秒"的除数先算好，避免每次除法都带大常量。
     * 这里最多给到 99%，100% 只由下面的提交分支写入，语义是"已提交"而非"快好了"。
     */
    span = (uint32_t)(now - dev->cal_window_us);
    sample_progress = dev->cal.samples * 100U / BMI088_CAL_MIN_SAMPLES;
    time_progress = span / (BMI088_CAL_COLLECT_US / 100U);
    if (sample_progress > time_progress) { sample_progress = time_progress; }
    dev->cal.progress_percent = (uint8_t)((sample_progress >= 100U) ? 99U : sample_progress);
    /* 帧数与持续时间同时达标才提交：只看帧数会在调度密集时用极短时间就"标定完"，
     * 只看时间又可能在丢帧时靠极少样本下结论，两者都会把噪声当成零偏。
     * cal_mean[0..2] 就是陀螺三轴的零偏均值（rad/s），直接成为生效零偏。
     */
    if ((dev->cal.samples >= BMI088_CAL_MIN_SAMPLES) && (span >= BMI088_CAL_COLLECT_US))
    {
        memcpy(dev->cal.bias_rad_s, dev->cal_mean, sizeof(dev->cal.bias_rad_s));
        dev->cal.bias_valid = 1U;
        dev->cal.state = BMI088_CAL_DONE;
        dev->cal.reason = BMI088_CAL_REASON_NONE;
        dev->cal.progress_percent = 100U;
        bmi088_attitude_reset(dev);
    }
}

/**
 * @brief 把标量限制在对称区间 [-limit, +limit] 内。
 *
 * 用于限制 Mahony 积分项，避免线加速度或长期偏差导致积分饱和。
 *
 * @param[in] value 待限幅的值。
 * @param[in] limit 正半幅值，区间对称。
 * @return 限幅后的结果。
 * @note 纯标量运算，不阻塞。
 * @warning NaN 会原样穿透（两个比较都为假），调用方须自己先做 isfinite。
 */
static float bmi088_clampf(float value, float limit)
{
    if (value > limit) { return limit; }
    if (value < -limit) { return -limit; }
    return value;
}

/**
 * @brief 静止时在线自学习陀螺零偏（含 yaw 轴）。
 *
 * 只有"三轴角速度模长很小 + 加速度模长约 1 g + 持续静止"同时成立时才更新，
 * 因此真实转动期间冻结，不会把转动学成零偏。6 轴下重力观测不到 yaw 零偏，
 * 这条静止自学习是唯一能在线跟踪 yaw 零偏（含温漂）的途径；显式静止校准此时
 * 只提供初值。
 *
 * @param[in,out] dev           驱动实例，不得为 NULL。
 * @param[in]     acc_norm_m_s2 本帧加速度模长，m/s²。
 * @param[in]     dt            与上一帧的间隔，s，由 DWT 差分得到。
 * @note 纯计算，不发 SPI、不阻塞；直接改 cal.bias_rad_s[3]（rad/s）和
 *       still_us（µs），不改变 cal.state。
 * @warning 自学习会改 bias_rad_s 但不置 bias_valid：没做过显式校准的实例即使
 *          自学习已收敛，read_calibrated 仍返回 STATE；上层要用补偿值必须先
 *          显式启动一次校准。
 */
static void bmi088_autozero_update(bmi088_t *dev, float acc_norm_m_s2, float dt)
{
    /* 57.29578 = 180/π，把 AUTOZERO_GYR_DPS（deg/s）折成 rad/s，与原始数据同单位；
     * 和 bmi088_attitude_update 里的换算常数保持一致，别在这里引入第二个近似值。
     * 注意：自学习会改 bias_rad_s，但不置 bias_valid——没做过显式校准的实例即使
     * 自学习已收敛，read_calibrated 仍返回 STATE。这是有意为之：不把"没标定过"
     * 说成"已标定"，上层若想用补偿值必须先显式启动一次校准。
     */
    const float still_limit = BMI088_AUTOZERO_GYR_DPS / 57.29578f;
    float rx = dev->data.gyr_rad_s[0];
    float ry = dev->data.gyr_rad_s[1];
    float rz = dev->data.gyr_rad_s[2];
    float mag = sqrtf(rx * rx + ry * ry + rz * rz);
    uint8_t still;

    if (bmi088_cal_active(dev) != 0U)
    {
        return;                    /* 显式校准进行中，零偏交给校准状态机。 */
    }
    still = (uint8_t)(isfinite(mag) && (mag < still_limit) &&
                      (fabsf(acc_norm_m_s2 - BMI088_GRAVITY_M_S2) <=
                       BMI088_GRAVITY_M_S2 * BMI088_AUTOZERO_ACC_TOL_G));
    if (still == 0U)
    {
        /* 按时间泄放而不是清零：容忍个别噪声尖峰，不打断静止判定。 */
        uint32_t step = (uint32_t)(dt * 1000000.0f);
        dev->still_us = (dev->still_us > step) ? (dev->still_us - step) : 0U;
        return;
    }
    if (dev->still_us < BMI088_AUTOZERO_HOLD_US)
    {
        dev->still_us += (uint32_t)(dt * 1000000.0f);
        return;
    }
    /* 一阶跟踪：时间常数 1/GAIN，限幅防止把真实转动误学成零偏。 */
    dev->cal.bias_rad_s[0] = bmi088_clampf(
        dev->cal.bias_rad_s[0] + BMI088_AUTOZERO_GAIN * (rx - dev->cal.bias_rad_s[0]) * dt,
        BMI088_AUTOZERO_MAX_RAD_S);
    dev->cal.bias_rad_s[1] = bmi088_clampf(
        dev->cal.bias_rad_s[1] + BMI088_AUTOZERO_GAIN * (ry - dev->cal.bias_rad_s[1]) * dt,
        BMI088_AUTOZERO_MAX_RAD_S);
    dev->cal.bias_rad_s[2] = bmi088_clampf(
        dev->cal.bias_rad_s[2] + BMI088_AUTOZERO_GAIN * (rz - dev->cal.bias_rad_s[2]) * dt,
        BMI088_AUTOZERO_MAX_RAD_S);
}

/**
 * @brief 用一帧新数据推进 Mahony 姿态解算并更新欧拉角缓存。
 *
 * 还没建立参考时用加速度一次算出初始 roll/pitch；之后按常角速度增量做四元数
 * 积分，并用重力方向做比例（KP）+ 积分（KI）修正，每帧归一化后按 ZYX 反解
 * 欧拉角。
 *
 * @param[in,out] dev 驱动实例；输入是 dev->data（acc m/s²、gyr rad/s、
 *                    timestamp_us µs）与 cal.bias_rad_s，输出 q[4]、
 *                    euler_integral[3]、euler.*、attitude_time_us。
 * @note 纯浮点运算（含 sqrtf/atan2f/asinf），不发 SPI、不读时钟。
 * @note 数据非法或四元数退化时只复位姿态，不发布新欧拉角。
 * @note 每个成功新帧最多调用一次：先减零偏，再修正与积分；校准进行中由调用方跳过。
 * @note 未校准时 bias 为 0，所以角度仍可用，只是会带零偏漂移；原始缓存保持不变。
 * @warning reference_id 变化即表示参考被重建，上层必须重新处理相对航向目标。
 */
static void bmi088_attitude_update(bmi088_t *dev)
{
    float ax = dev->data.acc_m_s2[0];
    float ay = dev->data.acc_m_s2[1];
    float az = dev->data.acc_m_s2[2];
    float gx = dev->data.gyr_rad_s[0] - dev->cal.bias_rad_s[0];
    float gy = dev->data.gyr_rad_s[1] - dev->cal.bias_rad_s[1];
    float gz = dev->data.gyr_rad_s[2] - dev->cal.bias_rad_s[2];
    float an = sqrtf(ax * ax + ay * ay + az * az);
    float w, x, y, z, norm, sin_pitch;
    uint32_t dt_us = (uint32_t)(dev->data.timestamp_us - dev->attitude_time_us);
    /* 加速度幅值门限：只有 0.8~1.2 g 才认为"这个方向就是重力"。
     * 超出说明有明显的线加速度（加速、碰撞），拿它当重力会把姿态拽歪，
     * 所以这一帧只积分陀螺、不做重力修正（acc_ok=0 时下游会跳过修正）。
     */
    uint8_t acc_ok = (uint8_t)(isfinite(an) &&
        an >= BMI088_GRAVITY_M_S2 * BMI088_EULER_ACC_MIN_G &&
        an <= BMI088_GRAVITY_M_S2 * BMI088_EULER_ACC_MAX_G);

    if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz))
    {
        bmi088_attitude_reset(dev);
        return;
    }
    if ((dev->attitude_ready != 0U) &&
        ((dt_us == 0U) || (dt_us > BMI088_EULER_MAX_DT_US)))
    {
        /* 不用当前角速度补积分缺失时间；重新建立参考，yaw 从零开始。 */
        bmi088_attitude_reset(dev);
    }
    if (dev->attitude_ready == 0U)
    {
        float roll, pitch, cr, sr, cp, sp;
        if (acc_ok == 0U) { return; }
        /* 由重力方向反解初始倾角：roll=atan2(ay,az)，pitch=atan2(-ax,|ay,az|)，
         * 对应 ZYX 分解 R=Rz(yaw)*Ry(pitch)*Rx(roll) 且 yaw 固定取 0。四个分量按
         * 半角公式直接展开，省掉一次四元数乘法；yaw 不参与，所以每次重建航向都归零。
         * 首帧要求接近静止：幅值门限识别不了"匀速直线运动"，这时算出的倾角会偏。
         */
        roll = atan2f(ay, az);
        pitch = atan2f(-ax, sqrtf(ay * ay + az * az));
        cr = cosf(0.5f * roll); sr = sinf(0.5f * roll);
        cp = cosf(0.5f * pitch); sp = sinf(0.5f * pitch);
        dev->q[0] = cr * cp; dev->q[1] = sr * cp;
        dev->q[2] = cr * sp; dev->q[3] = -sr * sp;
        dev->attitude_reference++;
        dev->attitude_ready = 1U;
    }
    else
    {
        float dt = (float)dt_us * 0.000001f;
        float rate, half_angle, factor, dw, dx, dy, dz;
        w = dev->q[0]; x = dev->q[1]; y = dev->q[2]; z = dev->q[3];
        /* 静止时自学习零偏（含 yaw），随后用更新后的零偏重算角速度。 */
        bmi088_autozero_update(dev, an, dt);
        gx = dev->data.gyr_rad_s[0] - dev->cal.bias_rad_s[0];
        gy = dev->data.gyr_rad_s[1] - dev->cal.bias_rad_s[1];
        gz = dev->data.gyr_rad_s[2] - dev->cal.bias_rad_s[2];
        if (acc_ok != 0U)
        {
            float vx = 2.0f * (x * z - w * y);
            float vy = 2.0f * (w * x + y * z);
            float vz = w * w - x * x - y * y + z * z;
            float ex, ey, ez;
            ax /= an; ay /= an; az /= an;
            /* 估计重力方向与实测方向的叉积，就是要"转回去"的角速度误差。 */
            ex = ay * vz - az * vy;
            ey = az * vx - ax * vz;
            ez = ax * vy - ay * vx;
            /* 积分项吸收静态零偏与温漂：误差长期存在时累积成固定修正量。
             * 限幅防止长时间线加速度导致积分饱和；acc 无效时不更新即冻结。
             * 只有重力可用时，绕重力轴（yaw）旋转不改变重力方向 → ez 恒为 0，
             * 该轴零偏不可观测；若也积分只会把噪声积成假角速度，故强制清零。 */
            dev->euler_integral[0] = bmi088_clampf(
                dev->euler_integral[0] + BMI088_EULER_KI * ex * dt, BMI088_EULER_INTEGRAL_MAX);
            dev->euler_integral[1] = bmi088_clampf(
                dev->euler_integral[1] + BMI088_EULER_KI * ey * dt, BMI088_EULER_INTEGRAL_MAX);
            dev->euler_integral[2] = 0.0f;
            gx += dev->euler_integral[0] + BMI088_EULER_KP * ex;
            gy += dev->euler_integral[1] + BMI088_EULER_KP * ey;
            gz += BMI088_EULER_KP * ez;
        }
        /* 常角速度增量四元数，避免将机体系角速度直接当欧拉角速度。 */
        rate = sqrtf(gx * gx + gy * gy + gz * gz);
        half_angle = 0.5f * rate * dt;
        /* rate→0 时 sin(θ/2)/rate 是 0/0，改用一阶极限 dt/2；阈值 1e-6 rad/s 远低于
         * 噪声底，实际只在"完全静止且零偏已减净"的那一帧命中，作用是消除除零。
         */
        factor = (rate > 0.000001f) ? sinf(half_angle) / rate : 0.5f * dt;
        dw = cosf(half_angle); dx = gx * factor; dy = gy * factor; dz = gz * factor;
        dev->q[0] = w * dw - x * dx - y * dy - z * dz;
        dev->q[1] = w * dx + x * dw + y * dz - z * dy;
        dev->q[2] = w * dy - x * dz + y * dw + z * dx;
        dev->q[3] = w * dz + x * dy - y * dx + z * dw;
    }
    w = dev->q[0]; x = dev->q[1]; y = dev->q[2]; z = dev->q[3];
    /* 每帧都归一化：累乘会让四元数慢慢偏离单位长度，不归一化的话姿态相当于被
     * "缩放"，解出来的角度随时间产生系统偏差；norm 过小或非有限说明已数值发散，
     * 只能复位重建，不能拿它继续积分。
     */
    norm = sqrtf(w * w + x * x + y * y + z * z);
    if (!isfinite(norm) || (norm < 0.000001f))
    {
        bmi088_attitude_reset(dev);
        return;
    }
    w /= norm; x /= norm; y /= norm; z /= norm;
    dev->q[0] = w; dev->q[1] = x; dev->q[2] = y; dev->q[3] = z;
    dev->attitude_time_us = dev->data.timestamp_us;
    /* ZYX 欧拉角反解：pitch=asin(-r31) 先算并夹到 [-1,1]，防浮点误差越界让 asinf
     * 返回 NaN；roll/yaw 用 atan2 天然落在 (-180,180]，再把 +180 折成 -180，
     * 统一成左闭右开 [-180,180)，与头文件约定一致。
     * 57.295779513f = 180/π：这里出去的就是"度"，上层不要再转一次。
     * |sin_pitch| > 0.999（约 ±87.4°）标记万向锁：此附近 roll 与 yaw 不可分开解释。
     */
    sin_pitch = 2.0f * (w * y - z * x);
    if (sin_pitch > 1.0f) { sin_pitch = 1.0f; }
    if (sin_pitch < -1.0f) { sin_pitch = -1.0f; }
    dev->euler.roll_deg = atan2f(2.0f * (w * x + y * z),
                               1.0f - 2.0f * (x * x + y * y)) * 57.295779513f;
    dev->euler.pitch_deg = asinf(sin_pitch) * 57.295779513f;
    dev->euler.yaw_deg = atan2f(2.0f * (w * z + x * y),
                              1.0f - 2.0f * (y * y + z * z)) * 57.295779513f;
    if (dev->euler.roll_deg >= 180.0f) { dev->euler.roll_deg -= 360.0f; }
    if (dev->euler.yaw_deg >= 180.0f) { dev->euler.yaw_deg -= 360.0f; }
    dev->euler.timestamp_us = dev->data.timestamp_us;
    dev->euler.sequence = dev->data.sequence;
    dev->euler.reference_id = dev->attitude_reference;
    dev->euler.acc_correction_used = acc_ok;
    dev->euler.near_gimbal_lock = (uint8_t)(fabsf(sin_pitch) > 0.999f);
}


/**
 * @brief 把软件状态机复位到 ST_INIT，并设置首步 50 ms 等待。
 *
 * 清测量有效位、错误码、连续成功/失败计数与步进下标；首步等待 50 ms 是为了等
 * 上电/重试后的电源与振荡器稳定。首次硬件动作留给 update：它会先确认总线空闲，
 * 避免抢占别的设备的事务。
 *
 * @param[in,out] dev 驱动实例，不得为 NULL。
 * @note 只读一次 DWT 计数器，不碰 CS、不发 SPI、不阻塞。
 */
static void bmi088_begin_init(bmi088_t *dev)
{
    bmi088_attitude_reset(dev);
    dev->state = ST_INIT;
    dev->error = BMI088_ERR_STATE;
    dev->valid = 0U;
    dev->fail_streak = 0U;
    dev->ok_streak = 0U;
    dev->init_step = 0U;
    dev->wait_start_us = bsp_dwt_get_us();
    dev->wait_us = BMI088_WAIT_50MS_US;
    /* 不操作 CS：首次 update 确认总线空闲后再执行硬件序列。 */
}

/**
 * @brief 统一失败收口：清有效缓存、复位姿态并累计失败次数。
 *
 * 必要时把校准判为 DATA 失败；初始化阶段失败或连续失败达到
 * BMI088_OFFLINE_LIMIT 就转 ST_OFFLINE，并把下次尝试推迟 BMI088_RETRY_US
 * （0.5 s 低频重试，避免掉线时每 2.5 ms 刷一次总线把 CPU 拖满）。
 *
 * @param[in,out] dev          驱动实例，不得为 NULL。
 * @param[in]     st           错误码，写入 error 后由 read 原样报给上层。
 * @param[in]     initializing 非 0 表示初始化阶段的失败，这种情况一次就离线，
 *                             不必等去抖。
 * @note 只改实例字段，不阻塞。
 * @note fail_streak 饱和在 255，不会回绕成"零失败"。
 */
static void bmi088_mark_fail(bmi088_t *dev, bmi088_status_e st, uint8_t initializing)
{
    bmi088_attitude_reset(dev);
    bmi088_cal_fail(dev, BMI088_CAL_REASON_DATA, st);
    dev->error = st;
    dev->valid = 0U;
    dev->ok_streak = 0U;
    if (dev->fail_streak < 255U)
    {
        dev->fail_streak++;
    }
    if ((initializing != 0U) || (dev->fail_streak >= BMI088_OFFLINE_LIMIT))
    {
        dev->state = ST_OFFLINE;
        dev->wait_start_us = bsp_dwt_get_us();
        dev->wait_us = BMI088_RETRY_US;
    }
    /* BSP 自动 CS 事务在失败时也拉高；BUSY 时不碰他人正在使用的 CS。 */
}

/**
 * @brief 执行初始化序列表 s_init_steps 里的当前一步。
 *
 * 先把 cfg 中的量程叠加到"写/校验"值上，再按 op 分派到加速度 dummy 读、写
 * 寄存器、或读回校验。步进（init_step++）和步间等待由调用方 bmi088_update
 * 负责，本函数只做动作。
 *
 * @param[in,out] dev 驱动实例；init_step 为表下标，cfg 提供量程。
 * @return BMI088_OK；BMI088_ERR_IO 事务失败；BMI088_ERR_ID/BMI088_ERR_CONFIG
 *         读回不符；BMI088_ERR_STATE 未知的 op（表写坏了才会到这里）。
 * @note 一笔同步 SPI 事务，最长 bus->cfg.timeout_ms。
 */
static bmi088_status_e bmi088_init_step(bmi088_t *dev)
{
    const bmi088_step_t *step = &s_init_steps[dev->init_step];
    uint8_t value = step->value;
    uint8_t dummy = 0U;
    bsp_spi_t *bus;
    uint8_t is_acc;

    if ((step->op == OP_ACC_WRITE) || (step->op == OP_ACC_CHECK))
    {
        if (step->reg == BMI088_ACC_RANGE)
        {
            value = (uint8_t)dev->cfg.acc_range;
        }
    }
    if ((step->op == OP_GYR_WRITE) || (step->op == OP_GYR_CHECK))
    {
        if (step->reg == BMI088_GYR_RANGE)
        {
            value = (uint8_t)dev->cfg.gyr_range;
        }
    }
    switch (step->op)
    {
        case OP_ACC_DUMMY:
            bmi088_release_cs(dev);
            return bmi088_read_regs(dev->cfg.acc_bus, 1U, BMI088_REG_ID, &dummy, 1U);
        case OP_ACC_WRITE:
        case OP_GYR_WRITE:
            bus = (step->op == OP_ACC_WRITE) ? dev->cfg.acc_bus : dev->cfg.gyr_bus;
            return (bsp_spi_write_reg(bus, step->reg, value) == 0U) ?
                    BMI088_OK : BMI088_ERR_IO;
        case OP_ACC_CHECK:
        case OP_GYR_CHECK:
            is_acc = (step->op == OP_ACC_CHECK) ? 1U : 0U;
            bus = (is_acc != 0U) ? dev->cfg.acc_bus : dev->cfg.gyr_bus;
            return bmi088_check_reg(bus, is_acc, step->reg, value, step->mask);
        default:
            return BMI088_ERR_STATE;
    }
}

/**
 * @brief 把 2 字节小端原始计数值转成有符号 16 位。
 *
 * BMI088 每个轴的输出寄存器是"低字节在前、高字节在后"，所以 raw[0] 是低位。
 *
 * @param[in] raw 指向 2 字节小端数据，调用方保证有效。
 * @return 补码解释后的计数值，范围 -32768..32767。
 * @note 纯计算，不阻塞。
 * @note 0x8000/65536 手写展开补码，是为了避免 uint16_t→int16_t 的实现相关转换
 *       （C 标准里超出 int16_t 范围时是实现定义的），换编译器不会改行为。
 */
static int16_t bmi088_decode_le(const uint8_t *raw)
{
    uint16_t value = (uint16_t)((uint16_t)raw[0] | ((uint16_t)raw[1] << 8U));
    /* 显式展开补码，避免超范围 uint16_t -> int16_t 的实现相关转换。 */
    int32_t signed_value = (value >= 0x8000U) ? ((int32_t)value - 65536L) : (int32_t)value;
    return (int16_t)signed_value;
}

/**
 * @brief 采一帧原始数据，换算成物理量并发布到缓存。
 *
 * 2 次 ID 校验 + 2 次 6 字节数据读，四步全部成功才换算并发布；任何一步失败都
 * 不解算、不发布半帧。串行读两路，不是同一时刻的测量；时间戳取全部读完之后的
 * DWT，略偏晚。
 *
 * @param[in,out] dev 驱动实例，不得为 NULL。
 * @return BMI088_OK；BMI088_ERR_IO 事务失败/超时；BMI088_ERR_ID 器件不在或回错 ID。
 * @note 最多 4 笔同步 SPI 事务，最坏约 4 * timeout_ms；不重试、不补偿。
 * @note 成功时更新 data（acc m/s²、gyr rad/s、timestamp_us、sequence），然后
 *       推进静止校准；只有在没有进行中的校准时才推进姿态解算（校准期间姿态
 *       暂停发布，避免拿未标定的零偏算出一段假航向）。
 */
static bmi088_status_e bmi088_sample(bmi088_t *dev)
{
    uint8_t acc_raw[BMI088_DATA_BYTES];
    uint8_t gyr_raw[BMI088_DATA_BYTES];
    uint8_t i;
    bmi088_status_e st;

    /* SPI 没有 ACK：仅 HAL_OK 不能证明器件仍在。
     * 每帧核对两个 ID，避免断线读到全 0/FF 却被当作有效测量。
     */
    st = bmi088_check_reg(dev->cfg.acc_bus, 1U, BMI088_REG_ID, BMI088_ACC_ID, BMI088_BYTE_MASK);
    if (st != BMI088_OK) { return st; }
    st = bmi088_check_reg(dev->cfg.gyr_bus, 0U, BMI088_REG_ID, BMI088_GYR_ID, BMI088_BYTE_MASK);
    if (st != BMI088_OK) { return st; }
    st = bmi088_read_regs(dev->cfg.acc_bus, 1U, BMI088_ACC_DATA, acc_raw, BMI088_DATA_BYTES);
    if (st != BMI088_OK) { return st; }
    st = bmi088_read_regs(dev->cfg.gyr_bus, 0U, BMI088_GYR_DATA, gyr_raw, BMI088_DATA_BYTES);
    if (st != BMI088_OK) { return st; }

    /* 两路全部成功才发布；任何一步失败都不解算、不发布半帧。
     * 数据寄存器是 X/Y/Z 各 2 字节连续排列，按 i*2 取小端；乘的是 init 时算好的
     * 每 LSB 系数（m/s² 或 rad/s per LSB），换算不散落在采样路径里。
     */
    for (i = 0U; i < BMI088_AXIS_COUNT; i++)
    {
        dev->data.acc_m_s2[i] = (float)bmi088_decode_le(&acc_raw[i * 2U]) * dev->acc_scale;
        dev->data.gyr_rad_s[i] = (float)bmi088_decode_le(&gyr_raw[i * 2U]) * dev->gyr_scale;
    }
    dev->data.timestamp_us = bsp_dwt_get_us();
    dev->data.sequence++;
    bmi088_cal_sample(dev);
    if (bmi088_cal_active(dev) == 0U) { bmi088_attitude_update(dev); }
    return BMI088_OK;
}

/* --------------------------- 对外初始化接口 ------------------------------ */
/**
 * @brief 创建实例并启动初始化序列，后续由 update 完成复位、校验和配置。
 *
 * 详细约定见 BMI088.h。步骤：校验 → 遍历池（同配置复用原句柄，避免把正在工作
 * 的器件打回复位）→ 分配槽位 → 按量程算 LSB 系数 → 注册看门狗 → 状态机置
 * ST_INIT。
 *
 * @param[in] cfg 非 NULL；两路 BSP 已注册且 hspi 相同、CS 不同且有效，量程在
 *                枚举范围内。
 * @return 池中槽位句柄；参数非法 / 池满 / 资源被别的实例占用时返回 NULL。
 * @retval NULL 校验失败、池已满，或资源与别的实例冲突
 * @note 不发 SPI、不等待硬件，只做校验和系数计算。
 * @note 返回非 NULL 只表示"初始化已排队"，器件是否在线要等 update 走完
 *       s_init_steps 并用 bmi088_is_online 确认。
 */
bmi088_t *bmi088_init(const bmi088_cfg_t *cfg)
{
    uint32_t i;
    bmi088_t *dev = NULL;

    if (cfg == NULL)
    {
        return NULL;
    }
    if ((bmi088_bus_valid(cfg->acc_bus) == 0U) || (bmi088_bus_valid(cfg->gyr_bus) == 0U) ||
        (cfg->acc_bus->cfg.hspi != cfg->gyr_bus->cfg.hspi) ||
        (bmi088_bus_same_cs(cfg->acc_bus, cfg->gyr_bus) != 0U) ||
        ((uint32_t)cfg->acc_range > (uint32_t)BMI088_ACC_RANGE_24G) ||
        ((uint32_t)cfg->gyr_range > (uint32_t)BMI088_GYR_RANGE_125_DPS))
    {
        return NULL;
    }
    for (i = 0U; i < BMI088_INSTANCE_MAX; i++)
    {
        bmi088_t *current = &s_bmi088_pool[i];
        if (current->used == 0U)
        {
            if (dev == NULL) { dev = current; }
            continue;
        }
        if ((current->cfg.acc_bus == cfg->acc_bus) &&
            (current->cfg.gyr_bus == cfg->gyr_bus) &&
            (current->cfg.acc_range == cfg->acc_range) &&
            (current->cfg.gyr_range == cfg->gyr_range))
        {
            return current;
        }
        /* 不同 BSP 句柄也可能重复注册同一 CS；四种交叉占用都拒绝。 */
        if ((bmi088_bus_same_cs(current->cfg.acc_bus, cfg->acc_bus) != 0U) ||
            (bmi088_bus_same_cs(current->cfg.acc_bus, cfg->gyr_bus) != 0U) ||
            (bmi088_bus_same_cs(current->cfg.gyr_bus, cfg->acc_bus) != 0U) ||
            (bmi088_bus_same_cs(current->cfg.gyr_bus, cfg->gyr_bus) != 0U))
        {
            return NULL;
        }
    }
    if (dev == NULL)
    {
        return NULL;
    }
    memset(dev, 0, sizeof(*dev));
    dev->cfg = *cfg;
    dev->used = 1U;
    /* LSB→物理量换算系数只在这里算一次：
     *   acc = 量程(g) × 9.81 / 32768  → m/s²/LSB（3 g 档约 0.898 mm/s²/LSB）
     *   gyr = 量程(dps) × π/180 / 32768 → rad/s/LSB
     * 一次性算好丢给采样路径，是为了让 400 Hz 那条路径只剩乘加，不带分支和除法。
     */
    dev->acc_scale = s_acc_range_g[(uint32_t)cfg->acc_range] *
                     BMI088_GRAVITY_M_S2 / BMI088_COUNTS_PER_FULL_SCALE;
    dev->gyr_scale = s_gyr_range_dps[(uint32_t)cfg->gyr_range] *
                     BMI088_RAD_PER_DEG / BMI088_COUNTS_PER_FULL_SCALE;
    if (cfg->watchdog_enable != 0U)
    {
        static const bsp_dev_wdg_cfg_t wdg_cfg = {
            .name = s_bmi088_wdg_name,
            .timeout_ms = BMI088_DEV_WDG_TIMEOUT_MS,
        };

        dev->dev_wdg = bsp_dev_wdg_register(&wdg_cfg);
        if (dev->dev_wdg == NULL)
        {
            memset(dev, 0, sizeof(*dev));
            return NULL;
        }
    }
    bmi088_begin_init(dev);
    return dev;
}

/* --------------------------- §D 周期状态机 -------------------------------- */
/**
 * @brief 每周期推进一次软件状态机：初始化、采集、校准和姿态解算。
 *
 * 先按 now_us 推进校准计时，再按状态分派；连续失败离线后低频重试初始化。
 * 只有距上次成功采样 ≥ 2500 µs 才采，且跳过错过的整周期、不补采——补采会让
 * 一次抖动变成连续多笔事务，把延迟越拖越大。
 *
 * @param[in,out] dev init 返回的句柄；NULL 或未 used 立即返回（方便上层不做空
 *                    判断地周期调用）。
 * @note 失败不靠返回值上报，而是写进 dev->error，由 is_online/get_error 查。
 * @note 阻塞最多一笔初始化事务或一次采样事务（4 笔 SPI），最坏 4 × timeout_ms。
 * @note 必须按 BMI088_PERIOD_US 的节奏周期调用；同一实例不要在中断与线程里并发
 *       调用，模块整体不加锁，只靠 bsp_spi_is_busy 判断总线是否被别人占用。
 * @warning 在 ISR 或 1 kHz 控制环里调用会因同步 SPI 阻塞而破坏采样节拍。
 */
void bmi088_update(bmi088_t *dev)
{
    uint32_t now_us;
    bmi088_status_e st;

    if ((dev == NULL) || (dev->used == 0U))
    {
        return;
    }
    now_us = bsp_dwt_get_us();
    bmi088_cal_tick(dev, now_us);
    if (dev->state == ST_OFFLINE)
    {
        /* 掉线期间只做低频重试：到点重新排队整条初始化序列（含上电等待）,
         * 不在这里读状态寄存器，避免器件没电时每周期都在总线上超时。
         * 用无符号差分比较，DWT 计数回绕也不会算错。
         */
        if ((uint32_t)(now_us - dev->wait_start_us) >= dev->wait_us)
        {
            bmi088_begin_init(dev);
        }
        return;
    }
    if (dev->state == ST_INIT)
    {
        /* 步间等待没到就直接返回：所有"手册要求等 N ms"的地方都靠这条门控兑现，
         * 所以函数里没有任何阻塞延时，也就必须按周期被反复调用才能走完序列。
         */
        if ((uint32_t)(now_us - dev->wait_start_us) < dev->wait_us)
        {
            return;
        }
        if (bmi088_busy(dev) != 0U)
        {
            bmi088_mark_fail(dev, BMI088_ERR_BUSY, 1U);
            return;
        }
        if (dev->init_step >= (sizeof(s_init_steps) / sizeof(s_init_steps[0])))
        {
            dev->state = ST_CONFIRM;
            dev->last_sample_us = now_us;
            return;
        }
        st = bmi088_init_step(dev);
        if (st != BMI088_OK)
        {
            bmi088_mark_fail(dev, st, 1U);
            return;
        }
        dev->wait_us = s_init_steps[dev->init_step].wait_us;
        dev->wait_start_us = bsp_dwt_get_us(); /* 从事务完成起计时，保证最小等待。 */
        dev->init_step++;
        return;
    }

    if ((uint32_t)(now_us - dev->last_sample_us) < BMI088_PERIOD_US)
    {
        return;
    }
    /* 跳过错过的周期，不突发补采；周期门控不累计当前函数执行时间。
     * 用"减去整周期数再对齐到栅格"而不是 last=now：采样率严格跟随 2.5 ms，
     * 任务抖动只体现为偶尔漏一帧，不会累积成频率漂移。
     */
    dev->last_sample_us += ((uint32_t)(now_us - dev->last_sample_us) /
                            BMI088_PERIOD_US) * BMI088_PERIOD_US;
    if (bmi088_busy(dev) != 0U)
    {
        bmi088_mark_fail(dev, BMI088_ERR_BUSY, 0U);
        return;
    }
    st = bmi088_sample(dev);
    if (st != BMI088_OK)
    {
        bmi088_mark_fail(dev, st, 0U);
        return;
    }
    dev->fail_streak = 0U;
    /* 连续成功计数到 BMI088_RECOVER_LIMIT 才把 valid 置 1：
     * 单帧成功不足以证明器件稳定（线缆接触、复位瞬间都可能偶然成功一次），
     * 让上层拿到的第一帧数据就已经过了去抖。
     */
    if (dev->ok_streak < BMI088_RECOVER_LIMIT)
    {
        dev->ok_streak++;
    }
    if (dev->ok_streak >= BMI088_RECOVER_LIMIT)
    {
        dev->state = ST_READY;
    }
    dev->valid = (dev->state == ST_READY) ? 1U : 0U;
    dev->error = (dev->valid != 0U) ? BMI088_OK : BMI088_ERR_STATE;
    if (dev->valid != 0U)
    {
        /* 第一次稳定就自动起一次静止校准（保持静止才能成功）；只尝试一次，
         * 失败后由上层决定是否手动重启，避免在运动中反复自动重启。
         */
        if ((dev->cfg.calibration_enable != 0U) &&
            (dev->auto_calibration_started == 0U))
        {
            dev->auto_calibration_started = 1U;
            (void)bmi088_start_gyro_calibration(dev);
        }
        /* 只有真正采到有效数据才喂狗：数据停止更新时让看门狗去发现。 */
        bsp_dev_wdg_kick(dev->dev_wdg);
    }
}

/**
 * @brief 取最新一帧原始数据（未减零偏）的副本。
 *
 * @param[in]  dev  有效句柄；NULL 或未 used 返回 BMI088_ERR_PARAM。
 * @param[out] data 输出缓冲，非 NULL，会被整块覆盖；单位 acc m/s²、gyr rad/s、
 *                  timestamp_us µs、sequence 递增计数。
 * @return BMI088_OK；实例自身的错误码（离线/IO/ID）表示最近一次更新失败。
 * @retval BMI088_OK 数据有效
 * @retval BMI088_ERR_PARAM 指针空或实例未 used
 * @retval BMI088_ERR_STATE 尚未有效
 * @retval BMI088_ERR_STALE 距上次成功采样超过 BMI088_STALE_US
 * @note 只读内存 + 一次 DWT，不发 SPI、不刷新数据、不阻塞。
 * @note 数据新鲜度由调用方用 timestamp_us 判断；STALE 只是"明显过期"的兜底。
 */
bmi088_status_e bmi088_read(const bmi088_t *dev, bmi088_data_t *data)
{
    if ((dev == NULL) || (data == NULL))
    {
        if (data != NULL) { memset(data, 0, sizeof(*data)); }
        return BMI088_ERR_PARAM;
    }
    memset(data, 0, sizeof(*data));
    if (dev->used == 0U)
    {
        return BMI088_ERR_PARAM;
    }
    if (dev->valid == 0U)
    {
        return (dev->error != BMI088_OK) ? dev->error : BMI088_ERR_STATE;
    }
    if ((uint32_t)(bsp_dwt_get_us() - dev->data.timestamp_us) > BMI088_STALE_US)
    {
        return BMI088_ERR_STALE;
    }
    *data = dev->data;
    return BMI088_OK;
}

/**
 * @brief 取最新姿态角（度）缓存，roll/pitch/yaw 大致在 [-180,180)。
 *
 * @param[in]  dev   有效驱动句柄。
 * @param[out] euler 输出缓冲，非 NULL，先整体清零再填。
 * @return 读取结果；raw 读取的错误码原样透传。
 * @retval BMI088_OK 有效
 * @retval BMI088_ERR_PARAM 指针非法
 * @retval BMI088_ERR_BUSY 校准进行中，姿态暂停更新
 * @retval BMI088_ERR_STATE 参考尚未建立，或该帧姿态还没跟上最新数据
 * @note 不阻塞、不发 SPI、不积分。
 * @note attitude_ready==0 说明刚复位/断帧，此时不接受 yaw；sequence 不等就拒。
 * @warning 这是"相对开机姿态"的航向，reference_id 一变 yaw 就重新从 0 起算。
 */
bmi088_status_e bmi088_read_euler(const bmi088_t *dev, bmi088_euler_t *euler)
{
    bmi088_data_t raw;
    bmi088_status_e st;
    if (euler == NULL) { return BMI088_ERR_PARAM; }
    memset(euler, 0, sizeof(*euler));
    st = bmi088_read(dev, &raw);
    if (st != BMI088_OK) { return st; }
    if (bmi088_cal_active(dev) != 0U) { return BMI088_ERR_BUSY; }
    if ((dev->attitude_ready == 0U) || (dev->euler.sequence != raw.sequence))
    {
        return BMI088_ERR_STATE;
    }
    *euler = dev->euler;
    return BMI088_OK;
}

/**
 * @brief 取最新四元数姿态缓存（单位四元数，w 为标量部）。
 *
 * @param[in]  dev  有效驱动句柄。
 * @param[out] quat 输出缓冲，非 NULL，先整体清零再填。
 * @return 读取结果；raw 读取的错误码原样透传。
 * @retval BMI088_OK 有效
 * @retval BMI088_ERR_PARAM 指针非法
 * @retval BMI088_ERR_BUSY 校准进行中，姿态暂停更新
 * @retval BMI088_ERR_STATE 参考尚未建立，或该帧姿态还没跟上最新数据
 * @note 不阻塞、不发 SPI、不积分。
 * @note 与 read_euler 共用 dev->euler.sequence 作为"姿态已跟上该帧"的判据，
 *       所以两者成功时序号/时间戳一致；四元数在 attitude_update 里每帧归一化。
 * @warning dev->q 在 reset 时不被清零（只清 attitude_ready），因此 attitude_ready
 *          的判据不能省，否则复位后会拷出一份过期姿态。
 */
bmi088_status_e bmi088_read_quaternion(const bmi088_t *dev, bmi088_quat_t *quat)
{
    bmi088_data_t raw;
    bmi088_status_e st;
    if (quat == NULL) { return BMI088_ERR_PARAM; }
    memset(quat, 0, sizeof(*quat));
    st = bmi088_read(dev, &raw);
    if (st != BMI088_OK) { return st; }
    if (bmi088_cal_active(dev) != 0U) { return BMI088_ERR_BUSY; }
    if ((dev->attitude_ready == 0U) || (dev->euler.sequence != raw.sequence))
    {
        return BMI088_ERR_STATE;
    }
    quat->w = dev->q[0];
    quat->x = dev->q[1];
    quat->y = dev->q[2];
    quat->z = dev->q[3];
    quat->timestamp_us = dev->euler.timestamp_us;
    quat->sequence = dev->euler.sequence;
    quat->reference_id = dev->euler.reference_id;
    return BMI088_OK;
}


/**
 * @brief 查询是否处于 ST_READY（已连续成功、valid 已置位）。
 *
 * @param[in] dev 可为 NULL。
 * @return 在线标志。
 * @retval 1 在线
 * @retval 0 离线、初始化中，或句柄无效
 * @note 只看状态，不探总线——真正探活由 update 完成；不阻塞。
 */
uint8_t bmi088_is_online(const bmi088_t *dev)
{
    if ((dev == NULL) || (dev->used == 0U))
    {
        return 0U;
    }
    return (dev->state == ST_READY) ? 1U : 0U;
}

/**
 * @brief 取最近的错误码快照。
 *
 * 离线原因、IO/ID 失败、或初始化中被置的 STATE 都由这里读出。与 is_online
 * 配合使用：在线时它一般为 OK，离线时用来区分"是总线错还是 ID 错"。
 *
 * @param[in] dev 可为 NULL。
 * @return 最近一次的错误码；句柄无效返回 BMI088_ERR_PARAM。
 * @note 只读实例字段，不阻塞。
 */
bmi088_status_e bmi088_get_error(const bmi088_t *dev)
{
    if ((dev == NULL) || (dev->used == 0U))
    {
        return BMI088_ERR_PARAM;
    }
    return dev->error;
}

/**
 * @brief 释放实例：注销看门狗、归还 CS、整块清零槽位。
 *
 * 下次 init 会重新走 ST_INIT。
 *
 * @param[in,out] dev 驱动实例。
 * @return 释放结果。
 * @retval BMI088_OK 已释放
 * @retval BMI088_ERR_PARAM 空指针或未 used
 * @retval BMI088_ERR_BUSY 总线正被占用，此时不释放，免得把别人的事务连 CS 一起打断
 * @note 不阻塞。
 * @warning 不发送任何寄存器复位/掉电命令——器件仍保持在当前量程上运行，重新
 *          init 会把它再完整配置一遍；释放后旧指针不得继续使用。
 */
bmi088_status_e bmi088_deinit(bmi088_t *dev)
{
    if ((dev == NULL) || (dev->used == 0U))
    {
        return BMI088_ERR_PARAM;
    }
    if (bmi088_busy(dev) != 0U)
    {
        return BMI088_ERR_BUSY;
    }
    bmi088_release_cs(dev);
    bsp_dev_wdg_unregister(dev->dev_wdg);
    memset(dev, 0, sizeof(*dev));
    return BMI088_OK;
}

/* --------------------------- 静止校准对外接口 ---------------------------- */
/**
 * @brief 显式启动一次静止三轴陀螺零偏校准。
 *
 * OK 仅为请求被接受；失败不覆盖既有校准状态。不内置预热等待、串口输出、自动
 * 重试或 Flash 保存策略。
 *
 * @param[in,out] dev 驱动实例，不得为 NULL。
 * @return 启动结果；raw 读取失败的错误码原样透传。
 * @retval BMI088_OK 校准已排队
 * @retval BMI088_ERR_PARAM 参数非法
 * @retval BMI088_ERR_BUSY 已有一次校准在跑
 * @retval BMI088_ERR_CONFIG 编译期判据被改成非法值
 * @note 无额外阻塞，内部只调 bmi088_read 取一次"当前数据是否可用"。
 * @note 副作用：重置校准窗口与进度、复位姿态（因为零偏即将改变，旧航向不再
 *       可比）；之后必须保持静止到 WAIT_STILL+COLLECTING 走完，样本由
 *       bmi088_update 喂入。
 * @warning 运动过程中调用不会报错，只会在采集阶段被判"不静止"而失败。
 */
bmi088_status_e bmi088_start_gyro_calibration(bmi088_t *dev)
{
    bmi088_data_t raw;
    bmi088_status_e st;
    if ((dev == NULL) || (dev->used == 0U)) { return BMI088_ERR_PARAM; }
    if (bmi088_cal_active(dev) != 0U) { return BMI088_ERR_BUSY; }
    if (!isfinite(BMI088_CAL_MAX_RATE_DPS) || !(BMI088_CAL_MAX_RATE_DPS > 0.0f) ||
        !isfinite(BMI088_CAL_ACC_TOL_G) || !(BMI088_CAL_ACC_TOL_G > 0.0f) ||
        !(BMI088_CAL_ACC_TOL_G < 1.0f) ||
        !isfinite(BMI088_CAL_ACC_CHANGE_G) || !(BMI088_CAL_ACC_CHANGE_G > 0.0f) ||
        !isfinite(BMI088_CAL_GYR_STD_DPS) || !(BMI088_CAL_GYR_STD_DPS > 0.0f) ||
        !isfinite(BMI088_CAL_ACC_STD_G) || !(BMI088_CAL_ACC_STD_G > 0.0f))
    {
        return BMI088_ERR_CONFIG;
    }
    st = bmi088_read(dev, &raw);
    if (st != BMI088_OK) { return st; }
    dev->cal_start_us = bsp_dwt_get_us();
    dev->cal.elapsed_ms = 0U;
    dev->cal.sample_error = BMI088_OK;
    bmi088_cal_restart(dev, BMI088_CAL_REASON_NONE);
    bmi088_attitude_reset(dev);
    return BMI088_OK;
}

/**
 * @brief 读取校准快照：状态、进度、已提交的零偏与失败原因。
 *
 * 数据全部来自 dev->cal。
 *
 * @param[in]  dev  驱动实例。
 * @param[out] info 输出缓冲，非 NULL，先清零再覆盖。
 * @return 查询结果。
 * @retval BMI088_OK 查询成功
 * @retval BMI088_ERR_PARAM 指针空或句柄无效
 * @note 只读，不会启动或中断校准；要发起校准请调 bmi088_start_gyro_calibration。
 * @note 不阻塞。
 */
bmi088_status_e bmi088_get_calibration(const bmi088_t *dev, bmi088_calibration_t *info)
{
    if (info == NULL) { return BMI088_ERR_PARAM; }
    memset(info, 0, sizeof(*info));
    if ((dev == NULL) || (dev->used == 0U)) { return BMI088_ERR_PARAM; }
    *info = dev->cal;
    return BMI088_OK;
}

/**
 * @brief 读一帧并减去已提交的零偏：加速度原样透传，只改角速度。
 *
 * 角速度单位 rad/s；先经 bmi088_read 判定新鲜度，再逐轴相减。
 *
 * @param[in]  dev  驱动实例。
 * @param[out] data 输出缓冲，非 NULL；失败时整体清零，避免上层误用半改的数据。
 * @return bmi088_read 的错误码，或下列状态码。
 * @retval BMI088_OK 补偿数据有效
 * @retval BMI088_ERR_BUSY 校准中，没有可信零偏
 * @retval BMI088_ERR_STATE bias_valid==0，即从未校准成功（自学习收敛也不算，
 *         理由见 autozero 注释）
 * @note 不发 SPI、不阻塞。
 * @note 典型用途：需要"已去零偏的角速度"做外部积分，但不需要模块内部欧拉角。
 */
bmi088_status_e bmi088_read_calibrated(const bmi088_t *dev, bmi088_data_t *data)
{
    bmi088_status_e st = bmi088_read(dev, data);
    uint8_t i;
    if (st != BMI088_OK) { return st; }
    if ((bmi088_cal_active(dev) != 0U) || (dev->cal.bias_valid == 0U))
    {
        memset(data, 0, sizeof(*data));
        return (bmi088_cal_active(dev) != 0U) ? BMI088_ERR_BUSY : BMI088_ERR_STATE;
    }
    for (i = 0U; i < BMI088_AXIS_COUNT; i++)
    {
        data->gyr_rad_s[i] -= dev->cal.bias_rad_s[i];
    }
    return BMI088_OK;
}

关于 armorDetect.py:
在部署到 Jetson 中后需要对模型进行量化 目前的方案是 INT16


11.20
1. 在发射弹丸的时候要考虑空气阻力和重力影响
>> 到时候把算法放到 track.py 中

2. 若这一时刻的炮口正在向左移动(上一时刻识别到的整车在左边) 但同时整车在向右移动 他们的相对加速度就很大了 怎么办?
>> 现在算法的逻辑是解算装甲板相对于炮台坐标系的位姿 缺点是没有考虑已方车的自身旋转 在某一时刻两车间可能会产生很大的速度差导致EKF不准确, 新方案如下:

armor   | 装甲板
camera  | 相机坐标系
imu     | IMU 坐标系
vehicle | 整车坐标系
gimbal  | 炮口坐标系

                               (1) R_camera2imu/T_camera2imu                            (2) R_imu2vehicle/T_imu2vehicle
R_armor2camera/T_armor2camera ———————————————————————————————> R_armor2imu/T_armor2imu —————————————————————————————————>


                                 (3) R_vehicle2gimbal/T_vehicle2gimbal
R_armor2vehicle/T_armor2vehicle ———————————————————————————————————————> R_armor2gimbal/T_armor2gimbal

0) cv2.solvePnP() 获得装甲板在相机坐标系下的位姿
1) 将相机坐标系转换为 IMU 坐标系
*采集数据: 相机与 IMU 的空间关系 R_camera2imu/T_camera2imu*
2) 将 IMU 坐标系转换为整车坐标系, 该坐标系包含己方车的云台旋转
*计算数据: 电控传入 IMU 四元数, 通过四元数计算出 R_imu2vehicle; IMU 坐标系原点在整车坐标系中的位置 T_imu2vehicle 见下 # 部分*
3) 装甲板在整车坐标系下的位姿经过 EKF 处理后, 将整车坐标系转换回炮口坐标系
*采集数据: 整车坐标系原点在炮口坐标系中的位置 T_vehicle2gimbal; 计算数据: 整车坐标系到炮口坐标系的旋转 R_vehicle2gimbal 见下 # 部分*
4) 根据 R_armor2gimbal 计算 yaw_gimbal2armor; 根据 T_armor2gimbal 提供的距离参数, 基于装甲板安装规定的 15°, 考虑上弹丸在运动过程中所受的重力与空气阻力, 计算 pitch_gimbal2armor

# T_imu2vehicle = - R_imu2vehicle @ T_vehicle2imu
# 其中 T_vehicle2imu 为固定参数, 采集数据即可获得

# R_vehicle2gimbal = R_imu2gimbal @ R_vehicle2imu
# 其中 R_imu2gimbal 为固定参数, 采集数据即可获得; R_vehicle2imu = R_imu2vehicle.T (转置)

3. 对于装甲板位姿解算的结果: 一个透视四边形 有时候会有两种(也可能多种?)视角结果的
>> 有两个方案解决:
A(目前使用): 使用 cv2.solvePnPGeneric() 返回多个结果 再通过朝向判断哪个结果最正确
风险: 当两解的重投影误差非常接近时(远距离小目标) 选出来的解可能帧间跳变 yaw 会在两个值之间闪

B: 同济开源在使用的 不采用解算出来的 R_armor2camera 直接写定一个范围(度°) 通过遍历这个范围来获得正确的旋转
代价: 计算量很大 并且代码复杂程度大 依赖装甲板安装时规定的 15°

4. 四元数顺序与坐标转换方向(是 imu -> vehicle 还是 vehicle -> imu)
>> 四元数顺序是 w x y z, 坐标转换方向是 imu -> vehicle

5. 当装甲板正对着己方车时 yaw 规定为 0° 对应的整车坐标系 vehicle 的 x 轴指向敌方 也就是己方车前进的方向


11.25
1. 装甲板的安装是有规定固定角度的 ——— 15° 这个角度可以用在哪里?
>> 1) 在 11.20 中的 3.B 方案中需要提供这个角度, 作为该方案暴力选举的目标
   2) pitch_gimbal2armor 需要基于这个角度做修正


11.26
1. 华农战队采用异步处理 "异步/同步"不同于"串行/并行"的功能 "串行/并行"是对子脚本的操作 "异步/同步"是对传输结果的操作
>> 可借鉴


11.27
1. IMU 坐标系的坐标轴如何规定?
>> 拟板安装
   视角: IMU 在板子上方, Type-C 充电口正对自己
   x 轴: 向前 | y 轴: 向左 | z 轴: 向上

   云台安装(到时候再做一次实测验证)
   视角: 云台后方, 同发射方向
   x 轴: 向后 | y 轴: 向左 | z 轴: 向下

   # 实际上, R_imu2vehicle = R_ref2vehicle @ R_chip2ref, 四元数计算获得的是 R_chip2ref
   # chip 是 IMU 在运动过程中旋转了的坐标系, 会随着 IMU 的旋转而旋转
   # ref 是 IMU 在上电瞬间根据其位置自拟的坐标系, 也就是 IMU 的标准坐标系, 不会随着 IMU 的旋转而旋转
   # R_chip2ref 将 IMU 在运动过程中的旋转扭正回标准状态


11.29
1. R_ref2vehicle 需要在上电时进行一次标定, BMI088/calibrate.py 为标定脚本
>> 1) 在 Windows 端的 PowerShell 调用 BMI088/calibrate_run.ps1 执行标定
   2) 在 Linux 端的 bash 调用 BMI088/calibrate_run.sh 执行标定


12.2
1. 相机内参矩阵 CAMERA_MATRIX 与畸变参数 DISTORTION_COEFFS 的标定程序位于 src/Camera/
>> 在 Windows 端的 PowerShell 调用 BMI088/calibrate_run.ps1 执行标定
// ============================================================================
// test_aim_e2e.cpp —— 端到端瞄准精度: 旧瞄准(当前观测板位置) vs 新 aim_pipeline
//   3 m 小陀螺 2/8/14 rad/s; 帧龄 30 ms; v0=0(只补帧龄) 与 v0=25(帧龄+飞时+重力)
// 编译(在 cpp/ 下): g++ -std=c++17 -O2 -Iinclude tests/test_aim_e2e.cpp src/tracker.cpp src/aim.cpp -o /tmp/aim_e2e
// ============================================================================
#include "common.h"
#include "tracker.h"
#include "aim.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
using namespace armor;
// 端到端: 小陀螺目标 + 帧龄/延迟 + 飞行时间; 对比 "旧瞄准(当前观测板位置)" vs "新瞄准管线"
// 场景: 3m, 目标中心(3,0), 自转 omega, 半径 R; 模拟观测最正对相机的板(即主控要打的那块正对相机的板)
int main(){
  for (double om : {2.0, 8.0, 14.0}) {
    for (double v0 : {0.0, 25.0}) {
      ArmorTracker tr; const double cx=3.0,cy=0.0,cz=-0.1,R=0.3; double t=0,ang=0;
      std::mt19937 rng(7); std::normal_distribution<double> nd(0,1);
      double e_old=0, e_new=0; int n=0;
      for (int k=0;k<300;++k){
        t+=0.033; ang+=om*0.033;
        // 最正对相机的板: 板法线朝向相机(朝向 -x, 即 yaw≈180°)
        int best=0; double bd=1e9;
        for(int id=0;id<4;++id){ double f=std::fabs(wrap_angle(ang+id*PI/2-PI)); if(f<bd){bd=f;best=id;} }
        double a=ang+best*PI/2;
        Vec3 pos(cx+R*std::cos(a), R*std::sin(a), cz); pos += Vec3(0.004*nd(rng),0.004*nd(rng),0.003*nd(rng));
        std::vector<Detection> dets(1); dets[0].position=pos; dets[0].yaw=wrap_angle(a+0.01*nd(rng)); dets[0].error_px=0.8;
        const TrackResult* r=tr.update(t,dets);
        if(!r||k<150) continue;
        const double lat = 0.030;  // 帧龄30ms + 处理延迟0ms(这里只测帧龄部分)
        // 真值: 目标板(此刻正对相机的板 best)在 "lat + fly" 后的位置
        double fly0 = (v0>0)? 3.0/v0 : 0.0;
        double T = lat + fly0;
        // 真值: 板 best 在 T 后位置(板随目标以 om 旋转); 命中点还要算重力下坠(向下)
        double a1 = a + om*T;
        Vec3 gt(cx+R*std::cos(a1), R*std::sin(a1), cz + 0.5*9.80665*T*T);
        // 旧: 直接瞄当前观测板位置
        Vec3 old_t = pos;
        double eo = std::fabs(wrap_angle(std::atan2(old_t[1],old_t[0]) - std::atan2(gt[1],gt[0])));
        double po = std::fabs(std::atan2(-old_t[2], std::hypot(old_t[0],old_t[1])) - std::atan2(-gt[2], std::hypot(gt[0],gt[1])));
        // 新: aim_pipeline
        std::array<double,4> q={1,0,0,0};
        double yd,pd,fly,rng2;
        bool ok = aim_pipeline(*r, tr, q, lat, v0, 9.80665, 0.0, 0.0, yd, pd, fly, rng2);
        // 新管线输出的 target 角度: 直接拿 aim 结果; 与真值比, 需要当前云台(朝前 yaw=0) => 目标角 = yd+(当前角)
        // 当前云台朝前: current_yaw=0,current_pitch=0 (q=单位), 所以 yd,pd 就是目标的瞄准角
        // 真值的 "角度增量": 相对朝前
        double gt_yaw = std::atan2(gt[1], gt[0]);
        double gt_pitch = std::atan2(-gt[2], std::hypot(gt[0],gt[1]));
        double en = ok? std::fabs(wrap_angle(yd - gt_yaw)) : 9.9;
        double pn = ok? std::fabs(pd - gt_pitch) : 9.9;
        e_old += std::hypot(eo, po); e_new += std::hypot(en, pn); n++;
      }
      printf("om=%4.1f v0=%4.0f  旧瞄准误差(角度) %.3f°  新管线 %.3f°  提升 %.1fx\n",
             om, v0, e_old/n*RAD2DEG, e_new/n*RAD2DEG, (e_old/n)/(e_new/n+1e-12));
    }
  }
}

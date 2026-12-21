// ============================================================================
// test_mixed_motion.cpp —— 复合机动: 小陀螺 8 → 急停 → 反向 4 rad/s
//   对比新 aim_pipeline 与旧瞄准(当前观测板位置)的平均/最大角度误差
// 编译(在 cpp/ 下): g++ -std=c++17 -O2 -Iinclude tests/test_mixed_motion.cpp src/tracker.cpp src/aim.cpp -o /tmp/mixed
// ============================================================================
#include "common.h"
#include "tracker.h"
#include "aim.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
using namespace armor;
// 端到端: 目标做 "小陀螺 + 平移 + 急停" 复合机动, 统计 1s 内 开火判定命中时的真实偏差
int main(){
  // 场景: 0~1s 小陀螺 8rad/s + vy 0.5; 1~1.5s 突然停下(急停); 1.5~2.5s 反向小陀螺 4rad/s
  ArmorTracker tr; const double cx=3.0,cy=0.2,cz=-0.1,R=0.3; double t=0,ang=0,y=cy;
  std::mt19937 g(7); std::normal_distribution<double> nd(0,1);
  double e_pipe=0, e_old=0; int n=0; double maxe=0, maxo=0;
  for(int k=0;k<200;++k){ t+=0.033;
    double om = (k<100)? 8.0 : (k<145? 0.0 : 4.0);
    double vy = (k<100)? 0.5 : (k<145 ? 0.0 : -0.3);
    ang += om*0.033; y += vy*0.033;
    int best=0; double bd=1e9;
    for(int id=0;id<4;++id){ double f=std::fabs(wrap_angle(ang+id*PI/2-PI)); if(f<bd){bd=f;best=id;} }
    double a=ang+best*PI/2;
    Vec3 pos(cx+R*std::cos(a), y+R*std::sin(a), cz); pos += Vec3(0.004*nd(g),0.004*nd(g),0.003*nd(g));
    std::vector<Detection> dets(1); dets[0].position=pos; dets[0].yaw=wrap_angle(a+0.01*nd(g)); dets[0].error_px=0.8;
    const TrackResult* r=tr.update(t,dets);
    if(!r||k<150) continue;
    double lat=0.030, v0=25.0, T=lat+3.0/v0;
    double a1=a+om*T, gy=y+vy*T+R*std::sin(a1), gx=cx+R*std::cos(a1);
    Vec3 gt(gx,gy,cz+0.5*9.80665*T*T);
    std::array<double,4> q={1,0,0,0};
    double yd,pd,fly,rng2;
    aim_pipeline(*r, tr, q, lat, v0, 9.80665, 0.0, 0.0, yd, pd, fly, rng2);
    double gyaw=std::atan2(gt[1],gt[0]), gpitch=std::atan2(-gt[2],std::hypot(gt[0],gt[1]));
    double ep=std::hypot(wrap_angle(yd-gyaw), pd-gpitch);
    double eo=std::hypot(wrap_angle(std::atan2(pos[1],pos[0])-gyaw), std::atan2(-pos[2],std::hypot(pos[0],pos[1]))-gpitch);
    e_pipe+=ep; e_old+=eo; n++; if(ep>maxe) maxe=ep; if(eo>maxo) maxo=eo;
  }
  printf("复合机动(小陀螺8->急停->反向4): 新管线平均 %.3f° (max %.3f°)  旧瞄准平均 %.3f° (max %.3f°)\n",
    e_pipe/n*RAD2DEG, maxe*RAD2DEG, e_old/n*RAD2DEG, maxo*RAD2DEG);
}

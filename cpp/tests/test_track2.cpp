#include "common.h"
#include "tracker.h"
#include "aim.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
using namespace armor;
int main(){
  std::printf("=== 帧龄补偿: 小陀螺 8rad/s, 0.1s 后位置误差(瞄准偏差) ===\n");
  ArmorTracker tr; const double cx=3.0,cy=0.2,cz=-0.1,R=0.3,omega=8.0; double t=0,ang=0,y=cy;
  std::mt19937 rng(7); std::normal_distribution<double> nd(0,1);
  double e0=0,e_lat=0,e_base=0; int n=0;
  for(int k=0;k<260;++k){ t+=0.033; ang+=omega*0.033; y+=0.5*0.033;
    int best=0; double bd=1e9;
    for(int id=0;id<4;++id){ double f=std::fabs(wrap_angle(ang+id*PI/2-PI)); if(f<bd){bd=f;best=id;} }
    double a=ang+best*PI/2;
    Vec3 pos = Vec3(cx+R*std::cos(a), y+R*std::sin(a), cz)+Vec3(0.004*nd(rng),0.004*nd(rng),0.003*nd(rng));
    std::vector<Detection> dets(1); dets[0].position=pos; dets[0].yaw=wrap_angle(a+0.01*nd(rng)); dets[0].error_px=0.8;
    const TrackResult* r=tr.update(t,dets); if(!r||k<150) continue;
    double lat=0.03; double a1=a+omega*lat;
    Vec3 gt(cx+R*std::cos(a1), y+0.5*lat+R*std::sin(a1), cz);
    Vec3 p0=tr.predict_position(-1,0.0);           // 不补偿(帧时刻位置)
    Vec3 pl=tr.predict_position(-1,lat);           // 帧龄补偿
    e0+=std::fabs(wrap_angle(std::atan2(p0[1],p0[0])-std::atan2(gt[1],gt[0])));
    e_lat+=std::fabs(wrap_angle(std::atan2(pl[1],pl[0])-std::atan2(gt[1],gt[0])));
    n++;
  }
  printf("帧龄 30ms: 不补偿 %.3f° -> 补偿 %.3f° (3m 约 %.1fmm)\n", e0/n*RAD2DEG, e_lat/n*RAD2DEG, e_lat/n*3.0*1000.0);
  std::printf("\n=== 丢目标/遮挡: 60 帧观测 -> 停 15 帧(0.5s) -> 恢复 ===\n");
  {
    ArmorTracker tr2; double t2=0, ang2=0; int nulls=0, ok_before=0, ok_after=0;
    for(int k=0;k<120;++k){ t2+=0.033; ang2+=2.0*0.033;
      std::vector<Detection> dets;
      if(k<60 || k>=75){ double a=ang2; Detection d; d.position=Vec3(cx+R*std::cos(a), cy+R*std::sin(a), cz); d.yaw=wrap_angle(a); d.error_px=0.8; dets.push_back(d); }
      const TrackResult* r=tr2.update(t2,dets);
      if(k>=60&&k<75){ if(!r) nulls++; }
      if(k<60&&r) ok_before++;
      if(k>=75&&r) ok_after++;
    }
    std::printf("遮挡前 ok=%d/60, 遮挡期返回空=%d/15, 恢复后 ok=%d/45\n", ok_before, nulls, ok_after);
  }
  return 0;
}

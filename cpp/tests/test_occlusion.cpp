// ============================================================================
// test_occlusion.cpp —— 遮挡时长扫描: 停 N 帧(33 ms/帧)后恢复, 看恢复后前 5 帧位置误差
// 场景: spin2+平移0.5 / spin8 / 纯平移1.5; 遮挡超过 LOST_TIMEOUT_S(0.3s) 会 reset
// 编译(在 cpp/ 下): g++ -std=c++17 -O2 -Iinclude tests/test_occlusion.cpp src/tracker.cpp src/aim.cpp -o /tmp/occlusion
// ============================================================================
#include "common.h"
#include "tracker.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
using namespace armor;
// 遮挡时长扫描: drop N 帧(0.033s/帧) 恢复后 N 帧内的位置误差
int main(){
  int drops[] = {3, 5, 8, 10, 13, 16, 20, 25};
  for (int di = 0; di < 8; ++di) {
    int drop = drops[di];
    // 三个场景
    const char* names[] = {"spin2+tr0.5", "spin8", "spin2->? "};
    double oms[] = {2.0, 8.0, 0.0}; double vys[] = {0.5, 0.0, 1.5};
    for (int si = 0; si < 3; ++si) {
      ArmorTracker tr; const double cx=3.0,cy=0.2,cz=-0.1,R=0.3; double t=0,ang=0,y=cy;
      std::mt19937 rng(7); std::normal_distribution<double> nd(0,1);
      double rec_err[5]; int recn=0; int nulls=0; int total=0;
      for (int k = 0; k < 40+drop+40; ++k) {
        t += 0.033; ang += oms[si]*0.033; y += vys[si]*0.033;
        std::vector<Detection> dets;
        bool blocked = (k >= 40 && k < 40+drop);
        if (!blocked) {
          Detection d;
          d.position = Vec3(cx+R*std::cos(ang), y+R*std::sin(ang), cz) + Vec3(0.004*nd(rng),0.004*nd(rng),0.003*nd(rng));
          d.yaw = wrap_angle(ang + 0.01*nd(rng)); d.error_px = 0.8;
          dets.push_back(d);
        }
        const TrackResult* r = tr.update(t, dets);
        if (blocked) { if (!r) nulls++; continue; }
        if (k >= 40+drop) {
          int j = k - (40+drop);
          if (j < 5) {
            Vec3 gt(cx+R*std::cos(ang), y+R*std::sin(ang), cz);
            Vec3 st = r ? tr.state_position(r->matched_id) : Vec3::Zero();
            rec_err[recn++] = r ? std::hypot(st[0]-gt[0], st[1]-gt[1]) : 9.99;
          }
          total++;
        }
      }
      printf("drop=%2d(%.2fs) %-11s null=%2d/%2d  恢复后首5帧位置误差:", drop, drop*0.033, names[si], nulls, drop);
      for (int j=0;j<recn;++j) printf(" %.3f", rec_err[j]);
      printf("\n");
    }
  }
}

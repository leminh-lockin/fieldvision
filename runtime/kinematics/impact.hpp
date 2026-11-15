// Per-track kinematics, candidate triggers and scoring. Port of prototype/headimpact/impact.py.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <set>

#include "common/config.hpp"
#include "common/types.hpp"
#include "kinematics/smoother.hpp"

namespace hi {
std::string score(const Candidate& c, const Thresholds& thr);
std::map<int, std::optional<int>> proximity(const std::map<int, Box>& boxes, double k_widths);

class TrackKinematics {
 public:
  TrackKinematics(std::string camera, int track_id, double fps, const Thresholds& thr,
                  const SmootherParams& sp, double max_omega);
  void add(int64_t k, int64_t t_ns, const Box& box, const PoseResult* pose, bool prox,
           std::optional<int> other);
  void finish();
  std::vector<Candidate> evaluate(bool done = false);
  int64_t last_k() const { return last_k_; }
  std::function<void(int track, int64_t t0, int64_t t1, const Quat&, const Vec3&)> on_omega;

 private:
  struct F {
    int64_t t_ns;
    Box box;
    bool pose_valid = false, prox = false, smoothed = false;
    int n_tags = 0;
    std::vector<int> tag_ids;
    std::optional<int> other;
    std::optional<Quat> q;
    std::optional<Vec3> w;
  };
  struct M {
    std::optional<double> w, dw, dv;
    bool prox = false, known = false;
    int unknown_run = 0;
    std::optional<int> other;
  };
  bool ready(int64_t k) const;
  M metric(int64_t k) const;
  std::vector<std::string> triggers(const M& m, bool prev_prox) const;
  Candidate close(int64_t k_dec);
  void absorb(const std::vector<SmoothedSample>& s);

  std::string camera_;
  int track_id_;
  double fps_;
  const Thresholds& thr_;
  FixedLagSmoother sm_;
  double max_w_;
  std::map<int64_t, F> fr_;
  std::map<int64_t, int64_t> t2k_;
  std::map<int64_t, M> met_;
  std::optional<int64_t> eval_k_;
  int64_t last_k_ = -1, smoothed_k_ = -1;
  int n_d_, n_fit_, n_ex_, n_win_, n_post_;
  bool done_ = false;
  struct Open {
    int64_t k0;
    std::set<std::string> trig;
  };
  std::optional<Open> open_;
  std::optional<int> helmet_id_;
};

class KinematicsEngine {
 public:
  KinematicsEngine(std::string camera, double fps, const Thresholds& thr, const SmootherParams& sp,
                   double max_omega);
  std::vector<Candidate> update(int64_t t_ns, const std::map<int, Box>& boxes,
                                const std::map<int, PoseResult>& poses);
  std::vector<Candidate> finish();
  std::function<void(int track, int64_t t0, int64_t t1, const Quat&, const Vec3&)> on_omega;

 private:
  std::string camera_;
  double fps_;
  const Thresholds& thr_;
  SmootherParams sp_;
  double max_w_;
  int64_t k_ = -1;
  std::map<int, std::unique_ptr<TrackKinematics>> tracks_;
};
}  // namespace hi

// ESKF on SO(3) x R^3 (constant angular velocity) + fixed-lag RTS smoother.
// Port of prototype/headimpact/smoother.py; same equations, same parameters.
#pragma once
#include <deque>
#include <optional>
#include <vector>

#include "common/quat.hpp"

namespace hi {
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;

struct SmootherParams {
  double lag_s = 0.25, fps = 120, accel_psd = 1e3, maneuver_nis = 16, maneuver_scale = 400,
         omega0_sigma = 20, max_bridge_s = 0.025, gap_reset_s = 0.25;
};

struct SmoothedSample {
  double t = 0;
  std::optional<Quat> q;  // empty = orientation unknown
  Vec3 w = Vec3::Zero();
  double sigma_w = 0;
  bool measured = false;
  int segment = -1;
};

struct FilterStep {
  double t;
  bool measured;
  Quat q_f;
  Vec3 w_f;
  Mat6 P_f;
  Quat q_p;
  Vec3 w_p;
  Mat6 P_p, F;
  int segment;
};

class FixedLagSmoother {
 public:
  explicit FixedLagSmoother(const SmootherParams& p);
  // Advance to t (s) with an optional orientation measurement (covariance R, rad^2).
  std::vector<SmoothedSample> push(double t, const std::optional<Quat>& q, const Mat3& R);
  std::vector<SmoothedSample> flush();

 private:
  bool step(double t, const std::optional<Quat>& q, const Mat3& R);  // false: no filter yet
  Mat6 Q(double dt, double scale) const;
  std::vector<SmoothedSample> finalize(const std::vector<FilterStep>& steps, size_t n_out);
  SmootherParams p_;
  int lag_n_;
  std::deque<FilterStep> steps_;
  std::deque<double> t_meas_;
  int segment_ = -1;
  std::optional<double> last_meas_t_;
  double emitted_t_ = -1e300;
};
}  // namespace hi

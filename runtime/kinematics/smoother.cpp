#include "kinematics/smoother.hpp"

#include <algorithm>
#include <cmath>

namespace hi {
FixedLagSmoother::FixedLagSmoother(const SmootherParams& p)
    : p_(p), lag_n_(std::max(1, int(std::lround(p.lag_s * p.fps)))) {}

Mat6 FixedLagSmoother::Q(double dt, double scale) const {
  const double q = p_.accel_psd * scale;
  Mat6 m = Mat6::Zero();
  const Mat3 I = Mat3::Identity();
  m.topLeftCorner<3, 3>() = q * dt * dt * dt / 3 * I;
  m.topRightCorner<3, 3>() = q * dt * dt / 2 * I;
  m.bottomLeftCorner<3, 3>() = q * dt * dt / 2 * I;
  m.bottomRightCorner<3, 3>() = q * dt * I;
  return m;
}

bool FixedLagSmoother::step(double t, const std::optional<Quat>& qm, const Mat3& R) {
  if (steps_.empty() || (last_meas_t_ && t - *last_meas_t_ > p_.gap_reset_s)) {
    if (!qm) return false;
    qcheck(*qm);
    ++segment_;
    FilterStep s;
    s.t = t;
    s.measured = true;
    s.q_f = s.q_p = *qm;
    s.w_f = s.w_p = Vec3::Zero();
    s.P_f = Mat6::Zero();
    s.P_f.topLeftCorner<3, 3>() = R;
    s.P_f.bottomRightCorner<3, 3>() = Mat3::Identity() * p_.omega0_sigma * p_.omega0_sigma;
    s.P_p = s.P_f;
    s.F = Mat6::Identity();
    s.segment = segment_;
    steps_.push_back(s);
    last_meas_t_ = t;
    t_meas_.push_back(t);
    return true;
  }
  const FilterStep& last = steps_.back();
  const double dt = t - last.t;
  if (dt <= 0) throw std::invalid_argument("non-increasing timestamps");
  FilterStep s;
  s.t = t;
  s.segment = segment_;
  s.F = Mat6::Identity();
  s.F.topLeftCorner<3, 3>() = qexp(last.w_f * dt).toRotationMatrix().transpose();
  s.F.topRightCorner<3, 3>() = Mat3::Identity() * dt;
  s.q_p = (last.q_f * qexp(last.w_f * dt)).normalized();
  s.w_p = last.w_f;
  s.P_p = s.F * last.P_f * s.F.transpose() + Q(dt, 1.0);
  s.q_f = s.q_p;
  s.w_f = s.w_p;
  s.P_f = s.P_p;
  s.measured = false;
  if (qm) {
    qcheck(*qm);
    const Vec3 r = qlog(s.q_p.conjugate() * *qm);
    Mat3 S = s.P_p.topLeftCorner<3, 3>() + R;
    const double nis = r.dot(S.ldlt().solve(r));
    if (nis > p_.maneuver_nis) {
      s.P_p = s.F * last.P_f * s.F.transpose() + Q(dt, p_.maneuver_scale);
      S = s.P_p.topLeftCorner<3, 3>() + R;
    }
    const Eigen::Matrix<double, 6, 3> K = s.P_p.leftCols<3>() * S.inverse();
    const Vec6 dx = K * r;
    s.q_f = (s.q_p * qexp(dx.head<3>())).normalized();
    s.w_f = s.w_p + dx.tail<3>();
    Mat6 IKH = Mat6::Identity();
    IKH.leftCols<3>() -= K;
    s.P_f = IKH * s.P_p * IKH.transpose() + K * R * K.transpose();
    s.measured = true;
    last_meas_t_ = t;
    t_meas_.push_back(t);
  }
  steps_.push_back(s);
  while (int(steps_.size()) > lag_n_ + 2) steps_.pop_front();
  while (t_meas_.size() > size_t(lag_n_ * 4 + 8)) t_meas_.pop_front();
  return true;
}

// Backward RTS over `steps` (one segment, consecutive); emits the first n_out as final.
std::vector<SmoothedSample> FixedLagSmoother::finalize(const std::vector<FilterStep>& st, size_t n_out) {
  const size_t n = st.size();
  std::vector<Quat> qs(n);
  std::vector<Vec3> ws(n);
  std::vector<Mat6> Ps(n);
  qs[n - 1] = st[n - 1].q_f, ws[n - 1] = st[n - 1].w_f, Ps[n - 1] = st[n - 1].P_f;
  for (int k = int(n) - 2; k >= 0; --k) {
    const FilterStep &a = st[k], &b = st[k + 1];
    const Mat6 G = a.P_f * b.F.transpose() * b.P_p.inverse();
    Vec6 d;
    d.head<3>() = qlog(b.q_p.conjugate() * qs[k + 1]);
    d.tail<3>() = ws[k + 1] - b.w_p;
    const Vec6 dx = G * d;
    qs[k] = (a.q_f * qexp(dx.head<3>())).normalized();
    ws[k] = a.w_f + dx.tail<3>();
    Ps[k] = a.P_f + G * (Ps[k + 1] - b.P_p) * G.transpose();
  }
  std::vector<SmoothedSample> out;
  for (size_t k = 0; k < std::min(n_out, n); ++k) {
    if (st[k].t <= emitted_t_) continue;
    emitted_t_ = st[k].t;
    SmoothedSample s;
    s.t = st[k].t;
    s.measured = st[k].measured;
    s.segment = st[k].segment;
    bool known = st[k].measured;
    if (!known) {  // bridge only short gaps between measurements
      auto it = std::lower_bound(t_meas_.begin(), t_meas_.end(), s.t);
      const double after = it == t_meas_.end() ? 1e300 : *it;
      const double before = it == t_meas_.begin() ? -1e300 : *(it - 1);
      known = after - before <= p_.max_bridge_s + 1e-9;
    }
    if (known) {
      s.q = qs[k];
      s.w = ws[k];
      s.sigma_w = std::sqrt(std::max(0.0, Ps[k].bottomRightCorner<3, 3>().trace()));
    }
    out.push_back(s);
  }
  return out;
}

std::vector<SmoothedSample> FixedLagSmoother::push(double t, const std::optional<Quat>& q, const Mat3& R) {
  const bool ok = step(t, q, R);
  std::vector<SmoothedSample> out;
  // older segment still inside the lag window is final once a gap ended it
  std::vector<FilterStep> old;
  for (const auto& s : steps_)
    if ((!ok || s.segment != segment_) && s.t > emitted_t_ && s.t < t) old.push_back(s);
  if (!old.empty()) {
    auto f = finalize(old, old.size());
    out.insert(out.end(), f.begin(), f.end());
  }
  if (!ok) {
    SmoothedSample u;
    u.t = t;
    out.push_back(u);
    emitted_t_ = t;
    return out;
  }
  std::vector<FilterStep> seg;
  for (const auto& s : steps_)
    if (s.segment == segment_) seg.push_back(s);
  if (int(seg.size()) > lag_n_) {
    std::vector<FilterStep> win(seg.end() - (lag_n_ + 1), seg.end());
    auto f = finalize(win, 1);
    out.insert(out.end(), f.begin(), f.end());
  }
  return out;
}

std::vector<SmoothedSample> FixedLagSmoother::flush() {
  std::vector<SmoothedSample> out;
  std::vector<FilterStep> seg;
  for (const auto& s : steps_)
    if (s.t > emitted_t_ && s.segment == segment_) seg.push_back(s);
  if (!seg.empty()) out = finalize(seg, seg.size());
  return out;
}
}  // namespace hi

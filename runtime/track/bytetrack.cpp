#include "track/bytetrack.hpp"

#include <algorithm>
#include <numeric>

namespace hi {
namespace {
constexpr double kStdPos = 1.0 / 20, kStdVel = 1.0 / 160, kRefDt = 1.0 / 30;
double iou(const Box& a, const Box& b) {
  const double w = std::max(0.0, std::min(a[2], b[2]) - std::max(a[0], b[0]));
  const double h = std::max(0.0, std::min(a[3], b[3]) - std::max(a[1], b[1]));
  const double i = w * h;
  const double u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
  return u > 0 ? i / u : 0;
}
Eigen::Vector4d xyah(const Box& b) {
  const double w = b[2] - b[0], h = b[3] - b[1];
  return {b[0] + w / 2, b[1] + h / 2, w / std::max(h, 1e-6), h};
}
// Hungarian-free assignment: greedy on IoU is ByteTrack's behaviour for well-separated
// helmets; ties and crowded scenes use the optimal order of descending IoU.
}  // namespace

Box ByteTracker::to_box(const V8& x) {
  const double w = x(2) * x(3);
  return {x(0) - w / 2, x(1) - x(3) / 2, x(0) + w / 2, x(1) + x(3) / 2};
}

void ByteTracker::kf_predict(const Track& tr, double t, V8& x, M8& P) const {
  const double dt = t - tr.t, h = tr.x(3), k = std::max(dt / kRefDt, 1e-3), v = 1.0 / kRefDt;
  M8 F = M8::Identity();
  F.topRightCorner<4, 4>() = Eigen::Matrix4d::Identity() * dt;
  V8 q;
  q << kStdPos * h, kStdPos * h, 1e-2, kStdPos * h, kStdVel * h * v, kStdVel * h * v, 1e-5, kStdVel * h * v;
  x = F * tr.x;
  P = F * tr.P * F.transpose() + M8(q.array().square().matrix().asDiagonal()) * k;
}

void ByteTracker::kf_update(Track& tr, const Box& b) const {
  const Eigen::Vector4d z = xyah(b);
  const double h = tr.x(3);
  Eigen::Vector4d r(kStdPos * h, kStdPos * h, 1e-1, kStdPos * h);
  Eigen::Matrix<double, 4, 8> H = Eigen::Matrix<double, 4, 8>::Zero();
  H.leftCols<4>().setIdentity();
  const Eigen::Matrix4d S = H * tr.P * H.transpose() + Eigen::Matrix4d(r.array().square().matrix().asDiagonal());
  const Eigen::Matrix<double, 8, 4> K = tr.P * H.transpose() * S.inverse();
  tr.x += K * (z - H * tr.x);
  tr.P = (M8::Identity() - K * H) * tr.P;
}

std::vector<std::pair<int, int>> ByteTracker::assign(const std::vector<Track*>& tr, const std::vector<Detection>& d,
                                                     double thresh, std::vector<int>& un_t, std::vector<int>& un_d) const {
  std::vector<std::tuple<double, int, int>> c;
  for (size_t i = 0; i < tr.size(); ++i)
    for (size_t j = 0; j < d.size(); ++j) {
      const double cost = 1 - iou(to_box(tr[i]->x), d[j].box);
      if (cost <= thresh) c.emplace_back(cost, int(i), int(j));
    }
  std::sort(c.begin(), c.end());
  std::vector<bool> ut(tr.size(), false), ud(d.size(), false);
  std::vector<std::pair<int, int>> m;
  for (auto& [cost, i, j] : c)
    if (!ut[i] && !ud[j]) ut[i] = ud[j] = true, m.emplace_back(i, j);
  for (size_t i = 0; i < tr.size(); ++i)
    if (!ut[i]) un_t.push_back(int(i));
  for (size_t j = 0; j < d.size(); ++j)
    if (!ud[j]) un_d.push_back(int(j));
  return m;
}

void ByteTracker::update(const std::vector<Detection>& dets, double t) {
  for (auto& tr : tracks_) {
    kf_predict(tr, t, tr.x, tr.P);
    tr.t = t;
  }
  std::vector<Detection> hi, lo;
  for (const auto& d : dets) (d.score >= p_.high ? hi : (d.score >= p_.low ? lo : hi)).push_back(d);
  hi.erase(std::remove_if(hi.begin(), hi.end(), [&](auto& d) { return d.score < p_.high; }), hi.end());
  std::vector<Track*> pool;
  for (auto& tr : tracks_) pool.push_back(&tr);
  std::vector<int> ut, ud;
  for (auto [i, j] : assign(pool, hi, p_.match, ut, ud)) {
    kf_update(*pool[i], hi[j].box);
    pool[i]->lost = false, pool[i]->t_last = t, pool[i]->score = hi[j].score;
  }
  std::vector<Track*> remain;
  for (int i : ut)
    if (!pool[i]->lost) remain.push_back(pool[i]);
  std::vector<int> ut2, ud2;
  for (auto [i, j] : assign(remain, lo, 0.5, ut2, ud2)) {
    kf_update(*remain[i], lo[j].box);
    remain[i]->lost = false, remain[i]->t_last = t;
  }
  for (int i : ut2) remain[i]->lost = true;
  for (int j : ud)
    if (hi[j].score >= p_.new_thresh) {
      Track tr;
      tr.id = next_++;
      const Eigen::Vector4d z = xyah(hi[j].box);
      tr.x << z, 0, 0, 0, 0;
      const double h = z(3), v = 1.0 / kRefDt;
      V8 s;
      s << 2 * kStdPos * h, 2 * kStdPos * h, 1e-2, 2 * kStdPos * h, 10 * kStdVel * h * v, 10 * kStdVel * h * v, 1e-5,
          10 * kStdVel * h * v;
      tr.P = s.array().square().matrix().asDiagonal();
      tr.t = tr.t_last = t;
      tr.score = hi[j].score;
      tracks_.push_back(tr);
    }
  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                               [&](const Track& tr) { return tr.lost && t - tr.t_last > p_.buffer_s; }),
                tracks_.end());
  std::vector<Track> snap;
  for (const auto& tr : tracks_)
    if (!tr.lost) snap.push_back(tr);
  history_.emplace_back(t, std::move(snap));
  while (history_.size() > 256) history_.pop_front();
}

std::vector<std::pair<int, Box>> ByteTracker::predict(double t) const {
  // propagate from the latest update at or before t; never extrapolate backwards
  const std::vector<Track>* src = &tracks_;
  if (!history_.empty() && history_.back().first > t) {
    src = &history_.front().second;
    for (auto it = history_.rbegin(); it != history_.rend(); ++it)
      if (it->first <= t) {
        src = &it->second;
        break;
      }
  }
  std::vector<std::pair<int, Box>> out;
  for (const auto& tr : *src) {
    if (tr.lost) continue;
    V8 x;
    M8 P;
    kf_predict(tr, t, x, P);
    out.emplace_back(tr.id, to_box(x));
  }
  return out;
}

void ByteTracker::vote_helmet(int id, int hid) {
  for (auto& tr : tracks_)
    if (tr.id == id) tr.votes[hid]++;
}

std::optional<int> ByteTracker::helmet_of(int id) const {
  for (const auto& tr : tracks_)
    if (tr.id == id && !tr.votes.empty()) {
      auto best = std::max_element(tr.votes.begin(), tr.votes.end(),
                                   [](auto a, auto b) { return a.second < b.second; });
      if (best->second >= 2 || tr.votes.size() == 1) return best->first;
    }
  return std::nullopt;
}
}  // namespace hi

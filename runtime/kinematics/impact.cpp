#include "kinematics/impact.hpp"

#include <algorithm>
#include <cmath>

namespace hi {
namespace {
std::optional<Eigen::Vector2d> fit_slope(const std::vector<double>& t, const std::vector<Eigen::Vector2d>& y) {
  const size_t n = t.size();
  double tm = 0;
  Eigen::Vector2d ym = Eigen::Vector2d::Zero();
  for (size_t i = 0; i < n; ++i) tm += t[i], ym += y[i];
  tm /= n, ym /= n;
  double d = 0;
  Eigen::Vector2d s = Eigen::Vector2d::Zero();
  for (size_t i = 0; i < n; ++i) d += (t[i] - tm) * (t[i] - tm), s += (t[i] - tm) * (y[i] - ym);
  if (d <= 0) return std::nullopt;
  return s / d;
}
}  // namespace

std::string score(const Candidate& c, const Thresholds& thr) {
  const auto t_high = thr.get("rotation.T_high_rad_s");
  const auto t_pos = thr.get("classifier.T_positive");
  const auto t_neg = thr.get("classifier.T_negative");
  auto has = [&](const char* s) { return std::find(c.triggers.begin(), c.triggers.end(), s) != c.triggers.end(); };
  if (t_high && c.peak_omega && *c.peak_omega > *t_high) return "high";
  const bool cls_pos = c.classifier_score && t_pos && *c.classifier_score >= *t_pos;
  if (has("rotation") && c.contact && cls_pos) return "high";
  if (c.lost_orientation) return "medium";  // never downgraded
  if (has("rotation") || has("linear") || has("contact")) {
    if (c.classifier_score && t_neg && *c.classifier_score < *t_neg) return "low";
    return "medium";
  }
  return "low";
}

std::map<int, std::optional<int>> proximity(const std::map<int, Box>& boxes, double kw) {
  std::map<int, std::optional<int>> res;
  std::map<int, double> best;
  for (auto& [id, b] : boxes) res[id] = std::nullopt, best[id] = 1e300;
  for (auto a = boxes.begin(); a != boxes.end(); ++a)
    for (auto b = std::next(a); b != boxes.end(); ++b) {
      const Box &A = a->second, &B = b->second;
      const bool overlap = std::min(A[2], B[2]) > std::max(A[0], B[0]) && std::min(A[3], B[3]) > std::max(A[1], B[1]);
      const double dx = (A[0] + A[2]) / 2 - (B[0] + B[2]) / 2, dy = (A[1] + A[3]) / 2 - (B[1] + B[3]) / 2;
      const double d = std::hypot(dx, dy), w = 0.5 * ((A[2] - A[0]) + (B[2] - B[0]));
      if (overlap || d <= kw * w) {
        if (d < best[a->first]) best[a->first] = d, res[a->first] = b->first;
        if (d < best[b->first]) best[b->first] = d, res[b->first] = a->first;
      }
    }
  return res;
}

TrackKinematics::TrackKinematics(std::string camera, int track_id, double fps, const Thresholds& thr,
                                 const SmootherParams& sp, double max_omega)
    : camera_(std::move(camera)), track_id_(track_id), fps_(fps), thr_(thr), sm_([&] {
        SmootherParams p = sp;
        p.fps = fps;
        return p;
      }()),
      max_w_(max_omega) {
  n_d_ = std::max(1, int(std::lround(thr.get_or("rotation.delta_window_s", 0.03) * fps)));
  n_fit_ = std::max(2, int(std::lround(thr.get_or("linear.fit_window_s", 0.05) * fps)));
  n_ex_ = int(std::lround(thr.get_or("linear.exclude_s", 0.01) * fps));
  n_win_ = std::max(1, int(std::lround(thr.get_or("rotation.window_s", 0.1) * fps)));
  n_post_ = std::max(1, int(std::lround(thr.get_or("decision.post_window_s", 0.3) * fps)));
}

void TrackKinematics::add(int64_t k, int64_t t_ns, const Box& box, const PoseResult* pose, bool prox,
                          std::optional<int> other) {
  F f;
  f.t_ns = t_ns;
  f.box = box;
  f.pose_valid = pose && pose->valid();
  f.n_tags = pose ? pose->n_tags : 0;
  if (pose) f.tag_ids = pose->tag_ids;
  f.prox = prox;
  f.other = other;
  fr_[k] = f;
  t2k_[t_ns] = k;
  last_k_ = k;
  if (!eval_k_) eval_k_ = k;
  if (pose && pose->helmet_id) helmet_id_ = pose->helmet_id;
  absorb(sm_.push(t_ns * 1e-9, f.pose_valid ? pose->q : std::nullopt,
                  f.pose_valid ? pose->cov_rot : Mat3::Identity()));
  // keep ~2.5 s of history
  const int64_t keep = int64_t(2.5 * fps_);
  while (!fr_.empty() && fr_.begin()->first < last_k_ - keep) {
    t2k_.erase(fr_.begin()->second.t_ns);
    met_.erase(fr_.begin()->first);
    fr_.erase(fr_.begin());
  }
}

void TrackKinematics::absorb(const std::vector<SmoothedSample>& ss) {
  for (const auto& s : ss) {
    auto it = t2k_.lower_bound(std::llround(s.t * 1e9) - 1000);
    if (it == t2k_.end()) continue;
    const int64_t k = it->second;
    F& f = fr_[k];
    f.q = s.q;
    f.smoothed = true;
    smoothed_k_ = std::max(smoothed_k_, k);
    auto p = fr_.find(k - 1);
    if (p != fr_.end() && p->second.q && f.q) {
      const Quat q1 = same_hemisphere(*f.q, *p->second.q);
      p->second.w = qlog(p->second.q->conjugate() * q1) / ((f.t_ns - p->second.t_ns) * 1e-9);
      if (on_omega) on_omega(track_id_, p->second.t_ns, f.t_ns, *p->second.q, *p->second.w);
    }
  }
}

void TrackKinematics::finish() {
  absorb(sm_.flush());
  for (auto& [k, f] : fr_) f.smoothed = true;
  smoothed_k_ = last_k_;
}

bool TrackKinematics::ready(int64_t k) const {
  // smoothed output arrives in order; frame `need` itself may be missing (track gap)
  const int64_t need = k + std::max(n_d_ + 1, n_fit_ + n_ex_);
  return smoothed_k_ >= need || done_;
}

TrackKinematics::M TrackKinematics::metric(int64_t k) const {
  M m;
  const F& f = fr_.at(k);
  m.prox = f.prox, m.known = f.q.has_value(), m.other = f.other;
  for (int64_t j = k; m.unknown_run < 1000; --j) {
    auto it = fr_.find(j);
    if (it == fr_.end() || it->second.q) break;
    ++m.unknown_run;
  }
  auto okw = [&](int64_t j) {
    auto it = fr_.find(j);
    return it != fr_.end() && it->second.w && it->second.w->norm() <= max_w_;
  };
  if (okw(k)) m.w = fr_.at(k).w->norm();
  Vec3 sb = Vec3::Zero(), sa = Vec3::Zero();
  int nb = 0, na = 0;
  for (int64_t j = k - n_d_; j < k; ++j)
    if (okw(j)) sb += *fr_.at(j).w, ++nb;
  for (int64_t j = k; j < k + n_d_; ++j)
    if (okw(j)) sa += *fr_.at(j).w, ++na;
  if (nb * 2 >= n_d_ && na * 2 >= n_d_) m.dw = (sa / na - sb / nb).norm();
  auto window = [&](int64_t a, int64_t b, std::vector<double>& t, std::vector<Eigen::Vector2d>& c, std::vector<double>& w) {
    for (int64_t j = a; j <= b; ++j) {
      auto it = fr_.find(j);
      if (it == fr_.end()) continue;
      const Box& bx = it->second.box;
      t.push_back(it->second.t_ns * 1e-9);
      c.emplace_back((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2);
      w.push_back(bx[2] - bx[0]);
    }
  };
  std::vector<double> tb, ta, wb, wa;
  std::vector<Eigen::Vector2d> cb, ca;
  window(k - n_ex_ - n_fit_, k - n_ex_, tb, cb, wb);
  window(k + n_ex_, k + n_ex_ + n_fit_, ta, ca, wa);
  if (tb.size() >= 3 && ta.size() >= 3) {
    auto vb = fit_slope(tb, cb), va = fit_slope(ta, ca);
    auto med = [](std::vector<double> v) {
      std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
      return v[v.size() / 2];
    };
    if (vb && va) m.dv = (*va - *vb).norm() / std::max(0.5 * (med(wa) + med(wb)), 1.0);
  }
  return m;
}

std::vector<std::string> TrackKinematics::triggers(const M& m, bool prev_prox) const {
  std::vector<std::string> tr;
  const auto t_om = thr_.get("rotation.T_omega_rad_s"), t_dom = thr_.get("rotation.T_domega_rad_s");
  if ((t_om && m.w && *m.w > *t_om) || (t_dom && m.dw && *m.dw > *t_dom)) tr.push_back("rotation");
  const auto t_dv = thr_.get("linear.T_dv_widths_per_s");
  if (t_dv && m.dv && *m.dv > *t_dv) tr.push_back("linear");
  const auto t_cdv = thr_.get("contact.T_dv_widths_per_s");
  if (m.prox && t_cdv && m.dv && *m.dv > *t_cdv) tr.push_back("contact");
  const auto n_lost = thr_.get("lost_orientation.min_unknown_frames");  // null = rule off
  if (m.prox && n_lost && m.unknown_run >= *n_lost) tr.push_back("lost_orientation");
  if (m.prox && !prev_prox && tr.empty()) tr.push_back("proximity");
  return tr;
}

std::vector<Candidate> TrackKinematics::evaluate(bool done) {
  done_ = done;
  std::vector<Candidate> out;
  while (eval_k_ && *eval_k_ <= last_k_ && ready(*eval_k_)) {
    const int64_t k = *eval_k_;
    if (fr_.count(k)) {
      met_[k] = metric(k);
      auto prev = met_.find(k - 1);
      auto trig = triggers(met_[k], prev != met_.end() && prev->second.prox);
      if (!open_ && !trig.empty()) {
        open_ = Open{k, std::set<std::string>(trig.begin(), trig.end())};
      } else if (open_) {
        for (auto& t : trig)
          if (t != "proximity") open_->trig.insert(t);
      }
      if (open_ && k - open_->k0 >= n_post_) {
        out.push_back(close(k));
        open_.reset();
      }
    }
    ++*eval_k_;
  }
  if (done && open_) {
    out.push_back(close(last_k_));
    open_.reset();
  }
  return out;
}

Candidate TrackKinematics::close(int64_t k_dec) {
  Candidate c;
  c.camera = camera_;
  c.track_id = track_id_;
  c.helmet_id = helmet_id_;
  const int64_t k0 = open_->k0;
  std::set<std::string> trig = open_->trig;
  if (trig.count("proximity") && trig.size() > 1) trig.erase("proximity");
  c.triggers.assign(trig.begin(), trig.end());
  int64_t k_imp = k0;
  double best_dw = -1, best_dv = -1;
  int64_t k_dw = k0, k_dv = k0;
  std::map<int, int> others;
  for (int64_t j = k0 - n_win_; j <= k_dec; ++j) {
    auto it = met_.find(j);
    if (it == met_.end()) continue;
    const M& m = it->second;
    if (m.w) c.peak_omega = std::max(c.peak_omega.value_or(0.0), *m.w);
    if (m.dw && *m.dw > best_dw) best_dw = *m.dw, k_dw = j;
    if (m.dv && *m.dv > best_dv) best_dv = *m.dv, k_dv = j;
    if (m.prox) c.contact = true;
    if (m.other) others[*m.other]++;
  }
  if (best_dw >= 0 && trig.count("rotation")) k_imp = k_dw;
  else if (best_dv >= 0 && (trig.count("linear") || trig.count("contact"))) k_imp = k_dv;
  if (best_dv >= 0) c.dv_widths_s = best_dv;
  if (met_.count(k_imp)) c.delta_omega = met_[k_imp].dw;
  c.t_open_ns = fr_.at(k0).t_ns;
  c.t_impact_ns = fr_.at(k_imp).t_ns;
  c.t_decided_ns = fr_.at(last_k_).t_ns;
  c.lost_orientation = trig.count("lost_orientation") > 0;
  int nt = 0;
  bool any_valid = false;
  std::set<int> tags;
  for (int64_t j = k_imp - 2; j <= k_imp + 2; ++j) {
    auto it = fr_.find(j);
    if (it == fr_.end()) continue;
    if (it->second.pose_valid) any_valid = true, nt = std::max(nt, it->second.n_tags);
    tags.insert(it->second.tag_ids.begin(), it->second.tag_ids.end());
  }
  c.orientation_quality = !any_valid ? "unknown" : (nt > 1 ? std::to_string(nt) + "_tags" : "1_tag");
  c.tag_ids.assign(tags.begin(), tags.end());
  c.cameras = {camera_};
  return c;
}

KinematicsEngine::KinematicsEngine(std::string camera, double fps, const Thresholds& thr,
                                   const SmootherParams& sp, double max_omega)
    : camera_(std::move(camera)), fps_(fps), thr_(thr), sp_(sp), max_w_(max_omega) {}

std::vector<Candidate> KinematicsEngine::update(int64_t t_ns, const std::map<int, Box>& boxes,
                                                const std::map<int, PoseResult>& poses) {
  ++k_;
  const auto prox = proximity(boxes, thr_.get_or("contact.centre_distance_widths", 1.2));
  std::vector<Candidate> out;
  for (const auto& [tid, box] : boxes) {
    auto& tk = tracks_[tid];
    if (!tk) {
      tk = std::make_unique<TrackKinematics>(camera_, tid, fps_, thr_, sp_, max_w_);
      tk->on_omega = on_omega;
    }
    auto p = poses.find(tid);
    tk->add(k_, t_ns, box, p == poses.end() ? nullptr : &p->second, prox.at(tid).has_value(), prox.at(tid));
    auto c = tk->evaluate();
    out.insert(out.end(), c.begin(), c.end());
  }
  for (auto it = tracks_.begin(); it != tracks_.end();) {
    if (!boxes.count(it->first) && k_ - it->second->last_k() > 2) {
      it->second->finish();
      auto c = it->second->evaluate(true);
      out.insert(out.end(), c.begin(), c.end());
      it = tracks_.erase(it);
    } else {
      ++it;
    }
  }
  return out;
}

std::vector<Candidate> KinematicsEngine::finish() {
  std::vector<Candidate> out;
  for (auto& [id, tk] : tracks_) {
    tk->finish();
    auto c = tk->evaluate(true);
    out.insert(out.end(), c.begin(), c.end());
  }
  tracks_.clear();
  return out;
}
}  // namespace hi

#include "pose/pose_solver.hpp"

#include <algorithm>
#include <map>
#include <set>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

namespace hi {
namespace {
cv::Mat to_rvec(const Quat& q) {
  cv::Mat R;
  cv::eigen2cv(Eigen::Matrix3d(q.toRotationMatrix()), R);
  cv::Mat rv;
  cv::Rodrigues(R, rv);
  return rv;
}
Quat from_rvec(const cv::Mat& rv) {
  cv::Mat R;
  cv::Rodrigues(rv, R);
  Eigen::Matrix3d Re;
  cv::cv2eigen(R, Re);
  Quat q(Re);
  q.normalize();
  if (q.w() < 0) q.coeffs() = -q.coeffs();
  return q;
}
}  // namespace

PoseSolver::PoseSolver(const Camera& cam, const TagMap& map, const PoseParams& p) : map_(map), p_(p) {
  cv::eigen2cv(cam.K, K_);
  dist_ = cv::Mat(cam.dist, true).reshape(1, 1);
}

static double reproj(const std::vector<cv::Point3d>& obj, const std::vector<cv::Point2d>& img,
                     const cv::Mat& rv, const cv::Mat& tv, const cv::Mat& K, const cv::Mat& dist) {
  std::vector<cv::Point2d> p;
  cv::projectPoints(obj, rv, tv, K, dist, p);
  double s = 0;
  for (size_t i = 0; i < p.size(); ++i) s += std::pow(cv::norm(p[i] - img[i]), 2);
  return std::sqrt(s / p.size());
}

Mat3 PoseSolver::rotation_cov(const std::vector<cv::Point3d>& obj, const Quat& q, const Vec3& t,
                              double sigma) const {
  const double eps = 1e-6;
  auto proj = [&](const Vec3& dth, const Vec3& dt) {
    std::vector<cv::Point2d> p;
    const Vec3 tt = t + dt;
    cv::projectPoints(obj, to_rvec(q * qexp(dth)), cv::Mat(cv::Vec3d(tt.x(), tt.y(), tt.z())), K_, dist_, p);
    Eigen::VectorXd v(2 * p.size());
    for (size_t i = 0; i < p.size(); ++i) v(2 * i) = p[i].x, v(2 * i + 1) = p[i].y;
    return v;
  };
  const Eigen::VectorXd base = proj(Vec3::Zero(), Vec3::Zero());
  Eigen::MatrixXd J(base.size(), 6);
  for (int i = 0; i < 6; ++i) {
    Vec3 a = Vec3::Zero(), b = Vec3::Zero();
    (i < 3 ? a : b)(i % 3) = eps;
    J.col(i) = (proj(a, b) - base) / eps;
  }
  Eigen::Matrix<double, 6, 6> info = J.transpose() * J / (sigma * sigma);
  info += 1e-12 * Eigen::Matrix<double, 6, 6>::Identity();
  Eigen::Matrix<double, 6, 6> cov = info.inverse();
  Mat3 c = cov.topLeftCorner<3, 3>();
  return 0.5 * (c + c.transpose());
}

PoseResult PoseSolver::solve(int64_t t_ns, int track_id, const std::vector<TagDet>& dets,
                             const PoseResult* prev, std::optional<int> hint) const {
  PoseResult r;
  r.t_ns = t_ns;
  r.track_id = track_id;
  std::map<int, int> counts;
  std::vector<const TagDet*> known;
  for (const auto& d : dets)
    if (map_.corners.count(d.id)) known.push_back(&d), counts[map_.helmet_of.at(d.id)]++;
  if (known.empty()) {
    r.reason = "no_tags";
    r.helmet_id = hint;
    return r;
  }
  int hid;
  if (counts.size() > 1 && !(hint && counts.count(*hint))) {
    std::vector<std::pair<int, int>> v(counts.begin(), counts.end());
    std::sort(v.begin(), v.end(), [](auto a, auto b) { return a.second > b.second; });
    if (v[0].second == v[1].second) {
      r.reason = "ambiguous_helmet";
      return r;
    }
    hid = v[0].first;
  } else {
    hid = (hint && counts.count(*hint)) ? *hint : counts.begin()->first;
  }
  r.helmet_id = hid;
  known.erase(std::remove_if(known.begin(), known.end(), [&](auto d) { return map_.helmet_of.at(d->id) != hid; }),
              known.end());
  std::vector<cv::Point3d> obj;
  std::vector<cv::Point2d> img;
  for (auto d : known) {
    r.tag_ids.push_back(d->id);
    for (int k = 0; k < 4; ++k) {
      const Vec3& c = map_.corners.at(d->id)[k];
      obj.emplace_back(c.x(), c.y(), c.z());
      img.push_back(d->corners[k]);
    }
  }
  std::sort(r.tag_ids.begin(), r.tag_ids.end());
  r.n_tags = int(known.size());
  // previous pose only while recent: a stale / wrong one must not lock out correct solutions
  const PoseResult* pv = (prev && prev->valid() && prev->helmet_id == hid && t_ns > prev->t_ns &&
                          t_ns - prev->t_ns <= int64_t(p_.max_prev_age_s * 1e9))
                             ? prev
                             : nullptr;

  std::vector<std::pair<cv::Mat, cv::Mat>> cands;
  if (known.size() == 1) {
    // IPPE_SQUARE canonical square in a tag frame (x = u, y = -v, z = -n), then -> helmet.
    const auto& c = map_.corners.at(known[0]->id);  // TR, TL, BL, BR
    Vec3 u = ((c[0] - c[1]) + (c[3] - c[2])) / 2, v = ((c[0] - c[3]) + (c[1] - c[2])) / 2;
    u.normalize();
    v = (v - u * u.dot(v)).normalized();
    const Vec3 n = u.cross(v);
    Mat3 R_ht;
    R_ht << u, -v, -n;
    const Vec3 t_ht = (c[0] + c[1] + c[2] + c[3]) / 4;
    const double s = map_.tag_size_m;
    std::vector<cv::Point3d> sq{{-s / 2, s / 2, 0}, {s / 2, s / 2, 0}, {s / 2, -s / 2, 0}, {-s / 2, -s / 2, 0}};
    const auto& k = known[0]->corners;
    std::vector<cv::Point2d> im{k[2], k[3], k[0], k[1]};  // BL, BR, TR, TL
    std::vector<cv::Mat> rvs, tvs;
    cv::solvePnPGeneric(sq, im, K_, dist_, rvs, tvs, false, cv::SOLVEPNP_IPPE_SQUARE);
    for (size_t i = 0; i < rvs.size(); ++i) {
      const Quat q_ct = from_rvec(rvs[i]);
      const Mat3 R_ch = q_ct.toRotationMatrix() * R_ht.transpose();
      Vec3 tv(tvs[i].at<double>(0), tvs[i].at<double>(1), tvs[i].at<double>(2));
      const Vec3 t_ch = tv - R_ch * t_ht;
      cands.emplace_back(to_rvec(Quat(R_ch)), cv::Mat(cv::Vec3d(t_ch.x(), t_ch.y(), t_ch.z())).clone());
    }
  } else {
    cv::Mat rv, tv;
    if (cv::solvePnP(obj, img, K_, dist_, rv, tv, false, cv::SOLVEPNP_SQPNP)) {
      cv::solvePnPRefineLM(obj, img, K_, dist_, rv, tv);
      cands.emplace_back(rv, tv);
    }
  }
  if (cands.empty()) {
    r.reason = "solve_failed";
    return r;
  }
  double best_key = 1e18, err = 0;
  Quat q;
  Vec3 t;
  std::vector<double> errs;
  for (auto& [rv, tv] : cands) errs.push_back(reproj(obj, img, rv, tv, K_, dist_));
  if (!pv && errs.size() > 1) {  // 1 tag, no history: mirror ambiguity -> unknown unless clear
    std::vector<double> s = errs;
    std::sort(s.begin(), s.end());
    if (s[1] < p_.ippe_ambiguity_ratio * std::max(s[0], 1e-3)) {
      r.reproj_err = s[0];
      r.reason = "ambiguous";
      return r;
    }
  }
  for (size_t ci = 0; ci < cands.size(); ++ci) {
    auto& [rv, tv] = cands[ci];
    const double e = errs[ci];
    const Quat qc = from_rvec(rv);
    const double key = (pv && cands.size() > 1) ? qangle(qc, *pv->q) : e;
    if (key < best_key) {
      best_key = key, err = e, q = qc;
      t = Vec3(tv.at<double>(0), tv.at<double>(1), tv.at<double>(2));
    }
  }
  r.reproj_err = err;
  if (err > p_.max_reproj_px) {
    r.reason = "reproj";
    return r;
  }
  if (pv) {
    const double dt = std::max((t_ns - pv->t_ns) * 1e-9, 1e-6);
    if (qangle(q, *pv->q) / dt > p_.max_omega_rad_s) {
      r.reason = "jump";
      return r;
    }
    q = same_hemisphere(q, *pv->q);
  }
  r.q = qcheck(q);
  r.t_cam = t;
  r.cov_rot = rotation_cov(obj, q, t, std::max(err, p_.sigma_floor_px));
  return r;
}
}  // namespace hi

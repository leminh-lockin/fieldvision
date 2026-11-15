// Unit tests for the C++ core: quaternion math, pose solve on synthetic projections,
// smoother, triggers/scoring, tracker, event ids. No framework: each CHECK prints and
// counts failures; exit code = number of failures.
#include <cmath>
#include <iostream>
#include <random>

#include "common/config.hpp"  // Eigen before opencv2/core/eigen.hpp
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

#include "events/events.hpp"
#include "kinematics/impact.hpp"
#include "kinematics/smoother.hpp"
#include "pose/pose_solver.hpp"
#include "track/bytetrack.hpp"

using namespace hi;
static int fails = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (!(c)) {                                                        \
      std::cerr << "FAIL " << __LINE__ << ": " #c << std::endl;        \
      ++fails;                                                         \
    }                                                                  \
  } while (0)

static const std::string REPO = HI_REPO_DIR;

void test_quat() {
  std::mt19937 g(1);
  std::normal_distribution<double> n;
  for (int i = 0; i < 100; ++i) {
    Vec3 v(n(g), n(g), n(g));
    v = v.normalized() * std::uniform_real_distribution<double>(0, 3.1)(g);
    CHECK((qlog(qexp(v)) - v).norm() < 1e-9);
  }
  const Quat i(0, 1, 0, 0), j(0, 0, 1, 0);
  const Quat k = i * j;  // Hamilton: i j = k
  CHECK(std::abs(k.z() - 1) < 1e-12 && std::abs(k.w()) < 1e-12);
  const Quat dq = qexp(Vec3(M_PI / 180, 0, 0));
  CHECK(std::abs(qlog(dq).norm() * 120 - 2.094) < 0.01);  // 1 deg at 120 fps ~ 2.1 rad/s
  bool threw = false;
  try {
    qcheck(Quat(1, 0.2, 0, 0));
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
}

void test_pose() {
  Camera cam;
  cam.K << 1400, 0, 640, 0, 1400, 400, 0, 0, 1;
  const TagMap map = TagMap::load(REPO + "/configs/helmet_tags.yaml");
  PoseSolver solver(cam, map, {});
  // helmet 7 facing the camera with its left side, turned so tags 28 and 31 are visible
  Mat3 R0;
  R0 << -1, 0, 0, 0, 0, -1, 0, -1, 0;
  const Mat3 base = (Eigen::AngleAxisd(0.7, Vec3::UnitZ()) * Eigen::AngleAxisd(-0.6, Vec3::UnitX())).toRotationMatrix();
  const Quat q_true(R0 * base);
  const Vec3 t_true(0.1, -0.05, 2.0);
  cv::Mat K;
  cv::eigen2cv(cam.K, K);
  std::mt19937 g(2);
  std::normal_distribution<double> noise(0, 0.2);
  std::vector<TagDet> dets;
  for (int tid : {28, 31}) {
    std::vector<cv::Point3d> obj;
    for (auto& c : map.corners.at(tid)) {
      const Vec3 p = q_true * c + t_true;
      obj.emplace_back(p.x(), p.y(), p.z());
    }
    std::vector<cv::Point2d> img;
    cv::projectPoints(obj, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), K, cv::noArray(), img);
    TagDet d;
    d.id = tid;
    d.margin = 100;
    for (int k = 0; k < 4; ++k) d.corners[k] = img[k] + cv::Point2d(noise(g), noise(g));
    dets.push_back(d);
  }
  auto r = solver.solve(0, 1, dets, nullptr, std::nullopt);
  CHECK(r.valid() && r.n_tags == 2 && *r.helmet_id == 7);
  CHECK(r.valid() && qangle(*r.q, q_true) < 0.5 * M_PI / 180);
  CHECK((r.t_cam - t_true).norm() < 0.02);
  // single tag (IPPE_SQUARE) with the previous pose for disambiguation
  auto r1 = solver.solve(8333333, 1, {dets[0]}, &r, 7);
  CHECK(r1.valid() && r1.n_tags == 1 && qangle(*r1.q, q_true) < 3 * M_PI / 180);
  // gates
  auto bad = dets;
  for (auto& d : bad)
    for (auto& c : d.corners) c += cv::Point2d(noise(g) * 40, noise(g) * 40);
  CHECK(!solver.solve(0, 1, bad, nullptr, std::nullopt).valid());
  PoseResult far = r;
  far.q = *r.q * qexp(Vec3(1.5, 0, 0));
  CHECK(solver.solve(8333333, 1, dets, &far, 7).reason == "jump");
  CHECK(solver.solve(0, 1, {}, nullptr, std::nullopt).reason == "no_tags");
}

void test_smoother() {
  SmootherParams p;
  FixedLagSmoother sm(p);
  std::mt19937 g(3);
  const double sig = 0.7 * M_PI / 180;
  std::normal_distribution<double> n(0, sig);
  const Vec3 w(0, 0, 0);
  Quat q = Quat::Identity();
  std::vector<SmoothedSample> out;
  std::vector<Quat> truth;
  for (int k = 0; k < 240; ++k) {
    const double t = k / 120.0;
    const Vec3 wk = k < 120 ? Vec3(0, 0, 0) : Vec3(0, 0, 20);  // step in omega at 1 s
    if (k) q = (q * qexp(wk * (1 / 120.0))).normalized();
    truth.push_back(q);
    const Quat qm = (q * qexp(Vec3(n(g), n(g), n(g)))).normalized();
    auto s = sm.push(t, qm, Mat3::Identity() * sig * sig);
    out.insert(out.end(), s.begin(), s.end());
  }
  auto f = sm.flush();
  out.insert(out.end(), f.begin(), f.end());
  CHECK(out.size() == 240);
  double err_sum = 0;
  int n_err = 0;
  for (size_t i = 150; i + 1 < out.size(); ++i) {
    const Vec3 w_est = qlog(out[i].q->conjugate() * *out[i + 1].q) * 120;
    err_sum += std::abs(w_est.norm() - 20);
    ++n_err;
  }
  CHECK(err_sum / n_err < 0.15 * 20);
  (void)w;
}

void test_scoring_and_proximity() {
  Thresholds thr;
  thr.version = "t";
  thr.root = YAML::Load("rotation: {T_omega_rad_s: 12, T_domega_rad_s: 8, T_high_rad_s: 20}\n"
                        "classifier: {T_positive: 0.5, T_negative: 0.1}");
  Candidate c;
  c.triggers = {"rotation"};
  c.peak_omega = 25;
  CHECK(score(c, thr) == "high");
  c.peak_omega = 15;
  CHECK(score(c, thr) == "medium");
  c.classifier_score = 0.05;
  CHECK(score(c, thr) == "low");
  c.contact = true;
  c.classifier_score = 0.9;
  CHECK(score(c, thr) == "high");
  Candidate l;
  l.triggers = {"lost_orientation"};
  l.lost_orientation = true;
  l.classifier_score = 0.0;
  CHECK(score(l, thr) == "medium");
  Thresholds empty;
  empty.root = YAML::Load("rotation: {T_high_rad_s: null}");
  c.peak_omega = 99;
  c.contact = false;
  c.classifier_score.reset();
  CHECK(score(c, empty) == "medium");
  CHECK(empty.unset().size() == 1);
  auto p = proximity({{1, {0, 0, 10, 10}}, {2, {11, 0, 21, 10}}, {3, {100, 100, 110, 110}}}, 1.2);
  CHECK(p[1] == 2 && p[2] == 1 && !p[3]);
}

void test_tracker() {
  ByteTracker tr({});
  for (int k = 0; k < 20; k += 2) {
    const double t = k / 120.0;
    tr.update({{{100.0 + 2 * k, 100, 140.0 + 2 * k, 140}, 0.9f}, {{400.0 - 2 * k, 100, 440.0 - 2 * k, 140}, 0.8f}}, t);
  }
  auto pr = tr.predict(19 / 120.0);
  CHECK(pr.size() == 2);
  for (auto& [id, b] : pr)
    if (id == 1) CHECK(std::abs(b[0] - 138) < 4);
}

void test_event_id() {
  Clock c{0, 1731611002000000000LL};
  CHECK(event_id(c, 481000000, 7, 412) == "2024-11-14T19:03:22.481Z-07");
  CHECK(event_id(c, 481000000, std::nullopt, 412) == "2024-11-14T19:03:22.481Z-t412");
}

int main() {
  test_quat();
  test_pose();
  test_smoother();
  test_scoring_and_proximity();
  test_tracker();
  test_event_id();
  std::cout << (fails ? "FAILED: " : "all tests passed") << (fails ? std::to_string(fails) : "") << std::endl;
  return fails;
}

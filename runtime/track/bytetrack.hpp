// ByteTrack, time-based. Port of prototype/headimpact/tracker.py (same constants).
#pragma once
#include <deque>
#include <map>
#include <vector>

#include "common/types.hpp"

namespace hi {
struct TrackerParams {
  double high = 0.25, low = 0.1, new_thresh = 0.25, match = 0.9, buffer_s = 1.0;
};

class ByteTracker {
 public:
  explicit ByteTracker(const TrackerParams& p) : p_(p) {}
  void update(const std::vector<Detection>& dets, double t);
  std::vector<std::pair<int, Box>> predict(double t) const;  // no state change
  void vote_helmet(int track_id, int helmet_id);
  std::optional<int> helmet_of(int track_id) const;

 private:
  using V8 = Eigen::Matrix<double, 8, 1>;
  using M8 = Eigen::Matrix<double, 8, 8>;
  struct Track {
    int id;
    V8 x;
    M8 P;
    double t, t_last, score;
    bool lost = false;
    std::map<int, int> votes;
  };
  void kf_predict(const Track& tr, double t, V8& x, M8& P) const;
  void kf_update(Track& tr, const Box& b) const;
  static Box to_box(const V8& x);
  std::vector<std::pair<int, int>> assign(const std::vector<Track*>& tr, const std::vector<Detection>& d,
                                          double thresh, std::vector<int>& un_t, std::vector<int>& un_d) const;
  TrackerParams p_;
  std::vector<Track> tracks_;
  // snapshots after each update: the pose path may be behind the detector (threaded)
  std::deque<std::pair<double, std::vector<Track>>> history_;
  int next_ = 1;
};
}  // namespace hi

// Helmet pose from tag corners: >=2 tags -> SQPNP + LM refine; 1 tag -> IPPE_SQUARE, the
// candidate closest to the previous orientation; gates on reprojection error and on the
// angular speed implied vs the previous accepted pose. Port of prototype/headimpact/pose.py.
#pragma once
#include "common/config.hpp"
#include "common/types.hpp"

namespace hi {
struct PoseParams {
  double max_reproj_px = 2.0, max_omega_rad_s = 120.0, sigma_floor_px = 0.3, ippe_ambiguity_ratio = 1.3,
         max_prev_age_s = 0.1;
};

class PoseSolver {
 public:
  PoseSolver(const Camera& cam, const TagMap& map, const PoseParams& p);
  PoseResult solve(int64_t t_ns, int track_id, const std::vector<TagDet>& dets,
                   const PoseResult* prev, std::optional<int> helmet_hint) const;

 private:
  Mat3 rotation_cov(const std::vector<cv::Point3d>& obj, const Quat& q, const Vec3& t, double sigma) const;
  cv::Mat K_, dist_;
  const TagMap& map_;
  PoseParams p_;
};
}  // namespace hi

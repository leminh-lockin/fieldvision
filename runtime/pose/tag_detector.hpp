// AprilTag 3 (AprilRobotics C library) inside helmet crops. One instance per pose worker:
// the C detector is not re-entrant.
#pragma once
#include <vector>

#include "common/types.hpp"

struct apriltag_detector;
struct apriltag_family;

namespace hi {
struct TagDetectorParams {
  double decimate = 1.0, quad_sigma = 0.8, min_margin = 30.0, crop_enlarge = 1.2;
  bool refine_edges = true;
  int subpix_win = 2, upsample_below_px = 120;
};

class TagDetector {
 public:
  explicit TagDetector(const TagDetectorParams& p);
  ~TagDetector();
  TagDetector(const TagDetector&) = delete;
  TagDetector& operator=(const TagDetector&) = delete;
  std::vector<TagDet> detect(const cv::Mat& gray, const Box* box = nullptr) const;

 private:
  TagDetectorParams p_;
  apriltag_detector* td_ = nullptr;
  apriltag_family* tf_ = nullptr;
};
}  // namespace hi

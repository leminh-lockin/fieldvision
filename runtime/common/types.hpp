#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "common/quat.hpp"

namespace hi {
using Box = std::array<double, 4>;  // x0, y0, x1, y1 (pixels)

struct Frame {
  std::string camera;
  int64_t index = 0;
  int64_t t_ns = 0;          // capture time, CLOCK_MONOTONIC ns
  int64_t t_arrival_ns = 0;  // when the pipeline received it
  cv::Mat gray;              // CV_8UC1 (on the Jetson: mapped from the NVMM buffer)
};

struct Detection {
  Box box;
  float score;
};

struct TagDet {
  int id;
  std::array<cv::Point2d, 4> corners;  // full-frame px; TR, TL, BL, BR of the upright tag
  double margin;
};

struct PoseResult {
  int64_t t_ns = 0;
  int track_id = -1;
  std::optional<int> helmet_id;
  std::optional<Quat> q;  // helmet -> camera; empty = orientation_unknown
  Vec3 t_cam = Vec3::Zero();
  double reproj_err = -1;
  int n_tags = 0;
  std::vector<int> tag_ids;
  Mat3 cov_rot = Mat3::Identity();
  std::string reason = "ok";
  bool valid() const { return q.has_value(); }
};

struct Candidate {
  std::string camera;
  int track_id = -1;
  std::optional<int> helmet_id;
  int64_t t_open_ns = 0, t_impact_ns = 0, t_decided_ns = 0;
  std::vector<std::string> triggers;
  std::optional<double> peak_omega, delta_omega, dv_widths_s, classifier_score;
  bool contact = false, lost_orientation = false;
  std::string orientation_quality = "unknown";
  std::vector<int> tag_ids;
  std::string level;
  std::vector<std::string> cameras;
};
}  // namespace hi

// Frame sources. Jetson: GStreamer appsink from the pipeline.yaml `gst_capture` string
// (frames stay in NVMM until nvvidconv hands the Y plane over; the same pipeline tees to
// the NVENC segment branch). Anywhere: a recorded session (video + capture stamps).
#pragma once
#include <memory>
#include <string>

#include <opencv2/videoio.hpp>

#include "common/types.hpp"

namespace hi {
class Source {
 public:
  virtual ~Source() = default;
  virtual bool next(Frame& f) = 0;
  virtual double fps() const = 0;
  virtual bool hardware_segments() const { return false; }  // NVENC branch writes segments
  int64_t anchor_mono_ns = 0, anchor_wall_ns = 0;
};

class SessionSource : public Source {
 public:
  SessionSource(const std::string& session_dir, const std::string& camera = "cam0");
  bool next(Frame& f) override;
  double fps() const override { return fps_; }

 private:
  cv::VideoCapture cap_;
  std::vector<int64_t> t_;
  size_t i_ = 0;
  double fps_ = 120;
  std::string camera_;
};

std::unique_ptr<Source> make_gst_source(const std::string& pipeline, const std::string& camera);
}  // namespace hi

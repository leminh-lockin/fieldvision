// Helmet detectors: TensorRT YOLO26 engine (Jetson; NMS-free end-to-end output) or the
// tag-seeded detector (no learned model; boxes from full-frame AprilTag detection).
#pragma once
#include <memory>
#include <string>

#include "common/config.hpp"
#include "common/types.hpp"
#include "pose/tag_detector.hpp"

namespace hi {
class Detector {
 public:
  virtual ~Detector() = default;
  virtual std::vector<Detection> detect(const cv::Mat& gray) = 0;
};

class TagSeedDetector : public Detector {
 public:
  TagSeedDetector(const TagMap& map, const TagDetectorParams& p);
  std::vector<Detection> detect(const cv::Mat& gray) override;

 private:
  const TagMap& map_;
  TagDetector det_;
  double ratio_;
};

// engine: serialized TensorRT plan built ON the device (training/export.py or trtexec).
std::unique_ptr<Detector> make_trt_detector(const std::string& engine, int imgsz, float conf);
}  // namespace hi

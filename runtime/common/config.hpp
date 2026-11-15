// The same YAML files as the Python prototype (configs/*.yaml).
#pragma once
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "common/quat.hpp"

namespace hi {
struct Camera {
  std::string name = "cam0";
  int width = 1280, height = 800;
  double fps = 120;
  bool calibrated = false;
  Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
  std::vector<double> dist{0, 0, 0, 0, 0};
  static Camera load(const std::string& path);
};

struct TagMap {
  std::string version, family = "tag36h11";
  double tag_size_m = 0.045;
  std::map<int, std::array<Vec3, 4>> corners;  // tag id -> helmet-frame corners
  std::map<int, int> helmet_of;
  static TagMap load(const std::string& path);
};

// Thresholds: a null value = trigger OFF (spec: they start empty).
struct Thresholds {
  std::string version;
  YAML::Node root;
  std::optional<double> get(const std::string& dotted) const;
  double get_or(const std::string& dotted, double def) const { return get(dotted).value_or(def); }
  std::vector<std::string> unset() const;
  static Thresholds load(const std::string& path);
};

struct PipelineConfig {
  YAML::Node root;
  double num(const std::string& dotted, double def) const;
  std::string str(const std::string& dotted, const std::string& def) const;
  static PipelineConfig load(const std::string& path);
};

YAML::Node lookup(const YAML::Node& root, const std::string& dotted);
}  // namespace hi

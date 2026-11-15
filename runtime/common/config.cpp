#include "common/config.hpp"

#include <functional>
#include <sstream>
#include <stdexcept>

namespace hi {
YAML::Node lookup(const YAML::Node& root, const std::string& dotted) {
  YAML::Node cur = YAML::Clone(root);
  std::stringstream ss(dotted);
  std::string k;
  while (std::getline(ss, k, '.')) {
    if (!cur.IsMap() || !cur[k]) return YAML::Node();
    cur = cur[k];
  }
  return cur;
}

Camera Camera::load(const std::string& path) {
  YAML::Node d = YAML::LoadFile(path);
  if (d["cameras"]) d = d["cameras"].begin()->second;
  Camera c;
  c.name = d["name"] ? d["name"].as<std::string>() : "cam0";
  c.width = d["width"].as<int>();
  c.height = d["height"].as<int>();
  c.fps = d["fps"] ? d["fps"].as<double>() : 120.0;
  c.calibrated = d["calibrated"] && d["calibrated"].as<bool>();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) c.K(i, j) = d["K"][i][j].as<double>();
  c.dist.clear();
  for (const auto& v : d["dist"]) c.dist.push_back(v.as<double>());
  return c;
}

TagMap TagMap::load(const std::string& path) {
  YAML::Node d = YAML::LoadFile(path);
  TagMap m;
  m.version = d["version"] ? d["version"].as<std::string>() : "unversioned";
  m.family = d["family"] ? d["family"].as<std::string>() : "tag36h11";
  m.tag_size_m = d["tag_size_m"].as<double>();
  for (const auto& h : d["helmets"]) {
    const int hid = h.first.as<int>();
    for (const auto& t : h.second["tags"]) {
      const int tid = t.first.as<int>();
      if (m.helmet_of.count(tid)) throw std::runtime_error("tag assigned twice: " + std::to_string(tid));
      std::array<Vec3, 4> c;
      for (int i = 0; i < 4; ++i)
        c[i] = Vec3(t.second[i][0].as<double>(), t.second[i][1].as<double>(), t.second[i][2].as<double>());
      m.corners[tid] = c;
      m.helmet_of[tid] = hid;
    }
  }
  return m;
}

std::optional<double> Thresholds::get(const std::string& dotted) const {
  YAML::Node n = lookup(root, dotted);
  if (!n || n.IsNull()) return std::nullopt;
  return n.as<double>();
}

std::vector<std::string> Thresholds::unset() const {
  std::vector<std::string> out;
  std::function<void(const YAML::Node&, const std::string&)> walk = [&](const YAML::Node& n, const std::string& p) {
    for (const auto& kv : n) {
      const std::string k = p + kv.first.as<std::string>();
      if (kv.second.IsMap()) walk(kv.second, k + ".");
      else if (kv.second.IsNull()) out.push_back(k);
    }
  };
  walk(root, "");
  return out;
}

Thresholds Thresholds::load(const std::string& path) {
  Thresholds t;
  t.root = YAML::LoadFile(path);
  t.version = t.root["version"] ? t.root["version"].as<std::string>() : "unversioned";
  return t;
}

double PipelineConfig::num(const std::string& dotted, double def) const {
  YAML::Node n = lookup(root, dotted);
  if (!n || n.IsNull()) return def;
  try {
    return n.as<double>();
  } catch (const YAML::BadConversion&) {
    return n.as<bool>() ? 1.0 : 0.0;  // booleans (e.g. mqtt.enabled)
  }
}
std::string PipelineConfig::str(const std::string& dotted, const std::string& def) const {
  YAML::Node n = lookup(root, dotted);
  return (!n || n.IsNull()) ? def : n.as<std::string>();
}
PipelineConfig PipelineConfig::load(const std::string& path) { return {YAML::LoadFile(path)}; }
}  // namespace hi

// Scoring -> de-dup -> two-camera merge -> SQLite event log + MQTT. Port of events.py.
#pragma once
#include <functional>
#include <map>
#include <mutex>
#include <string>

#include <nlohmann/json.hpp>

#include "common/config.hpp"
#include "common/types.hpp"

struct sqlite3;
struct mosquitto;

namespace hi {
struct Clock {
  int64_t mono_ns = 0, wall_ns = 0;
  static Clock now();
  std::string iso(int64_t t_ns, bool for_filename = false) const;
};

std::string event_id(const Clock& c, int64_t t_ns, std::optional<int> helmet, int track);

class EventLog {
 public:
  explicit EventLog(const std::string& path);
  ~EventLog();
  void write(const nlohmann::json& e);
  void set_clip(const std::string& event_id, const std::string& path);

 private:
  sqlite3* db_ = nullptr;
  std::mutex m_;
};

class Publisher {
 public:
  Publisher(bool enabled, const std::string& host, int port, std::string topic_alerts, std::string topic_clips);
  ~Publisher();
  void publish(const std::string& topic, const nlohmann::json& payload);
  const std::string topic_alerts, topic_clips;

 private:
  mosquitto* mq_ = nullptr;
};

class EventSink {
 public:
  using ClipRequest = std::function<void(int64_t t_impact_ns, const std::string& path,
                                         std::function<void(const std::string&)> done)>;
  EventSink(const Thresholds& thr, Clock clock, EventLog& log, Publisher& pub, std::string clip_dir,
            ClipRequest clips, int n_cameras);
  std::vector<nlohmann::json> handle(std::vector<Candidate> cands, int64_t now_ns, double proc_delay_s);
  std::vector<nlohmann::json> flush(int64_t now_ns);

 private:
  std::optional<nlohmann::json> emit(Candidate c, double proc_delay_s);
  const Thresholds& thr_;
  Clock clock_;
  EventLog& log_;
  Publisher& pub_;
  std::string clip_dir_;
  ClipRequest clips_;
  int n_cams_;
  int64_t dedup_ns_, merge_ns_;
  std::map<std::pair<std::string, int>, std::pair<int64_t, std::string>> last_;  // key -> (t, event_id)
  std::map<std::string, nlohmann::json> records_;
  std::vector<Candidate> pending_;
};
}  // namespace hi

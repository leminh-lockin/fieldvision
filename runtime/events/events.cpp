#include "events/events.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <set>

#include <sqlite3.h>

#include "kinematics/impact.hpp"
#ifdef HI_HAVE_MOSQUITTO
#include <mosquitto.h>
#endif

namespace hi {
using json = nlohmann::json;
static const std::map<std::string, int> kRank{{"low", 0}, {"medium", 1}, {"high", 2}};

Clock Clock::now() {
  timespec m;
  clock_gettime(CLOCK_MONOTONIC, &m);
  return {int64_t(m.tv_sec) * 1000000000 + m.tv_nsec,
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count()};
}

std::string Clock::iso(int64_t t_ns, bool fn) const {
  const int64_t w = wall_ns + (t_ns - mono_ns);
  const time_t s = time_t(w / 1000000000);
  const int ms = int((w / 1000000) % 1000);
  tm g;
  gmtime_r(&s, &g);
  char buf[64];
  strftime(buf, sizeof buf, fn ? "%Y-%m-%dT%H-%M-%S" : "%Y-%m-%dT%H:%M:%S", &g);
  if (fn) return buf;
  char out[80];
  std::snprintf(out, sizeof out, "%s.%03dZ", buf, ms);
  return out;
}

static std::string suffix(std::optional<int> h, int track) {
  char b[32];
  if (h) std::snprintf(b, sizeof b, "%02d", *h);
  else std::snprintf(b, sizeof b, "t%d", track);
  return b;
}

std::string event_id(const Clock& c, int64_t t, std::optional<int> h, int track) {
  return c.iso(t) + "-" + suffix(h, track);
}

EventLog::EventLog(const std::string& path) {
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  if (sqlite3_open(path.c_str(), &db_) != SQLITE_OK) throw std::runtime_error("cannot open " + path);
  const char* schema =
      "CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, t_impact_ns INTEGER, helmet_id INTEGER,"
      " track_id INTEGER, level TEXT, peak_omega_rad_s REAL, delta_omega_rad_s REAL, orientation_quality TEXT,"
      " contact INTEGER, classifier_score REAL, clip_path TEXT, config_version TEXT, camera TEXT, status TEXT,"
      " payload TEXT, created_ns INTEGER, reviewed_by TEXT, review_label TEXT, review_note TEXT);"
      "CREATE INDEX IF NOT EXISTS events_t ON events(t_impact_ns);";
  sqlite3_exec(db_, schema, nullptr, nullptr, nullptr);
}
EventLog::~EventLog() { sqlite3_close(db_); }

void EventLog::write(const json& e) {
  std::lock_guard<std::mutex> l(m_);
  sqlite3_stmt* st;
  sqlite3_prepare_v2(db_,
                     "INSERT OR REPLACE INTO events (event_id,t_impact_ns,helmet_id,track_id,level,peak_omega_rad_s,"
                     "delta_omega_rad_s,orientation_quality,contact,classifier_score,clip_path,config_version,camera,"
                     "status,payload,created_ns) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     -1, &st, nullptr);
  auto txt = [&](int i, const json& v) {
    if (v.is_null()) sqlite3_bind_null(st, i);
    else sqlite3_bind_text(st, i, v.get<std::string>().c_str(), -1, SQLITE_TRANSIENT);
  };
  auto num = [&](int i, const json& v) {
    if (v.is_null()) sqlite3_bind_null(st, i);
    else sqlite3_bind_double(st, i, v.get<double>());
  };
  txt(1, e["event_id"]);
  sqlite3_bind_int64(st, 2, e["t_impact_ns"].get<int64_t>());
  if (e["helmet_id"].is_null()) sqlite3_bind_null(st, 3);
  else sqlite3_bind_int(st, 3, e["helmet_id"].get<int>());
  sqlite3_bind_int(st, 4, e["track_id"].get<int>());
  txt(5, e["level"]);
  num(6, e["peak_omega_rad_s"]);
  num(7, e["delta_omega_rad_s"]);
  txt(8, e["orientation_quality"]);
  sqlite3_bind_int(st, 9, e["contact"].get<bool>());
  num(10, e["classifier_score"]);
  txt(11, e["clip_path"]);
  txt(12, e["config_version"]);
  txt(13, e["camera"]);
  txt(14, e["status"]);
  const std::string p = e.dump();
  sqlite3_bind_text(st, 15, p.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int64(st, 16, Clock::now().wall_ns);
  sqlite3_step(st);
  sqlite3_finalize(st);
}

void EventLog::set_clip(const std::string& id, const std::string& path) {
  std::lock_guard<std::mutex> l(m_);
  sqlite3_stmt* st;
  sqlite3_prepare_v2(db_, "UPDATE events SET clip_path=?, payload=json_set(payload,'$.clip_path',?) WHERE event_id=?",
                     -1, &st, nullptr);
  sqlite3_bind_text(st, 1, path.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_text(st, 2, path.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_text(st, 3, id.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_step(st);
  sqlite3_finalize(st);
}

Publisher::Publisher(bool enabled, const std::string& host, int port, std::string ta, std::string tc)
    : topic_alerts(std::move(ta)), topic_clips(std::move(tc)) {
#ifdef HI_HAVE_MOSQUITTO
  if (enabled) {
    mosquitto_lib_init();
    mq_ = mosquitto_new("head-impact-jetson", true, nullptr);
    mosquitto_connect_async(mq_, host.c_str(), port, 30);
    mosquitto_loop_start(mq_);
  }
#else
  if (enabled) std::cerr << "MQTT requested but built without libmosquitto: events are logged only\n";
  (void)host, (void)port;
#endif
}
Publisher::~Publisher() {
#ifdef HI_HAVE_MOSQUITTO
  if (mq_) {
    mosquitto_disconnect(mq_);
    mosquitto_loop_stop(mq_, false);
    mosquitto_destroy(mq_);
    mosquitto_lib_cleanup();
  }
#endif
}
void Publisher::publish(const std::string& topic, const json& payload) {
  const std::string s = payload.dump();
#ifdef HI_HAVE_MOSQUITTO
  if (mq_) {
    mosquitto_publish(mq_, nullptr, topic.c_str(), int(s.size()), s.data(), 1, false);
    return;
  }
#endif
  std::cout << "[" << topic << "] " << s << std::endl;
}

EventSink::EventSink(const Thresholds& thr, Clock clock, EventLog& log, Publisher& pub, std::string clip_dir,
                     ClipRequest clips, int n_cameras)
    : thr_(thr), clock_(clock), log_(log), pub_(pub), clip_dir_(std::move(clip_dir)), clips_(std::move(clips)),
      n_cams_(n_cameras) {
  dedup_ns_ = int64_t(thr.get_or("dedup.per_track_s", 0.5) * 1e9);
  merge_ns_ = int64_t(thr.get_or("dedup.cross_camera_s", 0.05) * 1e9);
}

static bool same_impact(const Candidate& a, const Candidate& b) {
  if (a.camera == b.camera) return false;
  for (int t : a.tag_ids)
    if (std::count(b.tag_ids.begin(), b.tag_ids.end(), t)) return true;
  return a.helmet_id && a.helmet_id == b.helmet_id;
}

static Candidate merge(Candidate a, const Candidate& b) {
  if (kRank.at(b.level) > kRank.at(a.level)) a.level = b.level, a.track_id = b.track_id;
  auto mx = [](std::optional<double> x, std::optional<double> y) -> std::optional<double> {
    if (!x) return y;
    if (!y) return x;
    return std::max(*x, *y);
  };
  a.peak_omega = mx(a.peak_omega, b.peak_omega);
  a.delta_omega = mx(a.delta_omega, b.delta_omega);
  a.classifier_score = mx(a.classifier_score, b.classifier_score);
  a.contact = a.contact || b.contact;
  std::set<std::string> tr(a.triggers.begin(), a.triggers.end());
  tr.insert(b.triggers.begin(), b.triggers.end());
  a.triggers.assign(tr.begin(), tr.end());
  std::set<int> tags(a.tag_ids.begin(), a.tag_ids.end());
  tags.insert(b.tag_ids.begin(), b.tag_ids.end());
  a.tag_ids.assign(tags.begin(), tags.end());
  auto q = [](const std::string& s) { return s == "unknown" ? 0 : (s == "1_tag" ? 1 : std::stoi(s)); };
  if (q(b.orientation_quality) > q(a.orientation_quality)) a.orientation_quality = b.orientation_quality;
  if (!a.helmet_id) a.helmet_id = b.helmet_id;
  a.cameras = {a.camera, b.camera};
  std::sort(a.cameras.begin(), a.cameras.end());
  return a;
}

std::vector<json> EventSink::handle(std::vector<Candidate> cands, int64_t now, double proc) {
  std::vector<Candidate> ready;
  for (auto& c : cands) {
    c.level = score(c, thr_);
    if (n_cams_ <= 1) {
      ready.push_back(c);
      continue;
    }
    bool merged = false;
    for (auto& p : pending_)
      if (same_impact(p, c) && std::llabs(p.t_impact_ns - c.t_impact_ns) <= merge_ns_) {
        p = merge(p, c);
        merged = true;
        break;
      }
    if (!merged) pending_.push_back(c);
  }
  for (auto it = pending_.begin(); it != pending_.end();)
    if (now - it->t_decided_ns >= merge_ns_) ready.push_back(*it), it = pending_.erase(it);
    else ++it;
  std::vector<json> out;
  for (auto& c : ready)
    if (auto r = emit(c, proc)) out.push_back(*r);
  return out;
}

std::vector<json> EventSink::flush(int64_t now) {
  std::vector<json> out;
  for (auto& c : pending_)
    if (auto r = emit(c, -1)) out.push_back(*r);
  pending_.clear();
  (void)now;
  return out;
}

std::optional<json> EventSink::emit(Candidate c, double proc) {
  const auto key = std::make_pair(c.camera, c.track_id);
  auto it = last_.find(key);
  auto status = [](const std::string& lv) { return lv == "high" ? "alerted" : (lv == "medium" ? "review" : "logged"); };
  auto opt = [](const std::optional<double>& v) { return v ? json(std::round(*v * 1000) / 1000) : json(nullptr); };
  if (it != last_.end() && std::llabs(c.t_impact_ns - it->second.first) < dedup_ns_) {
    json& rec = records_[it->second.second];
    if (kRank.at(c.level) <= kRank.at(rec["level"].get<std::string>())) return std::nullopt;
    rec["level"] = c.level;  // upgrade in place
    rec["status"] = status(c.level);
    log_.write(rec);
    if (c.level == "high") pub_.publish(pub_.topic_alerts, rec);
    return rec;
  }
  const std::string id = event_id(clock_, c.t_impact_ns, c.helmet_id, c.track_id);
  last_[key] = {c.t_impact_ns, id};
  json e = {{"event_id", id},
            {"t_impact_ns", c.t_impact_ns},
            {"helmet_id", c.helmet_id ? json(*c.helmet_id) : json(nullptr)},
            {"track_id", c.track_id},
            {"level", c.level},
            {"peak_omega_rad_s", opt(c.peak_omega)},
            {"delta_omega_rad_s", opt(c.delta_omega)},
            {"orientation_quality", c.orientation_quality},
            {"contact", c.contact},
            {"classifier_score", opt(c.classifier_score)},
            {"clip_path", nullptr},
            {"config_version", thr_.version},
            {"camera", c.camera},
            {"cameras", c.cameras},
            {"triggers", c.triggers},
            {"tag_ids", c.tag_ids},
            {"dv_widths_s", opt(c.dv_widths_s)},
            {"wall_time", clock_.iso(c.t_impact_ns)},
            {"latency_algo_s", (c.t_decided_ns - c.t_impact_ns) * 1e-9},
            {"latency_proc_s", proc >= 0 ? json(proc) : json(nullptr)},
            {"status", status(c.level)}};
  if ((c.level == "high" || c.level == "medium") && clips_) {
    const std::string path = clip_dir_ + "/" + clock_.iso(c.t_impact_ns, true) + "-" + suffix(c.helmet_id, c.track_id) + ".mp4";
    e["clip_path"] = path;
    clips_(c.t_impact_ns, path, [this, id, lv = c.level, h = e["helmet_id"]](const std::string& p) {
      log_.set_clip(id, p);
      pub_.publish(pub_.topic_clips, {{"event_id", id}, {"clip_path", p}, {"level", lv}, {"helmet_id", h}});
    });
  }
  records_[id] = e;
  log_.write(e);
  if (c.level == "high") pub_.publish(pub_.topic_alerts, e);
  return e;
}
}  // namespace hi

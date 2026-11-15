// head_impact: the production pipeline (spec "Runtime and latency"). One process, threads
// joined by bounded queues: capture -> {detector (latest frame only), pose (every frame)}
// -> kinematics -> events; the encoder branch runs beside it.
//
//   head_impact --session data/sessions/bench_01 --detector tags --sequential
//   head_impact --csi 0 --detector trt --engine helmet_fp16.engine --mqtt
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <queue>
#include <thread>

#include <nlohmann/json.hpp>

#include "capture/capture.hpp"
#include "clips/clips.hpp"
#include "common/config.hpp"
#include "common/queue.hpp"
#include "detect/detector.hpp"
#include "events/events.hpp"
#include "kinematics/impact.hpp"
#include "pose/pose_solver.hpp"
#include "track/bytetrack.hpp"

using namespace hi;
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {
struct Args {
  std::string session, csi, configs = "configs", out = "data/runs/latest", detector = "tags", engine,
                           thresholds, tags, camera_cfg;
  int stride = 0;
  bool sequential = false, mqtt = false, no_clips = false;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto v = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (k == "--session") a.session = v();
    else if (k == "--csi") a.csi = v();
    else if (k == "--configs") a.configs = v();
    else if (k == "--out") a.out = v();
    else if (k == "--detector") a.detector = v();
    else if (k == "--engine") a.engine = v();
    else if (k == "--thresholds") a.thresholds = v();
    else if (k == "--tags") a.tags = v();
    else if (k == "--camera") a.camera_cfg = v();
    else if (k == "--stride") a.stride = std::stoi(v());
    else if (k == "--sequential") a.sequential = true;
    else if (k == "--mqtt") a.mqtt = true;
    else if (k == "--no-clips") a.no_clips = true;
    else {
      std::cerr << "usage: head_impact (--session DIR | --csi SENSOR_ID) [--detector tags|trt --engine F]\n"
                   "  [--stride N] [--sequential] [--mqtt] [--no-clips] [--out DIR] [--configs DIR]\n"
                   "  [--thresholds F] [--tags F] [--camera F]\n";
      std::exit(k == "--help" ? 0 : 2);
    }
  }
  return a;
}

class Pool {  // pose worker pool; each worker owns its AprilTag detector
 public:
  Pool(int n, const TagDetectorParams& p) {
    for (int i = 0; i < n; ++i) {
      dets_.push_back(std::make_unique<TagDetector>(p));
      th_.emplace_back([this, i] {
        for (;;) {
          std::function<void(TagDetector&)> job;
          {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [&] { return stop_ || !q_.empty(); });
            if (stop_ && q_.empty()) return;
            job = std::move(q_.front());
            q_.pop();
          }
          job(*dets_[i]);
        }
      });
    }
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> l(m_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  template <class F>
  auto submit(F f) {
    auto task = std::make_shared<std::packaged_task<decltype(f(std::declval<TagDetector&>()))(TagDetector&)>>(f);
    auto fut = task->get_future();
    {
      std::lock_guard<std::mutex> l(m_);
      q_.push([task](TagDetector& d) { (*task)(d); });
    }
    cv_.notify_one();
    return fut;
  }

 private:
  std::vector<std::unique_ptr<TagDetector>> dets_;
  std::vector<std::thread> th_;
  std::queue<std::function<void(TagDetector&)>> q_;
  std::mutex m_;
  std::condition_variable cv_;
  bool stop_ = false;
};

struct Timer {
  std::map<std::string, std::vector<double>> ms;
  std::mutex m;
  void add(const std::string& k, double v) {
    std::lock_guard<std::mutex> l(m);
    ms[k].push_back(v);
  }
  json summary() {
    json j;
    for (auto& [k, v] : ms) {
      auto s = v;
      std::sort(s.begin(), s.end());
      double sum = 0;
      for (double x : s) sum += x;
      j[k] = {{"n", s.size()}, {"mean_ms", sum / s.size()}, {"p50_ms", s[s.size() / 2]},
              {"p99_ms", s[std::min(s.size() - 1, size_t(s.size() * 0.99))]}, {"max_ms", s.back()}};
    }
    return j;
  }
};
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

int main(int argc, char** argv) {
  const Args a = parse(argc, argv);
  const auto P = PipelineConfig::load(a.configs + "/pipeline.yaml");
  const Camera cam = Camera::load(a.camera_cfg.empty() ? a.configs + "/camera.yaml" : a.camera_cfg);
  const TagMap map = TagMap::load(a.tags.empty() ? a.configs + "/helmet_tags.yaml" : a.tags);
  const Thresholds thr = Thresholds::load(a.thresholds.empty() ? a.configs + "/thresholds.yaml" : a.thresholds);
  for (auto& u : thr.unset()) std::cerr << "threshold unset (trigger OFF): " << u << "\n";
  if (!cam.calibrated) std::cerr << "WARNING: camera not calibrated (placeholder intrinsics)\n";
  fs::create_directories(a.out);

  std::unique_ptr<Source> src;
  if (!a.session.empty()) {
    src = std::make_unique<SessionSource>(a.session);
  } else {
    std::string g = P.str("camera.gst_capture", "");
    auto rep = [&](const std::string& k, const std::string& v) {
      for (size_t p; (p = g.find(k)) != std::string::npos;) g.replace(p, k.size(), v);
    };
    rep("{sensor_id}", a.csi);
    rep("{width}", std::to_string(cam.width));
    rep("{height}", std::to_string(cam.height));
    rep("{fps}", std::to_string(int(cam.fps)));
    rep("{segment_dir}", a.out + "/segments");
    fs::create_directories(a.out + "/segments");
    src = make_gst_source(g, "cam0");
  }
  Clock clock{src->anchor_mono_ns, src->anchor_wall_ns};
  if (!clock.mono_ns) clock = Clock::now();

  TagDetectorParams tp;
  tp.decimate = P.num("apriltag.decimate", 1.0);
  tp.quad_sigma = P.num("apriltag.quad_sigma", 0.8);
  tp.min_margin = P.num("apriltag.min_decision_margin", 30);
  tp.crop_enlarge = P.num("apriltag.crop_enlarge", 1.2);
  tp.subpix_win = int(P.num("apriltag.subpix_win", 2));
  tp.upsample_below_px = int(P.num("apriltag.upsample_below_px", 120));
  PoseParams pp{P.num("pose.max_reproj_px", 2.0), P.num("pose.max_omega_rad_s", 120), P.num("pose.sigma_floor_px", 0.3),
                P.num("pose.ippe_ambiguity_ratio", 1.3), P.num("pose.max_prev_age_s", 0.1)};
  SmootherParams sp{P.num("kinematics.lag_s", 0.25), cam.fps, P.num("kinematics.accel_psd", 1e3),
                    P.num("kinematics.maneuver_nis", 16), P.num("kinematics.maneuver_scale", 400),
                    P.num("kinematics.omega0_sigma", 20), P.num("kinematics.max_bridge_s", 0.025),
                    P.num("kinematics.gap_reset_s", 0.25)};
  TrackerParams trp{P.num("tracker.track_high_thresh", 0.25), P.num("tracker.track_low_thresh", 0.1),
                    P.num("tracker.new_track_thresh", 0.25), P.num("tracker.match_thresh", 0.9),
                    P.num("tracker.track_buffer_s", 1.0)};
  const int stride = a.stride ? a.stride : int(P.num("detector.stride", 1));

  std::unique_ptr<Detector> det;
  if (a.detector == "trt") det = make_trt_detector(a.engine, int(P.num("detector.imgsz", 640)), float(P.num("detector.conf", 0.1)));
  else det = std::make_unique<TagSeedDetector>(map, tp);
  ByteTracker tracker(trp);
  std::mutex tracker_m;
  PoseSolver solver(cam, map, pp);
  Pool pool(int(P.num("pose.workers", 4)), tp);
  KinematicsEngine engine("cam0", cam.fps, thr, sp, P.num("kinematics.max_omega_rad_s", 120));

  SegmentIndex segs(a.out + "/segments", cam.fps, P.num("events.segment_s", 1.0), P.num("events.keep_segments_s", 10));
  std::unique_ptr<SoftwareEncoder> enc;
  std::unique_ptr<ClipBuilder> clips;
  if (!a.no_clips) {
    if (!src->hardware_segments())
      enc = std::make_unique<SoftwareEncoder>(a.out + "/segments", cam.width, cam.height, cam.fps,
                                              P.num("events.segment_s", 1.0));
    clips = std::make_unique<ClipBuilder>(segs, P.num("events.clip_pre_s", 2), P.num("events.clip_post_s", 2));
  }
  EventLog log(a.out + "/events.sqlite");
  Publisher pub(a.mqtt || P.num("events.mqtt.enabled", 0) > 0, P.str("events.mqtt.host", "localhost"),
                int(P.num("events.mqtt.port", 1883)), P.str("events.mqtt.topic_alerts", "impact/alerts"),
                P.str("events.mqtt.topic_clips", "impact/clips"));
  EventSink sink(thr, clock, log, pub, a.out + "/clips",
                 clips ? EventSink::ClipRequest([&](int64_t t, const std::string& p, auto done) {
                   clips->request(t, p, done);
                 })
                       : EventSink::ClipRequest(),
                 1);

  std::ofstream poses_csv(a.out + "/poses.csv"), sm_csv(a.out + "/smoothed.csv");
  poses_csv << "t_capture_ns,track_id,helmet_id,qw,qx,qy,qz,tx,ty,tz,reproj_err,n_tags,tag_ids,status,x0,y0,x1,y1\n";
  sm_csv << "t0_ns,t1_ns,track_id,helmet_id,qw,qx,qy,qz,wx,wy,wz\n";
  std::map<int, std::optional<int>> helmet_of_track;
  std::mutex helmet_m;
  engine.on_omega = [&](int tid, int64_t t0, int64_t t1, const Quat& q, const Vec3& w) {
    std::optional<int> h;
    {
      std::lock_guard<std::mutex> l(helmet_m);
      h = helmet_of_track[tid];
    }
    sm_csv << t0 << "," << t1 << "," << tid << "," << (h ? std::to_string(*h) : "") << "," << q.w() << "," << q.x()
           << "," << q.y() << "," << q.z() << "," << w.x() << "," << w.y() << "," << w.z() << "\n";
  };

  Timer timer;
  std::atomic<uint64_t> frames{0}, det_frames{0}, pose_valid{0}, pose_attempts{0}, pose_overload{0};
  std::map<std::string, int> levels;
  std::map<int, PoseResult> prev;
  std::vector<json> all_events;

  auto run_detector = [&](const Frame& f) {
    auto t0 = std::chrono::steady_clock::now();
    auto d = det->detect(f.gray);
    timer.add("detector", ms_since(t0));
    std::lock_guard<std::mutex> l(tracker_m);
    tracker.update(d, f.t_ns * 1e-9);
    ++det_frames;
  };
  auto run_pose = [&](const Frame& f, std::map<int, Box>& boxes, std::map<int, PoseResult>& poses) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::pair<int, Box>> tr;
    std::map<int, std::optional<int>> hints;
    {
      std::lock_guard<std::mutex> l(tracker_m);
      tr = tracker.predict(f.t_ns * 1e-9);
      for (auto& [id, b] : tr) hints[id] = tracker.helmet_of(id);
    }
    std::vector<std::pair<int, std::future<PoseResult>>> futs;
    for (auto& [id, b] : tr) {
      boxes[id] = b;
      const PoseResult* pv = prev.count(id) ? &prev[id] : nullptr;
      futs.emplace_back(id, pool.submit([&, id = id, b = b, pv, h = hints[id]](TagDetector& td) {
        auto dets = td.detect(f.gray, &b);
        return solver.solve(f.t_ns, id, dets, pv, h);
      }));
    }
    for (auto& [id, fu] : futs) {
      PoseResult r = fu.get();
      ++pose_attempts;
      if (r.valid()) ++pose_valid, prev[id] = r;
      if (r.helmet_id) {
        std::lock_guard<std::mutex> l(tracker_m);
        tracker.vote_helmet(id, *r.helmet_id);
        std::lock_guard<std::mutex> l2(helmet_m);
        helmet_of_track[id] = r.helmet_id;
      }
      const Box& b = boxes[id];
      poses_csv << f.t_ns << "," << id << "," << (r.helmet_id ? std::to_string(*r.helmet_id) : "") << ",";
      if (r.valid())
        poses_csv << r.q->w() << "," << r.q->x() << "," << r.q->y() << "," << r.q->z() << "," << r.t_cam.x() << ","
                  << r.t_cam.y() << "," << r.t_cam.z() << ",";
      else poses_csv << "nan,nan,nan,nan,nan,nan,nan,";
      poses_csv << (r.reproj_err >= 0 ? std::to_string(r.reproj_err) : "") << "," << r.n_tags << ",";
      for (size_t i = 0; i < r.tag_ids.size(); ++i) poses_csv << (i ? " " : "") << r.tag_ids[i];
      poses_csv << "," << (r.valid() ? "ok" : "orientation_unknown:" + r.reason) << "," << b[0] << "," << b[1]
                << "," << b[2] << "," << b[3] << "\n";
      poses[id] = std::move(r);
    }
    timer.add("pose", ms_since(t0));
  };
  auto run_events = [&](std::vector<Candidate> c, int64_t now, int64_t arrival) {
    auto t0 = std::chrono::steady_clock::now();
    timespec m;
    clock_gettime(CLOCK_MONOTONIC, &m);
    const double proc = arrival ? ((int64_t(m.tv_sec) * 1000000000 + m.tv_nsec) - arrival) * 1e-9 : -1;
    for (auto& e : sink.handle(std::move(c), now, proc)) {
      levels[e["level"].get<std::string>()]++;
      all_events.push_back(e);
    }
    timer.add("events", ms_since(t0));
  };

  const auto t_start = std::chrono::steady_clock::now();
  int64_t last_t = 0;
  if (a.sequential) {
    Frame f;
    while (src->next(f)) {
      auto t0 = std::chrono::steady_clock::now();
      ++frames;
      if (enc) enc->write(f.gray);
      segs.add_frame(f.t_ns);
      if (f.index % stride == 0) run_detector(f);
      std::map<int, Box> boxes;
      std::map<int, PoseResult> poses;
      run_pose(f, boxes, poses);
      auto tk = std::chrono::steady_clock::now();
      auto c = engine.update(f.t_ns, boxes, poses);
      timer.add("kinematics", ms_since(tk));
      run_events(std::move(c), f.t_ns, f.t_arrival_ns);
      last_t = f.t_ns;
      timer.add("frame_total", ms_since(t0));
    }
  } else {
    LatestSlot<Frame> det_slot;
    SpscRing<std::shared_ptr<Frame>> pose_q(size_t(P.num("queues.capture_to_pose", 64)));
    struct KinItem {
      std::shared_ptr<Frame> f;
      std::map<int, Box> boxes;
      std::map<int, PoseResult> poses;
    };
    SpscRing<std::shared_ptr<KinItem>> kin_q(size_t(P.num("queues.pose_to_kinematics", 256)));
    SpscRing<std::shared_ptr<std::pair<std::vector<Candidate>, std::shared_ptr<Frame>>>> ev_q(
        size_t(P.num("queues.kinematics_to_events", 256)));
    std::atomic<bool> cap_done{false}, first_det{false};
    std::thread capture([&] {
      for (;;) {
        auto f = std::make_shared<Frame>();
        if (!src->next(*f)) break;
        ++frames;
        if (enc) enc->write(f->gray);
        segs.add_frame(f->t_ns);
        det_slot.put(f);
        if (pose_q.push(f)) ++pose_overload;  // blocks, never drops
      }
      pose_q.push(nullptr);
      cap_done = true;
    });
    std::thread detector([&] {
      for (;;) {
        auto f = det_slot.take();
        if (!f) {
          if (cap_done) break;
          std::this_thread::sleep_for(std::chrono::microseconds(200));
          continue;
        }
        if (f->index % stride == 0 || stride == 1) run_detector(*f);
        first_det = true;
      }
      first_det = true;
    });
    std::thread pose([&] {
      for (;;) {
        auto f = pose_q.pop();
        if (!f) {
          kin_q.push(nullptr);
          return;
        }
        while (!first_det) std::this_thread::sleep_for(std::chrono::microseconds(200));
        auto it = std::make_shared<KinItem>();
        it->f = f;
        run_pose(*f, it->boxes, it->poses);
        kin_q.push(it);
      }
    });
    std::thread kin([&] {
      for (;;) {
        auto it = kin_q.pop();
        if (!it) {
          ev_q.push(nullptr);
          return;
        }
        auto t0 = std::chrono::steady_clock::now();
        auto c = engine.update(it->f->t_ns, it->boxes, it->poses);
        timer.add("kinematics", ms_since(t0));
        last_t = it->f->t_ns;
        if (!c.empty()) ev_q.push(std::make_shared<std::pair<std::vector<Candidate>, std::shared_ptr<Frame>>>(std::move(c), it->f));
      }
    });
    std::thread events([&] {
      for (;;) {
        auto it = ev_q.pop();
        if (!it) return;
        run_events(std::move(it->first), it->second->t_ns, it->second->t_arrival_ns);
      }
    });
    for (auto* t : {&capture, &detector, &pose, &kin, &events}) t->join();
  }
  run_events(engine.finish(), last_t, 0);
  for (auto& e : sink.flush(last_t)) all_events.push_back(e);
  enc.reset();  // closes the last segment
  if (clips) clips->close();
  const double wall = ms_since(t_start) / 1000;
  json run = {{"frames", frames.load()},
              {"fps", cam.fps},
              {"wall_s", wall},
              {"throughput_fps", frames / std::max(wall, 1e-9)},
              {"counters", {{"detector_frames", det_frames.load()}, {"pose_valid", pose_valid.load()},
                            {"pose_attempts", pose_attempts.load()}, {"pose_queue_full", pose_overload.load()}}},
              {"tag_coverage", pose_attempts ? double(pose_valid) / pose_attempts : 0.0},
              {"stages", timer.summary()},
              {"thresholds_version", thr.version},
              {"events", all_events}};
  std::ofstream(a.out + "/run.json") << run.dump(2);
  std::cout << "frames " << frames << "  throughput " << run["throughput_fps"].get<double>() << " fps  events high="
            << levels["high"] << " medium=" << levels["medium"] << " low=" << levels["low"] << "\n";
  return 0;
}

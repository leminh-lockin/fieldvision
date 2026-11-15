#include "clips/clips.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace hi {
namespace fs = std::filesystem;

SegmentIndex::SegmentIndex(std::string dir, double fps, double seg_s, double keep_s)
    : dir_(std::move(dir)), per_seg_(std::max(1, int(std::lround(fps * seg_s)))),
      keep_(std::max(2, int(std::ceil(keep_s / seg_s)))) {
  fs::create_directories(dir_);
}

void SegmentIndex::add_frame(int64_t t_ns) {
  std::lock_guard<std::mutex> l(m_);
  t_.push_back(t_ns);
  // keep stamps for keep_ + 2 segments (the files beyond are rotated by splitmuxsink /
  // removed here for the software encoder)
  const size_t max_n = size_t(per_seg_) * (keep_ + 2);
  while (t_.size() > max_n) t_.pop_front(), ++first_;
  const int64_t n = first_ + int64_t(t_.size());
  if (n % per_seg_ == 1) {
    const int64_t old = (n - 1) / per_seg_ - keep_;
    if (old >= 0) {
      char name[32];
      std::snprintf(name, sizeof name, "seg_%05lld.mp4", (long long)old);
      std::error_code ec;
      fs::remove(fs::path(dir_) / name, ec);
    }
  }
}

void SegmentIndex::range(int64_t t0, int64_t t1, int64_t& a, int64_t& b, int64_t& n, int64_t& last_t) const {
  std::lock_guard<std::mutex> l(m_);
  a = first_ + (std::lower_bound(t_.begin(), t_.end(), t0) - t_.begin());
  b = first_ + (std::upper_bound(t_.begin(), t_.end(), t1) - t_.begin()) - 1;
  n = first_ + int64_t(t_.size());
  last_t = t_.empty() ? 0 : t_.back();
}

int64_t SegmentIndex::t_of(int64_t f) const {
  std::lock_guard<std::mutex> l(m_);
  return (f >= first_ && f - first_ < int64_t(t_.size())) ? t_[f - first_] : -1;
}

SoftwareEncoder::SoftwareEncoder(const std::string& dir, int w, int h, double fps, double seg_s) {
  const int gop = std::max(1, int(std::lround(fps * seg_s)));
  std::ostringstream cmd;
  cmd << "ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt gray -s " << w << "x" << h << " -r " << fps
      << " -i - -c:v libx264 -preset ultrafast -tune zerolatency -crf 20 -pix_fmt yuv420p -g " << gop
      << " -keyint_min " << gop << " -sc_threshold 0 -f segment -segment_time " << seg_s
      << " -break_non_keyframes 0 -reset_timestamps 1 -segment_format mp4 '" << dir << "/seg_%05d.mp4'";
  pipe_ = popen(cmd.str().c_str(), "w");
}
SoftwareEncoder::~SoftwareEncoder() {
  if (pipe_) pclose(pipe_);
}
void SoftwareEncoder::write(const cv::Mat& g) {
  if (!pipe_) return;
  if (g.isContinuous()) fwrite(g.data, 1, g.total(), pipe_);
  else
    for (int r = 0; r < g.rows; ++r) fwrite(g.ptr(r), 1, g.cols, pipe_);
}

ClipBuilder::ClipBuilder(SegmentIndex& idx, double pre_s, double post_s)
    : idx_(idx), pre_(int64_t(pre_s * 1e9)), post_(int64_t(post_s * 1e9)), th_([this] { run(); }) {}
ClipBuilder::~ClipBuilder() { close(); }

void ClipBuilder::request(int64_t t, const std::string& out, std::function<void(const std::string&)> done) {
  std::lock_guard<std::mutex> l(m_);
  pending_.push_back({t, out, std::move(done)});
  cv_.notify_one();
}

void ClipBuilder::close() {
  {
    std::lock_guard<std::mutex> l(m_);
    if (stop_) return;
    stop_ = true;
  }
  cv_.notify_one();
  if (th_.joinable()) th_.join();
}

void ClipBuilder::run() {
  for (;;) {
    std::vector<Req> todo;
    bool stopping;
    {
      std::unique_lock<std::mutex> l(m_);
      cv_.wait_for(l, std::chrono::milliseconds(50));
      stopping = stop_;
      if (stopping && pending_.empty()) return;
      todo = pending_;
    }
    for (auto& r : todo) {
      int64_t a, b, n, last_t;
      idx_.range(r.t - pre_, r.t + post_, a, b, n, last_t);
      const int64_t seg_last = std::max<int64_t>(b, 0) / idx_.frames_per_segment();
      const bool closed = n > (seg_last + 1) * idx_.frames_per_segment() + 1;  // next segment started
      if (!stopping && !(last_t >= r.t + post_ && closed)) continue;
      {
        std::lock_guard<std::mutex> l(m_);
        pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
                                      [&](const Req& x) { return x.out == r.out; }),
                       pending_.end());
      }
      if (cut(a, b, r.out) && r.done) r.done(r.out);
    }
  }
}

bool ClipBuilder::cut(int64_t a, int64_t b, const std::string& out) {
  if (b < a) return false;
  const int ps = idx_.frames_per_segment();
  fs::create_directories(fs::path(out).parent_path());
  const std::string list = out + ".txt";
  std::ofstream f(list);
  int64_t first_seg = -1;
  for (int64_t s = a / ps; s <= b / ps; ++s) {
    char name[32];
    std::snprintf(name, sizeof name, "seg_%05lld.mp4", (long long)s);
    const fs::path p = fs::absolute(fs::path(idx_.dir()) / name);
    if (!fs::exists(p)) continue;
    if (first_seg < 0) first_seg = s;
    f << "file '" << p.string() << "'\n";
  }
  f.close();
  if (first_seg < 0) return false;
  // Segment-accurate stream copy: no re-encode on the Jetson CPU. The clip starts at a
  // segment boundary (<= 1 s before the requested pre-roll); the sidecar CSV maps clip
  // frames to capture times.
  const std::string cmd = "ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i '" + list +
                          "' -c copy -movflags +faststart '" + out + "'";
  const int rc = std::system(cmd.c_str());
  fs::remove(list);
  if (rc != 0) return false;
  std::ofstream csv(fs::path(out).replace_extension(".frames.csv"));
  csv << "clip_frame,t_capture_ns\n";
  const int64_t f0 = first_seg * ps;
  for (int64_t fr = f0; fr <= (b / ps + 1) * ps - 1; ++fr) {
    const int64_t t = idx_.t_of(fr);
    if (t >= 0) csv << (fr - f0) << "," << t << "\n";
  }
  return true;
}
}  // namespace hi

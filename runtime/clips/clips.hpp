// Rolling 1 s H.264 segments (last 10 s) + impact clips cut from them.
// Jetson: segments come from the capture pipeline's nvv4l2h264enc ! splitmuxsink branch;
// this class only indexes frames and assembles clips. Elsewhere `SoftwareEncoder` feeds an
// ffmpeg process (libx264) the same way the Python prototype does.
#pragma once
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/types.hpp"

namespace hi {
class SegmentIndex {
 public:
  SegmentIndex(std::string dir, double fps, double segment_s, double keep_s);
  void add_frame(int64_t t_ns);  // call for every encoded frame, in order
  std::string dir() const { return dir_; }
  int frames_per_segment() const { return per_seg_; }
  // [first frame, last frame] covering [t0, t1], and total frames so far
  void range(int64_t t0, int64_t t1, int64_t& a, int64_t& b, int64_t& n, int64_t& last_t) const;
  int64_t t_of(int64_t frame) const;

 private:
  std::string dir_;
  int per_seg_, keep_;
  mutable std::mutex m_;
  std::deque<int64_t> t_;
  int64_t first_ = 0;  // frame number of t_.front()
};

class SoftwareEncoder {
 public:
  SoftwareEncoder(const std::string& dir, int w, int h, double fps, double segment_s);
  ~SoftwareEncoder();
  void write(const cv::Mat& gray);

 private:
  FILE* pipe_ = nullptr;
};

class ClipBuilder {
 public:
  ClipBuilder(SegmentIndex& idx, double pre_s, double post_s);
  ~ClipBuilder();
  void request(int64_t t_impact_ns, const std::string& out, std::function<void(const std::string&)> done);
  void close();

 private:
  void run();
  bool cut(int64_t a, int64_t b, const std::string& out);
  SegmentIndex& idx_;
  int64_t pre_, post_;
  struct Req {
    int64_t t;
    std::string out;
    std::function<void(const std::string&)> done;
  };
  std::vector<Req> pending_;
  std::mutex m_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread th_;
};
}  // namespace hi

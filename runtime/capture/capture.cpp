#include "capture/capture.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <chrono>

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#ifdef HI_HAVE_GSTREAMER
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#endif

namespace hi {
static int64_t mono_now() {
  timespec m;
  clock_gettime(CLOCK_MONOTONIC, &m);
  return int64_t(m.tv_sec) * 1000000000 + m.tv_nsec;
}

SessionSource::SessionSource(const std::string& dir, const std::string& camera) : camera_(camera) {
  std::ifstream js(dir + "/session.json");
  if (!js) throw std::runtime_error("no session.json in " + dir);
  const auto meta = nlohmann::json::parse(js);
  const auto& c = meta["cameras"][camera];
  cap_.open(dir + "/" + c["video"].get<std::string>());
  if (!cap_.isOpened()) throw std::runtime_error("cannot open session video");
  fps_ = cap_.get(cv::CAP_PROP_FPS);
  std::ifstream fcsv(dir + "/" + c["frames"].get<std::string>());
  std::string line;
  std::getline(fcsv, line);
  while (std::getline(fcsv, line)) t_.push_back(std::stoll(line.substr(line.find(',') + 1)));
  if (meta.contains("clock_anchor")) {
    anchor_mono_ns = meta["clock_anchor"]["mono_ns"].get<int64_t>();
    anchor_wall_ns = meta["clock_anchor"]["wall_ns"].get<int64_t>();
  }
}

bool SessionSource::next(Frame& f) {
  cv::Mat img;
  if (i_ >= t_.size() || !cap_.read(img)) return false;
  if (img.channels() == 3) cv::cvtColor(img, f.gray, cv::COLOR_BGR2GRAY);
  else f.gray = img;
  f.camera = camera_;
  f.index = int64_t(i_);
  f.t_ns = t_[i_++];
  f.t_arrival_ns = mono_now();
  return true;
}

#ifdef HI_HAVE_GSTREAMER
class GstSource : public Source {
 public:
  GstSource(const std::string& desc, const std::string& camera) : camera_(camera) {
    gst_init(nullptr, nullptr);
    GError* err = nullptr;
    pipe_ = gst_parse_launch(desc.c_str(), &err);
    if (!pipe_) throw std::runtime_error(std::string("gst: ") + (err ? err->message : "parse failed"));
    sink_ = gst_bin_get_by_name(GST_BIN(pipe_), "frames");
    if (!sink_) throw std::runtime_error("gst pipeline needs an appsink named 'frames'");
    gst_element_set_state(pipe_, GST_STATE_PLAYING);
    anchor_mono_ns = mono_now();
    anchor_wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::system_clock::now().time_since_epoch()).count();
  }
  ~GstSource() override {
    gst_element_set_state(pipe_, GST_STATE_NULL);
    gst_object_unref(sink_);
    gst_object_unref(pipe_);
  }
  bool next(Frame& f) override {
    GstSample* s = gst_app_sink_pull_sample(GST_APP_SINK(sink_));
    if (!s) return false;
    GstBuffer* b = gst_sample_get_buffer(s);
    GstCaps* caps = gst_sample_get_caps(s);
    const GstStructure* st = gst_caps_get_structure(caps, 0);
    int w = 0, h = 0;
    gst_structure_get_int(st, "width", &w);
    gst_structure_get_int(st, "height", &h);
    GstMapInfo m;
    gst_buffer_map(b, &m, GST_MAP_READ);
    f.gray = cv::Mat(h, w, CV_8UC1, m.data).clone();  // Y plane, one copy into the queue
    gst_buffer_unmap(b, &m);
    // The pipeline clock is the system monotonic clock: capture time = base + PTS.
    const GstClockTime base = gst_element_get_base_time(pipe_);
    f.t_ns = int64_t(base + GST_BUFFER_PTS(b));
    f.t_arrival_ns = mono_now();
    f.camera = camera_;
    f.index = n_++;
    gst_sample_unref(s);
    return true;
  }
  double fps() const override { return 120.0; }
  bool hardware_segments() const override { return true; }

 private:
  GstElement *pipe_ = nullptr, *sink_ = nullptr;
  std::string camera_;
  int64_t n_ = 0;
};

std::unique_ptr<Source> make_gst_source(const std::string& p, const std::string& c) {
  return std::make_unique<GstSource>(p, c);
}
#else
std::unique_ptr<Source> make_gst_source(const std::string&, const std::string&) {
  throw std::runtime_error("built without GStreamer: live capture needs the Jetson build");
}
#endif
}  // namespace hi

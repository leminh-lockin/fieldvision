#include "detect/detector.hpp"

#include <fstream>
#include <map>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#ifdef HI_HAVE_TENSORRT
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#endif

namespace hi {
TagSeedDetector::TagSeedDetector(const TagMap& map, const TagDetectorParams& p)
    : map_(map), det_([&] {
        TagDetectorParams q = p;
        q.upsample_below_px = 0;
        return q;
      }()) {
  double r = 0;
  for (auto& [id, c] : map.corners)
    for (auto& v : c) r = std::max(r, v.norm());
  ratio_ = r / map.tag_size_m;
}

std::vector<Detection> TagSeedDetector::detect(const cv::Mat& gray) {
  std::map<int, std::vector<TagDet>> g;
  for (auto& d : det_.detect(gray))
    if (map_.helmet_of.count(d.id)) g[map_.helmet_of.at(d.id)].push_back(d);
  std::vector<Detection> out;
  for (auto& [h, ds] : g) {
    double side = 0, x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    cv::Point2d c(0, 0);
    for (auto& d : ds) {
      side = std::max(side, cv::norm(d.corners[0] - d.corners[2]) / std::sqrt(2.0));
      for (auto& p : d.corners) {
        c += p / (4.0 * ds.size());
        x0 = std::min(x0, p.x), y0 = std::min(y0, p.y), x1 = std::max(x1, p.x), y1 = std::max(y1, p.y);
      }
    }
    const double half = side * ratio_ * 1.05;
    out.push_back({{std::min(x0, c.x - half), std::min(y0, c.y - half), std::max(x1, c.x + half),
                    std::max(y1, c.y + half)},
                   float(std::min(1.0, 0.5 + 0.1 * ds.size()))});
  }
  return out;
}

#ifdef HI_HAVE_TENSORRT
namespace {
class Logger : public nvinfer1::ILogger {
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kWARNING) fprintf(stderr, "[TRT] %s\n", msg);
  }
} gLogger;

class TrtDetector : public Detector {
 public:
  TrtDetector(const std::string& path, int imgsz, float conf) : sz_(imgsz), conf_(conf) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read engine " + path);
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), {});
    rt_.reset(nvinfer1::createInferRuntime(gLogger));
    eng_.reset(rt_->deserializeCudaEngine(blob.data(), blob.size()));
    ctx_.reset(eng_->createExecutionContext());
    in_name_ = eng_->getIOTensorName(0);
    out_name_ = eng_->getIOTensorName(1);
    const auto od = eng_->getTensorShape(out_name_.c_str());  // YOLO26 end2end: [1, 300, 6]
    n_out_ = od.d[1], n_attr_ = od.d[2];
    cudaMalloc(&d_in_, 3 * sz_ * sz_ * sizeof(float));
    cudaMalloc(&d_out_, n_out_ * n_attr_ * sizeof(float));
    h_out_.resize(n_out_ * n_attr_);
    cudaStreamCreate(&stream_);
    ctx_->setTensorAddress(in_name_.c_str(), d_in_);
    ctx_->setTensorAddress(out_name_.c_str(), d_out_);
  }
  ~TrtDetector() override {
    cudaFree(d_in_);
    cudaFree(d_out_);
    cudaStreamDestroy(stream_);
  }
  std::vector<Detection> detect(const cv::Mat& gray) override {
    // letterbox to sz x sz, gray -> 3 channels, CHW float [0,1]
    const double r = std::min(double(sz_) / gray.cols, double(sz_) / gray.rows);
    const int nw = int(gray.cols * r), nh = int(gray.rows * r);
    const int px = (sz_ - nw) / 2, py = (sz_ - nh) / 2;
    cv::Mat rs, canvas(sz_, sz_, CV_8UC1, cv::Scalar(114));
    cv::resize(gray, rs, cv::Size(nw, nh));
    rs.copyTo(canvas(cv::Rect(px, py, nw, nh)));
    cv::Mat fl;
    canvas.convertTo(fl, CV_32F, 1.0 / 255);
    for (int c = 0; c < 3; ++c)
      cudaMemcpyAsync(static_cast<float*>(d_in_) + c * sz_ * sz_, fl.ptr<float>(), sz_ * sz_ * sizeof(float),
                      cudaMemcpyHostToDevice, stream_);
    ctx_->enqueueV3(stream_);
    cudaMemcpyAsync(h_out_.data(), d_out_, h_out_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    std::vector<Detection> out;
    for (int i = 0; i < n_out_; ++i) {
      const float* d = &h_out_[i * n_attr_];
      if (d[4] < conf_) continue;
      out.push_back({{(d[0] - px) / r, (d[1] - py) / r, (d[2] - px) / r, (d[3] - py) / r}, d[4]});
    }
    return out;
  }

 private:
  struct Del {
    template <class T>
    void operator()(T* p) const { delete p; }
  };
  int sz_;
  float conf_;
  std::unique_ptr<nvinfer1::IRuntime, Del> rt_;
  std::unique_ptr<nvinfer1::ICudaEngine, Del> eng_;
  std::unique_ptr<nvinfer1::IExecutionContext, Del> ctx_;
  std::string in_name_, out_name_;
  int n_out_ = 0, n_attr_ = 0;
  void *d_in_ = nullptr, *d_out_ = nullptr;
  std::vector<float> h_out_;
  cudaStream_t stream_{};
};
}  // namespace

std::unique_ptr<Detector> make_trt_detector(const std::string& e, int sz, float conf) {
  return std::make_unique<TrtDetector>(e, sz, conf);
}
#else
std::unique_ptr<Detector> make_trt_detector(const std::string&, int, float) {
  throw std::runtime_error("built without TensorRT: use --detector tags, or build on the Jetson");
}
#endif
}  // namespace hi

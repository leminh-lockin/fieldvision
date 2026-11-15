#include "pose/tag_detector.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

extern "C" {
#include "apriltag.h"
#include "tag36h11.h"
}

namespace hi {
TagDetector::TagDetector(const TagDetectorParams& p) : p_(p) {
  tf_ = tag36h11_create();
  td_ = apriltag_detector_create();
  apriltag_detector_add_family(td_, tf_);
  td_->quad_decimate = static_cast<float>(p.decimate);
  td_->quad_sigma = static_cast<float>(p.quad_sigma);
  td_->refine_edges = p.refine_edges;
  td_->decode_sharpening = 0.25;
  td_->nthreads = 1;
}

TagDetector::~TagDetector() {
  apriltag_detector_destroy(td_);
  tag36h11_destroy(tf_);
}

std::vector<TagDet> TagDetector::detect(const cv::Mat& gray, const Box* box) const {
  int x0 = 0, y0 = 0;
  cv::Mat crop = gray;
  if (box) {
    const double cx = ((*box)[0] + (*box)[2]) / 2, cy = ((*box)[1] + (*box)[3]) / 2;
    const double hw = ((*box)[2] - (*box)[0]) * p_.crop_enlarge / 2;
    const double hh = ((*box)[3] - (*box)[1]) * p_.crop_enlarge / 2;
    x0 = std::max(0, int(cx - hw));
    y0 = std::max(0, int(cy - hh));
    const int x1 = std::min(gray.cols, int(std::ceil(cx + hw)));
    const int y1 = std::min(gray.rows, int(std::ceil(cy + hh)));
    if (x1 - x0 < 8 || y1 - y0 < 8) return {};
    crop = gray(cv::Rect(x0, y0, x1 - x0, y1 - y0));
  }
  double scale = 1.0;
  cv::Mat work;
  if (p_.upsample_below_px > 0 && crop.cols < p_.upsample_below_px) {
    cv::resize(crop, work, cv::Size(), 2.0, 2.0, cv::INTER_LINEAR);
    scale = 2.0;
  } else {
    work = crop.isContinuous() ? crop : crop.clone();
  }
  image_u8_t im{work.cols, work.rows, static_cast<int32_t>(work.step), work.data};
  zarray_t* dets = apriltag_detector_detect(td_, &im);
  std::vector<TagDet> out;
  for (int i = 0; i < zarray_size(dets); ++i) {
    apriltag_detection_t* d;
    zarray_get(dets, i, &d);
    if (d->decision_margin < p_.min_margin) continue;
    std::vector<cv::Point2f> c(4);
    for (int k = 0; k < 4; ++k) c[k] = cv::Point2f(float(d->p[k][0]), float(d->p[k][1]));
    if (p_.subpix_win > 0) {
      double side = 1e9;
      for (int k = 0; k < 4; ++k) side = std::min(side, double(cv::norm(c[k] - c[(k + 1) % 4])));
      const int w = std::max(1, std::min(p_.subpix_win, int(side / 6)));
      bool inside = true;  // cornerSubPix asserts if a window leaves the image
      for (auto& q : c)
        inside = inside && q.x >= w + 1 && q.y >= w + 1 && q.x < work.cols - w - 1 && q.y < work.rows - w - 1;
      std::vector<cv::Point2f> r = c;
      if (inside)
      cv::cornerSubPix(work, r, cv::Size(w, w), cv::Size(-1, -1),
                       cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 20, 0.01));
      for (int k = 0; k < 4; ++k)
        if (cv::norm(r[k] - c[k]) <= w) c[k] = r[k];  // a snap beyond the window is bad
    }
    TagDet t;
    t.id = d->id;
    t.margin = d->decision_margin;
    for (int k = 0; k < 4; ++k) t.corners[k] = cv::Point2d(c[k].x / scale + x0, c[k].y / scale + y0);
    out.push_back(t);
  }
  apriltag_detections_destroy(dets);
  return out;
}
}  // namespace hi

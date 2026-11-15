// Unit quaternions, Hamilton convention, (w, x, y, z). Mirrors prototype/headimpact/quat.py.
// Exp/Log are the rotation-vector versions: Log(q) = 2 * quaternion log; body angular
// velocity between q_t and q_t+1 is Log(q_t^-1 * q_t+1) / dt.
#pragma once
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <stdexcept>

namespace hi {
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Quat = Eigen::Quaterniond;  // Hamilton; constructor order is (w, x, y, z)

inline Quat qexp(const Vec3& phi) {
  const double th = phi.norm();
  const double k = th > 1e-8 ? std::sin(0.5 * th) / th : 0.5 - th * th / 48.0;
  return Quat(std::cos(0.5 * th), k * phi.x(), k * phi.y(), k * phi.z());
}

inline Vec3 qlog(Quat q) {
  if (q.w() < 0) q.coeffs() = -q.coeffs();
  const Vec3 v(q.x(), q.y(), q.z());
  const double s = v.norm();
  const double th = 2.0 * std::atan2(s, q.w());
  const double k = s > 1e-10 ? th / s : 2.0 / q.w();
  return k * v;
}

inline double qangle(const Quat& a, const Quat& b) {
  const double d = std::abs(a.coeffs().dot(b.coeffs()));
  return 2.0 * std::acos(std::min(1.0, d));
}

inline Quat same_hemisphere(Quat q, const Quat& ref) {
  if (q.coeffs().dot(ref.coeffs()) < 0) q.coeffs() = -q.coeffs();
  return q;
}

// Boundary check (spec: unit-norm, checked at every module boundary).
inline const Quat& qcheck(const Quat& q, double tol = 1e-4) {
  if (!q.coeffs().allFinite() || std::abs(q.norm() - 1.0) > tol)
    throw std::invalid_argument("quaternion not finite / not unit-norm");
  return q;
}
}  // namespace hi

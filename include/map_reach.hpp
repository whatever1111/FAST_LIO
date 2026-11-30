// map_reach.hpp — how far from the lidar a map voxel can still be matched, and how much of the map to check per scan.
//
// A map point is useful to registration only while some scan point can be offered it as a neighbour. A scan point
// lies at most the lidar's range from the lidar origin, and iVox offers it only points of its own voxel and the 26
// around it. Each voxel the map holds beyond that reach is deleted whole after the scan that left it behind.
//
// Pure C++. No ROS, no map backend.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace fast_lio
{

// Reach margin, in units of sqrt(3)·edge. Every point of the 3x3x3 voxel block around a query lies within 2 edges of
// the query along each axis, so within 2·sqrt(3)·edge of it. A voxel's points lie within half its body diagonal,
// sqrt(3)/2·edge, of its centre. A voxel whose centre is farther than range + 2.5·sqrt(3)·edge from the lidar origin
// holds no point a scan point within range of the origin can be offered.
constexpr double kMapReachMarginDiagonals = 2.5;
// Sweep cycle, in units of sqrt(3)·edge: the search arm, 2·sqrt(3)·edge. The sweep checks the share of the live map
// that the travel since the last check is of this length, so each live voxel is checked once per arm of travel and a
// voxel stays at most about one arm beyond the radius before it goes.
constexpr double kMapReachSweepCycleDiagonals = 2.0;

/// The distance from the lidar origin beyond which a voxel centre is out of reach (m):
/// max(det_range, scan_max_range) + 2.5·sqrt(3)·voxel_edge. det_range is the lower bound, so a scan that sees only
/// near points cannot delete the far map. A non-finite input, voxel_edge <= 0 or det_range <= 0 gives +inf: nothing
/// is out of reach.
inline double mapReachRadius(double det_range, double scan_max_range, double voxel_edge)
{
  if (!std::isfinite(det_range) || !std::isfinite(scan_max_range) || !std::isfinite(voxel_edge) || voxel_edge <= 0.0 ||
      det_range <= 0.0)
    return std::numeric_limits<double>::infinity();
  return std::max(det_range, scan_max_range) + kMapReachMarginDiagonals * std::sqrt(3.0) * voxel_edge;
}

/// The travel (m) over which the sweep checks the whole live map once: 2·sqrt(3)·voxel_edge.
inline double mapReachSweepCycle(double voxel_edge)
{
  return kMapReachSweepCycleDiagonals * std::sqrt(3.0) * voxel_edge;
}

/// The voxels to check after moving `moved` metres: ceil(live_voxels·moved/cycle), within [0, live_voxels]. A
/// non-finite moved or a cycle that is not positive checks all of them; moved <= 0 checks none.
inline std::size_t mapReachSweepQuota(std::size_t live_voxels, double moved, double cycle)
{
  if (!std::isfinite(moved) || !std::isfinite(cycle) || cycle <= 0.0)
    return live_voxels;
  if (moved <= 0.0)
    return 0;
  const double share = std::ceil(static_cast<double>(live_voxels) * (moved / cycle));
  return share >= static_cast<double>(live_voxels) ? live_voxels : static_cast<std::size_t>(share);
}

/// The farthest range any scan that wrote to the map has reached so far in this run. Reach is a property of the lidar,
/// not of one scan: a scan that sees farther than the last one can be offered voxels the last one could not reach, so
/// the radius follows the farthest written range so far. It never shrinks, not on a map rebuild either.
class MapReach
{
public:
  /// The current scan's farthest point's range from the lidar origin (m), measured before the scan writes anything.
  void measureScan(double scan_max_range) { scan_max_range_ = scan_max_range; }
  /// The current scan's points went to the map: through the write gate, as the initial build or as a rebuild's seed.
  /// A non-finite or negative range changes nothing.
  void noteWritten()
  {
    if (std::isfinite(scan_max_range_) && scan_max_range_ > farthest_)
      farthest_ = scan_max_range_;
  }
  double farthest() const { return farthest_; }
  /// mapReachRadius over the farthest written range so far.
  double radius(double det_range, double voxel_edge) const { return mapReachRadius(det_range, farthest_, voxel_edge); }

private:
  double scan_max_range_ = 0.0;
  double farthest_ = 0.0;
};

}  // namespace fast_lio

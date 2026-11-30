// parked_map_write.hpp — whether a scan taken while the platform is parked writes to the map.
//
// The map keeps one point per fine cell of edge filter_size_map. Once the platform has been proven at rest, a scan
// whose points lie less than half a cell from where the last written scan put them falls into the cells that scan
// already filled: writing it adds no view of the scene, only one more write pose for every later search to mix in.
// Such a scan is not written. The first scan whose points have moved more than half a cell is written again, so
// what a parked map misses stays below its resolution.
//
// Rest is proven by the front end's existing stationary anchor, unchanged. Once proven it stays proven until a scan
// is written while the anchor is not usable, so a parked platform whose anchor drops keeps not writing; a platform
// that never proves rest writes every scan, as before.
//
// Pure C++ over Eigen. No ROS, no map backend.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <cstdint>
#include <limits>

namespace fast_lio
{

// Share of a map cell the scan's points may have moved since the last written scan and still not be written: half
// a cell. The map keeps one point per fine cell, and the points of a scan that have moved less than half a cell
// since the last written one land in the cells that scan already filled (design.md 2.6).
constexpr double kParkedMapWriteCellShare = 0.5;

struct ParkedMapWriteState
{
  bool has_place = false;    // a scan has been written since the last reset
  bool rest_proven = false;  // the anchor has been usable since the last scan written without one
  Eigen::Vector3d place_pos = Eigen::Vector3d::Zero();            // the last written scan's lidar origin
  Eigen::Quaterniond place_rot = Eigen::Quaterniond::Identity();  // and its write rotation
  std::uint32_t map_generation = 0;                               // the map the place was written to
};

struct ParkedMapWriteInput
{
  Eigen::Vector3d pos = Eigen::Vector3d::Zero();            // this scan's lidar origin in the map frame
  Eigen::Quaterniond rot = Eigen::Quaterniond::Identity();  // the rotation this scan's points are written with
  double scan_rms_range = 0.0;  // RMS of the downsampled points' ranges from the lidar origin (m)
  bool anchor_usable = false;   // this scan's stationary anchor step found a usable anchor
  double map_cell = 0.0;        // filter_size_map (m)
  std::uint32_t map_generation = 0;
};

struct ParkedMapWriteDecision
{
  bool write = true;
  // Bound on the RMS displacement of this scan's points from where the last written scan's pose would put them (m):
  // |pos - place_pos| + angle(place_rot, rot)·scan_rms_range. +inf when there is no written place to compare with.
  double moved = std::numeric_limits<double>::infinity();
};

inline void resetParkedMapWrite(ParkedMapWriteState * state)
{
  *state = ParkedMapWriteState{};
}

inline bool parkedMapWriteInputUsable(const ParkedMapWriteInput & in)
{
  return in.pos.allFinite() && in.rot.coeffs().allFinite() && std::isfinite(in.scan_rms_range) &&
         std::isfinite(in.map_cell) && in.map_cell > 0.0;
}

/// Whether this scan writes to the map. A scan on another map than the place's starts over; a usable anchor proves
/// rest; a scan is held back only when rest is proven and its points have moved at most half a cell since the last
/// written scan. An unusable input writes and resets, which is the behaviour without this rule.
inline ParkedMapWriteDecision decideParkedMapWrite(ParkedMapWriteState * state, const ParkedMapWriteInput & in)
{
  ParkedMapWriteDecision decision;
  if (!parkedMapWriteInputUsable(in)) {
    resetParkedMapWrite(state);
    return decision;
  }
  if (in.map_generation != state->map_generation) {
    resetParkedMapWrite(state);
    state->map_generation = in.map_generation;
  }
  if (in.anchor_usable)
    state->rest_proven = true;
  if (!state->has_place)
    return decision;
  // A body rotation by angle a moves a point at range r from the lidar origin by 2·r·sin(a/2) <= a·r, so the RMS
  // displacement over the scan is at most the origin's travel plus a times the RMS range.
  decision.moved = (in.pos - state->place_pos).norm() + state->place_rot.angularDistance(in.rot) * in.scan_rms_range;
  decision.write = !(state->rest_proven && decision.moved <= kParkedMapWriteCellShare * in.map_cell);
  return decision;
}

/// The scan described by `in` was written to the map: it becomes the place later scans are compared with. Written
/// without a usable anchor, it ends the proof of rest. An unusable input leaves no place.
inline void noteMapWritten(ParkedMapWriteState * state, const ParkedMapWriteInput & in)
{
  if (!parkedMapWriteInputUsable(in)) {
    resetParkedMapWrite(state);
    return;
  }
  state->has_place = true;
  state->place_pos = in.pos;
  state->place_rot = in.rot;
  state->map_generation = in.map_generation;
  if (!in.anchor_usable)
    state->rest_proven = false;
}

}  // namespace fast_lio

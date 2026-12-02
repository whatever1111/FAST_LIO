// parked_map_write.hpp — whether a scan taken while the platform is parked writes to the map.
//
// With rest proven, hold back a scan if the bound on its points' RMS displacement is at most half a fine map cell.
// The reference pose belongs to the last nonempty batch submitted to the map. With an insertion delay, later scans
// can already be queued by the time that batch is submitted.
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
#include <optional>

namespace fast_lio
{

// Parked displacement threshold in units of filter_size_map (design.md 2.6).
constexpr double kParkedMapWriteCellShare = 0.5;

struct ParkedMapWriteState
{
  bool has_place = false;                           // a scan has been written since the last reset
  std::optional<std::uint64_t> last_anchored_scan;  // latest rest evidence still valid, including scan zero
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
  std::uint64_t scan_seq = 0;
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
    state->last_anchored_scan = in.scan_seq;
  if (!state->has_place)
    return decision;
  // A body rotation by angle a moves a point at range r from the lidar origin by 2·r·sin(a/2) <= a·r, so the RMS
  // displacement over the scan is at most the origin's travel plus a times the RMS range.
  decision.moved = (in.pos - state->place_pos).norm() + state->place_rot.angularDistance(in.rot) * in.scan_rms_range;
  decision.write = !(state->last_anchored_scan && decision.moved <= kParkedMapWriteCellShare * in.map_cell);
  return decision;
}

/// The scan described by `in` was written to the map: it becomes the place later scans are compared with. Written
/// without a usable anchor, it ends the proof of rest unless a later scan already proved rest while this batch
/// was pending. An unusable input leaves no place.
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
  if (!in.anchor_usable && state->last_anchored_scan && in.scan_seq >= *state->last_anchored_scan)
    state->last_anchored_scan.reset();
}

}  // namespace fast_lio

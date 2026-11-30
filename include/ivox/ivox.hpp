// Incremental Voxel map (iVox) — a drop-in replacement for the subset of the ikd-Tree
// API that FAST-LIO's laserMapping uses (option B). Hashed sparse voxel grid: O(1) insert,
// kNN = gather points from the query voxel + its NEARBY{6,18,26} neighbors and brute-force
// over that small candidate set. No tree, no rebuild, no background thread → the ikd-Tree
// rebuild stalls and add-spikes disappear, and per-query search is cache-friendly.
//
// Phase-0 NN-parity probe (vs PCL KdTreeFLANN exact kNN, FAST-LIO esti_plane, on the DD
// Livox grass map): NEARBY26 @res 0.5 gives 100% NN recall, 99.9% plane-validity agreement,
// plane-residual |exact-iVox| mean ~2e-5 m / max 0.043 m, and ~1.8-2.4x faster per query.
// REQUIREMENT confirmed there: use nearby_type >= 18 (NEARBY6 is inadequate).
//
// Concurrency: single-operator, like ikd-Tree. Nearest_Search is read-only and SAFE to call
// concurrently from many threads (FAST-LIO's h_share runs it under `omp parallel for`) — it
// only does const unordered_map lookups. AddPoints mutates the grid and MUST NOT overlap a
// search; FAST-LIO's async map worker already guarantees that via its join-before-search.
// The entry view follows the same rule: opening and closing it must not overlap an addition,
// and Nearest_Search_View is a search like any other. A reach deletion is a mutation too.
//
// Map extent: after each scan that writes to the map, the live voxels out of that scan's reach
// are deleted whole (removeBeyond(), map_reach.hpp). That decides how far the map reaches; the
// LRU capacity (max_voxels) is the memory backstop behind it.
#pragma once

#include <Eigen/Core>
#include <pcl/point_types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <list>
#include <optional>
#include <robin_hood/robin_hood.h>  // cache-friendly open-addressing map (vs node-based std::unordered_map)
#include <stdexcept>
#include <utility>
#include <vector>

#include "map_point_identity.hpp"
#include "map_reach.hpp"

namespace lio_ivox
{

template<typename PointType>
class IVox
{
public:
  using PointVector = std::vector<PointType, Eigen::aligned_allocator<PointType>>;

  IVox()
  {
    setNearby(26);  // safe defaults; overridden by Init()
    updateReserve();
  }

  // resolution: voxel edge (m); nearby_type: 6/18/26 (use >=18); per_voxel_cap: backstop
  // on points per voxel; max_voxels: LRU capacity, the memory backstop behind the reach deletion.
  void Init(float resolution, int nearby_type, int per_voxel_cap, std::size_t max_voxels)
  {
    res_ = resolution > 1e-4f ? resolution : 0.5f;
    inv_res_ = 1.0f / res_;
    per_voxel_cap_ = per_voxel_cap > 0 ? per_voxel_cap : 50;
    max_voxels_ = max_voxels > 0 ? max_voxels : 5000000u;
    setNearby(nearby_type);
    updateReserve();
  }

  // --- ikd-Tree-compatible surface used by laserMapping ---------------------------------
  // Match ikd-Tree's downsample-on-add: keep <=1 point per filter_size_map box. Without this
  // the map inflates ~3x vs ikd-Tree (map_incremental's need_add gate is not a strict dedup),
  // which slows every kNN. downsample_size_ is the fine (sub-voxel) dedup grid.
  void set_downsample_param(float leaf)
  {
    if (leaf > 1e-4f) {
      downsample_size_ = leaf;
      inv_ds_ = 1.0f / leaf;
      updateReserve();
    }
  }
  // Rebuild the map from `points` alone. ikd-Tree's Build deletes the existing tree first,
  // and the caller that matters (the guard's "rebuild the local map here" recovery) depends
  // on that: without the clear, a map the estimate can no longer register against survives
  // the recovery it was supposed to be dropped by, and the log says "rebuilt" either way.
  void Build(PointVector & points)
  {
    clear();
    Add_Points(points, true);
    view_n_.clear();  // an open entry view reopens on the rebuilt map, the built points included
  }

  // Enable once on an empty map; point storage and search ordering stay unchanged.
  bool enablePointIdentity()
  {
    if (!empty())
      return false;
    identity_enabled_ = true;
    return true;
  }
  bool pointIdentityEnabled() const { return identity_enabled_; }
  // Scan-thread counters: reads there need no join. Mutations must follow join-before-write.
  // clear()/Build() and clearLive() advance generation; eviction and clearPinned() do not.
  std::uint32_t mapGeneration() const { return generation_; }
  // Advances after each accepted pinned preflight, and for a merged Build with a prior prefix,
  // including unpinned priors. Only the scan thread installs priors and may read this counter.
  std::uint32_t priorBatchSeq() const { return prior_batch_seq_; }
  // Points admitted without a usable label while identity is on. Additions write it, on the
  // worker too: read it as the map itself is read, after joining the worker.
  std::size_t unlabelledPoints() const { return unlabelled_points_; }

  void Build(PointVector & points, const fast_lio::MapInsertLabel & label)
  {
    clear();
    std::size_t written = 0;
    addPoints(points, true, false, label, &written);
    retireUnwritten(label, written);
    view_n_.clear();
  }
  int Add_Points(PointVector & points, bool downsample_on, const fast_lio::MapInsertLabel & label)
  {
    std::size_t written = 0;
    const int added = addPoints(points, downsample_on, false, label, &written);
    retireUnwritten(label, written);
    return added;
  }
  // The caller stages only while the worker is idle, then publishes through its existing
  // map-add mutex. The worker consumes before that caller's next join completes.
  void stagePointProvenance(fast_lio::MapInsertProvenance && provenance)
  {
    if (identity_enabled_)
      staged_ = std::move(provenance);
  }
  // Adds one write's two lists, then runs the reach deletion staged with it (stageReach()).
  int addStagedPoints(PointVector & downsampled, PointVector & direct)
  {
    auto provenance = std::move(staged_);
    staged_ = {};
    const auto downsampled_label = fast_lio::incrementalLabel(provenance, true);
    std::size_t written = 0;
    const int added = addPoints(downsampled, true, false, downsampled_label, &written);
    addPoints(direct, false, false, fast_lio::incrementalLabel(provenance, false), &written);
    retireUnwritten(downsampled_label, written);
    applyStagedReach();
    return added;
  }

  // Drop everything the live scans put here, keep the pinned tier (a preloaded prior map).
  // This is what the guard's recovery wants once a prior map is loaded: the local map that
  // no longer fits goes away, the map the operator delivered stays.
  void clearLive()
  {
    for (auto entry = lru_.begin(); entry != lru_.end();) {
      auto it = map_.find(*entry);
      ++entry;  // removeVoxel() erases the entry this one was
      if (it != map_.end())
        removeVoxel(it);
    }
    lru_.clear();
    resetSweep();
    ++generation_;
  }

  // Drop the pinned tier, keep what the live scans put here. The counterpart of
  // clearLive(): a prior map installed at one alignment has to go away whole before one
  // installed at a better alignment takes its place, or the two sit in the map together
  // and every plane fit gets to choose between them.
  void clearPinned()
  {
    for (auto it = map_.begin(); it != map_.end();) {
      if (!it->second.pinned) {
        ++it;
        continue;
      }
      it = removeVoxel(it);
    }
    pinned_voxels_ = 0;
  }

  void clear()
  {
    map_.clear();
    occupied_fine_.clear();
    lru_.clear();
    num_points_ = 0;
    pinned_voxels_ = 0;
    view_n_.clear();  // an open entry view reopens on the empty map
    ids_.clear();
    for (const auto & pose : write_pose_live_)
      retire(pose.first);
    write_pose_live_.clear();
    resetSweep();
    ++generation_;
  }

  // --- Reach deletion ----------------------------------------------------------------------
  // The map's extent: after each scan that writes to the map, the live voxels whose centre is
  // farther than the reach radius from that scan's lidar origin are deleted whole. The pinned
  // tier is never deleted. A deleted voxel leaves an open entry view with the map, as an evicted
  // one does. Every function here except the counters mutates the map: like Add_Points it must
  // not overlap a search.
  //
  // The sweep ring lists the live voxels' keys in the order they were created. A request looks
  // at up to `quota` entries from the cursor on: an entry whose voxel centre is within the radius
  // keeps its place, one beyond it leaves the ring with its voxel if that is still live (only
  // then is the voxel looked up, and a voxel evicted, deleted or pinned meanwhile is found out
  // there). The entries keep their order and the cursor goes round the whole ring before it
  // looks at an entry again, so a sweep cycle of travel looks at every entry, wherever the
  // cursor stood when the travel began.

  // Looks at up to `quota` entries of the sweep ring from the cursor on, each at most once, and
  // deletes the live voxels of the entries whose voxel centre is farther than `radius` from
  // `centre`. Returns the voxels it deleted. A non-finite or non-positive radius, or a
  // non-finite centre, deletes nothing.
  std::size_t removeBeyond(const Eigen::Vector3d & centre, double radius, std::size_t quota)
  {
    if (!std::isfinite(radius) || radius <= 0.0 || !centre.allFinite())
      return 0;
    const double radius_sq = radius * radius;
    std::size_t removed = 0;
    for (std::size_t looks = std::min(quota, sweepEntries()); looks > 0; --looks) {
      if (sweep_cursor_ == sweep_ring_.size()) {  // the lap ends: close the gap the leavers left
        sweep_ring_.resize(sweep_kept_);
        sweep_cursor_ = 0;
        sweep_kept_ = 0;
      }
      const Key k = sweep_ring_[sweep_cursor_++];
      if ((voxelCentre(k) - centre).squaredNorm() <= radius_sq) {
        sweep_ring_[sweep_kept_++] = k;
        continue;
      }
      auto it = map_.find(k);
      if (it != map_.end() && !it->second.pinned) {
        removeVoxel(it);
        ++removed;
      }
    }
    reach_removed_voxels_ += removed;
    reach_removed_untaken_ += removed;
    return removed;
  }
  // Stages the reach deletion that belongs to the write about to be made: the caller stages it
  // with the provenance, while the worker is idle, and publishes both through its map-add mutex.
  // addStagedPoints() runs it after the points; applyStagedReach() runs it when the write's batch
  // is held back. The quota is the sweep ring's share the travel since the last staged centre is
  // of a sweep cycle (map_reach.hpp); the first request after clear() or clearLive() checks the
  // whole ring.
  void stageReach(const Eigen::Vector3d & centre, double radius)
  {
    const double moved = has_reach_centre_ ? (centre - reach_centre_).norm() : std::numeric_limits<double>::infinity();
    staged_reach_ = ReachRequest{
      centre, radius, fast_lio::mapReachSweepQuota(sweepEntries(), moved, fast_lio::mapReachSweepCycle(voxelEdge()))};
    reach_centre_ = centre;
    has_reach_centre_ = true;
  }
  std::size_t applyStagedReach()
  {
    if (!staged_reach_)
      return 0;
    const ReachRequest request = *staged_reach_;
    staged_reach_.reset();
    return removeBeyond(request.centre, request.radius, request.quota);
  }
  double voxelEdge() const { return static_cast<double>(res_); }
  std::size_t liveVoxels() const { return map_.size() - pinned_voxels_; }  // voxels not pinned
  // Deletions write these, on the worker too: read and take them as the map itself is read,
  // after joining the worker.
  std::size_t reachRemovedVoxels() const { return reach_removed_voxels_; }  // cumulative
  // The voxels the reach deletion removed since the last take.
  std::size_t takeReachRemovedVoxels() { return std::exchange(reach_removed_untaken_, 0); }

  // --- Write poses -------------------------------------------------------------------------
  // While identity is on, the write poses (fast_lio::WritePoseKey) the map holds points of, and
  // the ones that retired: the last of their points left the map, or none of a committed write's
  // points entered it. Each write pose a write commits retires exactly once. Additions and
  // deletions write both, on the worker too: read and take them as the map itself is read, after
  // joining the worker. With identity off both stay empty.
  std::size_t liveWritePoses() const { return write_pose_live_.size(); }
  std::size_t retiredWritePoses() const { return retired_write_poses_; }  // cumulative
  // Appends the write poses retired since the last take to `out` and empties the list.
  void takeRetiredWritePoses(std::vector<fast_lio::WritePoseKey> & out)
  {
    out.insert(out.end(), retired_untaken_.begin(), retired_untaken_.end());
    retired_untaken_.clear();
  }

  // Add points that must survive both eviction and clearLive(): a prior map is not something
  // this run learned, so nothing this run does may drop it.
  // Conservative coarse demand, independent of fine-grid first-point-wins.
  // Both checks are read-only and stop as soon as capacity is exceeded.
  bool canAddPinnedPoints(const PointVector & points) const { return pinnedDemandFits(points, false); }
  bool canReplacePinnedPoints(const PointVector & points) const { return pinnedDemandFits(points, true); }
  int AddPinnedPoints(PointVector & points)
  {
    if (!canAddPinnedPoints(points))
      throw std::length_error("iVox pinned coarse-voxel demand exceeds capacity");
    ++prior_batch_seq_;
    return addPoints(points, true, true, {fast_lio::MapPointOrigin::kPrior});
  }

  int Add_Points(PointVector & points, bool downsample_on) { return addPoints(points, downsample_on, false, {}); }

  // --- Entry view --------------------------------------------------------------------------
  // The map as it stood when the view was opened, kept while the map itself goes on growing:
  // what laserMapping qualifies a recovery against, so that the scans being qualified cannot
  // vouch for themselves with points they added. A voxel only ever appends points and is only
  // ever removed whole, so what it held at the opening is a prefix of its points. An open view
  // records that prefix's length the first time a voxel grows, 0 for a voxel created after the
  // opening, and nothing for a voxel that has not grown. A removed voxel leaves the view with
  // the map; clear() and Build() reopen an open view on the new map (Build's points are in it).
  // A pinned tier is another run's map: the view does not open while one is loaded, and a
  // pinned addition while it is open is kept out of it like any later point and reported by
  // entryViewPinned().
  bool BeginEntryView()
  {
    EndEntryView();
    if (pinned_voxels_ > 0)
      return false;
    view_active_ = true;
    return true;
  }
  void EndEntryView()
  {
    view_active_ = false;
    view_pinned_ = false;
    view_frames_ = 0;
    robin_hood::unordered_flat_map<Key, std::size_t, KeyHash>().swap(view_n_);  // release the table
  }
  bool entryViewActive() const { return view_active_; }
  bool entryViewPinned() const { return view_pinned_; }
  // The caller's count of the scans it inserted while the view was open; the map itself counts
  // points, not scans. An addition never touches it, so it belongs to the caller's thread alone.
  void countEntryViewFrame()
  {
    if (view_active_)
      ++view_frames_;
  }
  std::size_t entryViewFrames() const { return view_frames_; }

private:
  // written, when given, counts the added points that carry a write pose.
  int addPoints(PointVector & points,
                bool downsample_on,
                bool pinned,
                const fast_lio::MapInsertLabel & label,
                std::size_t * written = nullptr)
  {
    if (label.prior_prefix > 0)
      ++prior_batch_seq_;
    int added = 0;
    for (const auto & p : points) {
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
        continue;
      if (!representable(p, inv_res_) || !representable(p, inv_ds_))
        continue;
      // GLOBAL fine-grid (downsample_size_) dedup: <=1 point per fine box across the WHOLE
      // map (not per-voxel), so fine boxes straddling NN-voxel borders aren't double-kept.
      // This keeps res=0.5 NN voxels (best probe agreement) at ikd-Tree's 542k map size.
      //
      // First point wins, and that includes a live point holding a box a later PINNED add
      // wants: a prior map fills what this run has not already seen, and does not displace
      // what it has. That is the right way round — the live points there came from the
      // scans being matched right now, so they are exactly consistent with them, while the
      // prior map's are from another run and another trajectory — but it has a consequence
      // worth knowing: the pinned tier is not a complete copy of the delivered map, and
      // pinnedVoxels() counts what went in, not what was offered. AddPinnedPoints returns
      // the same count, so a caller can report the shortfall.
      Key fk{};
      if (downsample_on) {
        fk = fineKey(p);
        if (occupied_fine_.find(fk) != occupied_fine_.end())
          continue;
      }
      const Key k = key(p);
      auto it = map_.find(k);
      bool was_added = false;
      if (it == map_.end()) {
        if (map_.size() >= max_voxels_) {
          if (lru_.empty())
            continue;  // no evictable live voxel: do not count or claim this point
          evictOldest();
        }
        Voxel v;
        v.pts.reserve(pts_reserve_);
        v.pts.push_back(p);
        v.pinned = pinned;
        if (pinned) {
          ++pinned_voxels_;
        } else {
          lru_.push_front(k);
          v.lru = lru_.begin();
          sweep_ring_.push_back(k);
        }
        map_.emplace(k, std::move(v));
        was_added = true;
        if (view_active_) {
          view_n_[k] = 0;  // created after the opening: none of it is in the view
          view_pinned_ = view_pinned_ || pinned;
        }
      } else {
        Voxel & v = it->second;
        if (pinned && !v.pinned) {  // a live voxel the prior map also covers becomes pinned
          lru_.erase(v.lru);
          v.pinned = true;
          ++pinned_voxels_;
          view_pinned_ = view_pinned_ || view_active_;
        }
        if (!v.pinned)
          lru_.splice(lru_.begin(), lru_, v.lru);  // touch (most-recently-used)
        if (static_cast<int>(v.pts.size()) < per_voxel_cap_) {
          if (view_active_)
            view_n_.emplace(k, v.pts.size());  // the first growth since the opening keeps the old length
          v.pts.push_back(p);
          was_added = true;
        }
      }
      if (was_added) {
        if (identity_enabled_)
          recordIdentity(k, label, &p - points.data(), points.size(), written);
        ++num_points_;
        ++added;
        if (downsample_on)
          occupied_fine_.emplace(fk, k);
      }
    }
    return added;
  }

public:
  // Fills `nearest` with up to k closest map points (ascending) and `sqdist` with their
  // squared distances — exactly what ikd-Tree::Nearest_Search returns. h_share rejects when
  // nearest.size() < k or sqdist[k-1] > 5, so returning <k on a sparse query is fine.
  void Nearest_Search(const PointType & point,
                      int k,
                      PointVector & nearest,
                      std::vector<float> & sqdist,
                      float max_dist = std::numeric_limits<float>::infinity()) const
  {
    search(point, k, nearest, sqdist, max_dist, false);
  }
  // Nearest_Search over the entry view: every voxel up to the length it had when the view was
  // opened. Without an open view it searches the whole map, as Nearest_Search does.
  void Nearest_Search_View(const PointType & point,
                           int k,
                           PointVector & nearest,
                           std::vector<float> & sqdist,
                           float max_dist = std::numeric_limits<float>::infinity()) const
  {
    search(point, k, nearest, sqdist, max_dist, view_active_);
  }

  fast_lio::MapIdentityStatus Nearest_Search_Identified(const PointType & point,
                                                        int k,
                                                        PointVector & nearest,
                                                        std::vector<float> & sqdist,
                                                        std::vector<fast_lio::MapPointIdentity> & identities,
                                                        float max_dist = std::numeric_limits<float>::infinity()) const
  {
    identities.clear();
    search(point, k, nearest, sqdist, max_dist, false, identity_enabled_ ? &identities : nullptr);
    return identity_enabled_ ? fast_lio::MapIdentityStatus::kOk : fast_lio::MapIdentityStatus::kDisabled;
  }

private:
  void search(const PointType & point,
              int k,
              PointVector & nearest,
              std::vector<float> & sqdist,
              float max_dist,
              bool in_view,
              std::vector<fast_lio::MapPointIdentity> * identities = nullptr) const
  {
    nearest.clear();
    sqdist.clear();
    if (k <= 0 || !representable(point, inv_res_))
      return;
    const Key qk = key(point);
    const float max_sq = std::isinf(max_dist) ? std::numeric_limits<float>::infinity() : max_dist * max_dist;
    thread_local std::vector<std::pair<float, const PointType *>> cand;
    cand.clear();
    for (const auto & o : nbr_) {
      const std::int64_t x = static_cast<std::int64_t>(qk.x) + o[0];
      const std::int64_t y = static_cast<std::int64_t>(qk.y) + o[1];
      const std::int64_t z = static_cast<std::int64_t>(qk.z) + o[2];
      if (x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max() ||
          y < std::numeric_limits<int>::min() || y > std::numeric_limits<int>::max() ||
          z < std::numeric_limits<int>::min() || z > std::numeric_limits<int>::max())
        continue;
      auto it = map_.find(Key{static_cast<int>(x), static_cast<int>(y), static_cast<int>(z)});
      if (it == map_.end())
        continue;
      const PointVector & pts = it->second.pts;
      std::size_t visible = pts.size();
      if (in_view) {
        const auto recorded = view_n_.find(it->first);
        if (recorded != view_n_.end())
          visible = recorded->second;
      }
      for (std::size_t i = 0; i < visible; ++i) {
        const PointType & p = pts[i];
        const float dx = p.x - point.x, dy = p.y - point.y, dz = p.z - point.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= max_sq)
          cand.emplace_back(d2, &p);
      }
    }
    const int m = std::min(static_cast<int>(cand.size()), k);
    std::partial_sort(
      cand.begin(), cand.begin() + m, cand.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    nearest.resize(m);
    sqdist.resize(m);
    for (int i = 0; i < m; ++i) {
      nearest[i] = *cand[i].second;
      sqdist[i] = cand[i].first;
    }
    if (identities != nullptr)
      resolveIdentities(cand, m, *identities);
  }

public:
  // ikd-Tree's FOV box deletion: the reach deletion (removeBeyond()) takes its place here.
  template<typename BoxT>
  int Delete_Point_Boxes(std::vector<BoxT> & /*boxes*/)
  {
    return 0;
  }
  void acquire_removed_points(PointVector & /*out*/) {}  // caller discards it

  int size() const { return static_cast<int>(num_points_); }
  int validnum() const { return static_cast<int>(num_points_); }
  bool empty() const { return map_.empty(); }
  std::size_t numVoxels() const { return map_.size(); }

  // --- Capacity accounting ---------------------------------------------------------------
  // The reach deletion keeps the live map inside the lidar's reach; max_voxels_ is the memory
  // backstop behind it. Reaching it is not an error by itself, but it is silent: the
  // oldest-WRITTEN voxel is dropped with no trace, and "oldest written" is not "furthest
  // away" — Nearest_Search never touches the LRU, so a region the robot is standing in front
  // of is evicted just the same if nothing has been added to it lately.
  // Pinned additions are preflighted atomically against coarse capacity; live
  // insertions may evict only older live voxels. Counters describe retained state.
  std::size_t maxVoxels() const { return max_voxels_; }
  std::size_t evictedVoxels() const { return evicted_voxels_; }
  std::size_t pinnedVoxels() const { return pinned_voxels_; }
  bool atCapacity() const { return map_.size() >= max_voxels_; }
#ifdef FASTLIO_TEST_HOOKS
  float resolutionForTest() const { return res_; }
  float inverseResolutionForTest() const { return inv_res_; }
  int voxelCapacityForTest() const { return per_voxel_cap_; }
  const std::vector<std::array<int, 3>> & neighborOffsetsForTest() const { return nbr_; }
#endif

private:
  struct Key
  {
    int x, y, z;
    bool operator==(const Key & o) const { return x == o.x && y == o.y && z == o.z; }
  };
  struct KeyHash
  {
    std::size_t operator()(const Key & k) const
    {
      // Convert before multiplying: ordinary voxel coordinates already overflow
      // a signed int (x = 30 at the deployed 0.3 m resolution is only 9 m).
      // Unsigned 64-bit arithmetic also defines the wraparound for negative keys.
      constexpr std::uint64_t kXPrime = 73856093;
      constexpr std::uint64_t kYPrime = 471943;
      constexpr std::uint64_t kZPrime = 83492791;
      return static_cast<std::size_t>((static_cast<std::uint64_t>(k.x) * kXPrime) ^
                                      (static_cast<std::uint64_t>(k.y) * kYPrime) ^
                                      (static_cast<std::uint64_t>(k.z) * kZPrime));
    }
  };
  struct Voxel
  {
    PointVector pts;
    typename std::list<Key>::iterator lru;  // dependent type in a class template → typename
    bool pinned = false;                    // prior-map voxel: never evicted, survives clearLive()
  };
  using VoxelMap = robin_hood::unordered_flat_map<Key, Voxel, KeyHash>;

  bool representable(const PointType & point, float inverse) const
  {
    // Preserve the existing float grid multiplication. Compare its floored
    // result in double: converting INT_MAX to float would round it out of range.
    for (float coordinate : {point.x, point.y, point.z}) {
      const double cell = std::floor(coordinate * inverse);
      if (!std::isfinite(cell) || cell < static_cast<double>(std::numeric_limits<int>::min()) ||
          cell > static_cast<double>(std::numeric_limits<int>::max()))
        return false;
    }
    return true;
  }

  void eraseOwnedFine(const PointType & point, const Key & owner)
  {
    const auto found = occupied_fine_.find(fineKey(point));
    if (found != occupied_fine_.end() && found->second == owner)
      occupied_fine_.erase(found);
  }

  bool pinnedDemandFits(const PointVector & points, bool replacement) const
  {
    robin_hood::unordered_flat_set<Key, KeyHash> needed;
    if (!replacement) {
      for (const auto & entry : map_) {
        if (entry.second.pinned)
          needed.insert(entry.first);
      }
    }
    for (const auto & point : points) {
      if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
        continue;
      if (!representable(point, inv_res_) || !representable(point, inv_ds_))
        return false;
      needed.insert(key(point));
      if (needed.size() > max_voxels_)
        return false;
    }
    return true;
  }

  Key key(const PointType & p) const
  {
    return Key{static_cast<int>(std::floor(p.x * inv_res_)),
               static_cast<int>(std::floor(p.y * inv_res_)),
               static_cast<int>(std::floor(p.z * inv_res_))};
  }
  Key fineKey(const PointType & p) const
  {  // downsample_size_ grid for global dedup
    return Key{static_cast<int>(std::floor(p.x * inv_ds_)),
               static_cast<int>(std::floor(p.y * inv_ds_)),
               static_cast<int>(std::floor(p.z * inv_ds_))};
  }

  // Points a voxel can actually come to hold: the global fine-grid dedup keeps at most one
  // point per downsample_size_ box, so a voxel spans (res_/downsample_size_)^3 of them. A
  // profile that aligns the NN voxel with the dedup grid therefore stores ONE point per
  // voxel, and a fixed reserve of 8 would hand each of them an eight-slot buffer — at the
  // map's voxel ceiling that dwarfs every other per-voxel cost. Points added with
  // downsample_on = false bypass the dedup, so this is a starting size and never a cap:
  // the vector grows for the few voxels that exceed it, and per_voxel_cap_ is what bounds them.
  void updateReserve()
  {
    // The epsilon keeps an exact integer ratio (0.3/0.3, 0.5/0.25) from rounding up on float noise.
    const float boxes_per_edge = std::max(1.0f, std::ceil(res_ / downsample_size_ - 1e-4f));
    const double slots = static_cast<double>(boxes_per_edge) * boxes_per_edge * boxes_per_edge;
    pts_reserve_ = static_cast<std::size_t>(std::min(slots, static_cast<double>(per_voxel_cap_)));
  }

  void setNearby(int n)
  {
    nbr_.clear();
    nbr_.push_back({0, 0, 0});
    const int f[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (auto & o : f)
      nbr_.push_back({o[0], o[1], o[2]});
    if (n >= 18) {
      const int e[12][3] = {{1, 1, 0},
                            {1, -1, 0},
                            {-1, 1, 0},
                            {-1, -1, 0},
                            {1, 0, 1},
                            {1, 0, -1},
                            {-1, 0, 1},
                            {-1, 0, -1},
                            {0, 1, 1},
                            {0, 1, -1},
                            {0, -1, 1},
                            {0, -1, -1}};
      for (auto & o : e)
        nbr_.push_back({o[0], o[1], o[2]});
    }
    if (n >= 26) {
      const int c[8][3] = {
        {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1}, {-1, 1, 1}, {-1, 1, -1}, {-1, -1, 1}, {-1, -1, -1}};
      for (auto & o : c)
        nbr_.push_back({o[0], o[1], o[2]});
    }
  }

  void evictOldest()
  {
    ++evicted_voxels_;
    auto it = map_.find(lru_.back());
    if (it == map_.end()) {
      lru_.pop_back();
      return;
    }
    removeVoxel(it);
  }

  // Deletes one voxel whole: its fine boxes, its points, their identities and its LRU entry or
  // pinned count. Eviction, the reach deletion, clearLive() and clearPinned() all delete here;
  // its sweep-ring entry is dropped when the sweep reaches it. Returns the next voxel.
  typename VoxelMap::iterator removeVoxel(typename VoxelMap::iterator it)
  {
    for (const auto & q : it->second.pts)
      eraseOwnedFine(q, it->first);  // free its fine boxes
    num_points_ -= it->second.pts.size();
    if (it->second.pinned)
      --pinned_voxels_;
    else
      lru_.erase(it->second.lru);
    const auto ids = ids_.find(it->first);
    if (ids != ids_.end()) {
      for (const auto & id : ids->second)
        releaseWritePose(id);
      ids_.erase(ids);
    }
    return map_.erase(it);
  }

  void recordIdentity(const Key & k,
                      const fast_lio::MapInsertLabel & label,
                      std::ptrdiff_t position,
                      std::size_t batch_size,
                      std::size_t * written)
  {
    const auto id =
      fast_lio::identityOf(label, static_cast<std::size_t>(position), batch_size, generation_, prior_batch_seq_);
    if (id.origin == fast_lio::MapPointOrigin::kUnlabelled)
      ++unlabelled_points_;
    ids_[k].push_back(id);
    if (const auto pose = fast_lio::writePoseOf(id)) {
      ++write_pose_live_[*pose];
      if (written != nullptr)
        ++*written;
    }
  }

  void releaseWritePose(const fast_lio::MapPointIdentity & id)
  {
    const auto pose = fast_lio::writePoseOf(id);
    if (!pose)
      return;
    const auto live = write_pose_live_.find(*pose);
    if (live == write_pose_live_.end())
      return;  // unreachable: every scan point admitted while identity is on was counted
    if (--live->second == 0) {
      write_pose_live_.erase(live);
      retire(*pose);
    }
  }

  // A committed write none of whose points entered the map retires its write pose at once.
  void retireUnwritten(const fast_lio::MapInsertLabel & label, std::size_t written)
  {
    if (!identity_enabled_ || written > 0)
      return;
    const fast_lio::MapPointIdentity id{label.frame_seq, 0, generation_, label.origin, {}};
    if (const auto pose = fast_lio::writePoseOf(id))
      retire(*pose);
  }

  void retire(const fast_lio::WritePoseKey & pose)
  {
    retired_untaken_.push_back(pose);
    ++retired_write_poses_;
  }

  Eigen::Vector3d voxelCentre(const Key & k) const
  {
    const double edge = voxelEdge();
    return {(static_cast<double>(k.x) + 0.5) * edge,
            (static_cast<double>(k.y) + 0.5) * edge,
            (static_cast<double>(k.z) + 0.5) * edge};
  }

  // The ring's entries: those the current lap has not looked at yet, and those it kept.
  std::size_t sweepEntries() const { return sweep_ring_.size() - sweep_cursor_ + sweep_kept_; }

  void resetSweep()
  {
    sweep_ring_.clear();
    sweep_cursor_ = 0;
    sweep_kept_ = 0;
    has_reach_centre_ = false;
    staged_reach_.reset();
  }

  template<typename Candidates>
  void resolveIdentities(const Candidates & cand, int m, std::vector<fast_lio::MapPointIdentity> & identities) const
  {
    identities.resize(m);
    for (int i = 0; i < m; ++i) {
      const PointType * p = cand[i].second;
      const Key k = key(*p);
      const auto voxel = map_.find(k);
      const auto ids = ids_.find(k);
      fast_lio::MapPointIdentity id;
      id.generation = generation_;
      if (voxel != map_.end() && ids != ids_.end()) {
        const auto index = static_cast<std::size_t>(p - voxel->second.pts.data());
        if (index < ids->second.size())
          id = ids->second[index];
      }
      identities[i] = id;
    }
  }

  float res_ = 0.5f, inv_res_ = 2.0f;
  float downsample_size_ = 0.3f, inv_ds_ = 1.0f / 0.3f;  // fine dedup grid (filter_size_map)
  int per_voxel_cap_ = 50;
  std::size_t pts_reserve_ = 1;  // derived from res_ / downsample_size_ by updateReserve()
  std::size_t max_voxels_ = 5000000u;
  std::vector<std::array<int, 3>> nbr_;
  // Open-addressing flat map: ~3-5x faster lookups than std::unordered_map (the measured
  // bottleneck — 27 lookups/query). Safe here: search candidates point into each voxel's
  // pts HEAP buffer (stable across rehash), and no insertion runs during a search.
  VoxelMap map_;
  robin_hood::unordered_flat_map<Key, Key, KeyHash> occupied_fine_;  // global 1-pt-per-fine-box dedup
  std::list<Key> lru_;
  std::size_t num_points_ = 0;
  std::size_t evicted_voxels_ = 0;
  std::size_t pinned_voxels_ = 0;
  // Entry view: the points each voxel that grew since the opening had then; see BeginEntryView().
  robin_hood::unordered_flat_map<Key, std::size_t, KeyHash> view_n_;
  bool view_active_ = false;
  bool view_pinned_ = false;
  std::size_t view_frames_ = 0;
  bool identity_enabled_ = false;
  std::uint32_t generation_ = 0;
  std::uint32_t prior_batch_seq_ = 0;
  std::size_t unlabelled_points_ = 0;
  robin_hood::unordered_flat_map<Key, std::vector<fast_lio::MapPointIdentity>, KeyHash> ids_;
  fast_lio::MapInsertProvenance staged_;
  // Reach deletion (see removeBeyond()): the sweep ring, the last staged centre, the request
  // staged with the next write, and the voxels it removed. In the current lap the ring holds
  // [0, kept) the entries the lap kept, [kept, cursor) the gap the leavers left, and
  // [cursor, size) the entries it has not looked at yet, new ones at the end.
  struct ReachRequest
  {
    Eigen::Vector3d centre;
    double radius;
    std::size_t quota;
  };
  std::vector<Key> sweep_ring_;
  std::size_t sweep_cursor_ = 0;
  std::size_t sweep_kept_ = 0;
  Eigen::Vector3d reach_centre_ = Eigen::Vector3d::Zero();
  bool has_reach_centre_ = false;
  std::optional<ReachRequest> staged_reach_;
  std::size_t reach_removed_voxels_ = 0;
  std::size_t reach_removed_untaken_ = 0;
  // Write poses (see liveWritePoses()): live points per write pose, and the retired ones.
  robin_hood::unordered_flat_map<fast_lio::WritePoseKey, std::size_t, fast_lio::WritePoseKeyHash> write_pose_live_;
  std::vector<fast_lio::WritePoseKey> retired_untaken_;
  std::size_t retired_write_poses_ = 0;
};

}  // namespace lio_ivox

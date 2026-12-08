#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/skf_packed_upper_storage.hpp>
#include <utility>
#include <vector>

// The fixed-map SKF companion never updates a slot: every operation on the live state acts linearly on
// Cov(x_L, e_B) of each active slot B. This journal keeps those operations, one frame per scan checkpoint,
// with Cov(x_L, e_B) of the anchors active at the checkpoint. A base pinned afterwards at a stamp inside
// the ring repeats them on its own column and ends with the blocks it would have had if pinned on time.

namespace lio_slam_core::fe_export_v2
{

enum class PassiveOpKind : std::uint8_t
{
  kPredict,      // x_L <- F x_L + w: an IMU step, or a tilt window close (tStartNs == tEndNs)
  kLidarUpdate,  // top 18 rows <- A (top 18 rows) - sum_h W_h Cov(e_h, .)
  kStaticHold,   // pose rows <- the internal anchor's, velocity rows <- 0
  kSlotClone,    // a new slot e = F_clone x_L
};

struct PassivePredictOp
{
  std::int64_t tStartNs = 0;
  std::int64_t tEndNs = 0;
  bool compound = false;  // one predict over recorded sub-steps: no linear split of its noise
  LiveStateMatrix f;
  LiveStateMatrix q;
  double xiDecay = 1.0;
  bool hasBXi = false;
  LiveXiMatrix bXi;
};

struct PassiveUpdateOp
{
  SkfPackedUpperStorage::Matrix18d a = SkfPackedUpperStorage::Matrix18d::Identity();
  std::vector<std::uint16_t> hitSlots;
  std::vector<double> w;  // 18 x 6 * hitSlots.size(), column-major
};

struct PassiveSlotOp
{
  std::uint16_t slot = 0;
  std::uint64_t pinInstanceSeq = 0;  // a cloned pinned base; 0 for an anchor
  Row6xLiveMatrix fClone;            // kSlotClone only
};

struct PassiveOpRef
{
  PassiveOpKind kind = PassiveOpKind::kPredict;
  std::uint32_t index = 0;
};

/// The operations between one scan checkpoint and the next, in the order they were applied.
struct PassiveReplayFrame
{
  bool valid = false;
  std::uint64_t exportEpoch = 0;
  std::uint64_t scanSequence = 0;
  std::vector<PassiveOpRef> order;
  // The op arrays keep their elements between scans, so a steady frame allocates nothing: the counts say
  // how many are in use.
  std::vector<PassivePredictOp> predicts;
  std::vector<PassiveUpdateOp> updates;
  std::vector<PassiveSlotOp> slotOps;
  std::size_t predictCount = 0;
  std::size_t updateCount = 0;
  std::size_t slotOpCount = 0;
  // Cov(x_L, e_B) at the checkpoint of every active slot that is not a pinned base (those are in the
  // checkpoint's pinnedCross): dX x 6 per slot, column-major.
  std::vector<std::uint16_t> anchorSlots;
  std::vector<double> anchorCross;

  void open(std::uint64_t epoch, std::uint64_t sequence, const SkfPackedUpperStorage & storage)
  {
    valid = true;
    exportEpoch = epoch;
    scanSequence = sequence;
    order.clear();
    predictCount = updateCount = slotOpCount = 0;
    anchorSlots.clear();
    const auto block = static_cast<std::size_t>(storage.liveDim()) * kPoseTangentDim;
    anchorCross.resize(storage.activeSlotCount() * block);
    for (const std::uint16_t slot : storage.activeSlots()) {
      if (storage.slotKind(slot) == SlotKind::kPinnedBase) {
        continue;
      }
      Eigen::Map<Eigen::MatrixXd>(anchorCross.data() + anchorSlots.size() * block, storage.liveDim(), kPoseTangentDim) =
        storage.pLb().middleCols<kPoseTangentDim>(SkfPackedUpperStorage::poseOffset(slot));
      anchorSlots.push_back(slot);
    }
  }

  const PassivePredictOp & recordPredict(std::int64_t tStartNs,
                                         std::int64_t tEndNs,
                                         bool compound,
                                         const Eigen::Ref<const Eigen::MatrixXd> & f,
                                         const Eigen::Ref<const Eigen::MatrixXd> & q,
                                         const LiveXiMatrix * bXi = nullptr,
                                         double xiDecay = 1.0)
  {
    if (predictCount == predicts.size()) {
      predicts.emplace_back();
    }
    PassivePredictOp & op = predicts[predictCount];
    op.tStartNs = tStartNs;
    op.tEndNs = tEndNs;
    op.compound = compound;
    op.f = f;
    op.q = q;
    op.xiDecay = xiDecay;
    op.hasBXi = bXi != nullptr && bXi->rows() == f.rows() && !bXi->isZero(0.0);
    if (op.hasBXi) {
      op.bXi = *bXi;
    }
    order.push_back({PassiveOpKind::kPredict, static_cast<std::uint32_t>(predictCount++)});
    return op;
  }

  void recordUpdate(const SkfPackedUpperStorage::Matrix18d & a,
                    const std::vector<std::uint16_t> & hitSlots,
                    const Eigen::Ref<const Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic>> & w)
  {
    if (updateCount == updates.size()) {
      updates.emplace_back();
    }
    PassiveUpdateOp & op = updates[updateCount];
    op.a = a;
    op.hitSlots = hitSlots;
    op.w.resize(static_cast<std::size_t>(w.size()));
    Eigen::Map<Eigen::MatrixXd>(op.w.data(), w.rows(), w.cols()) = w;
    order.push_back({PassiveOpKind::kLidarUpdate, static_cast<std::uint32_t>(updateCount++)});
  }

  /// atFront puts a clone ahead of every operation of the frame: the clone of a base pinned afterwards,
  /// which is made from the live state the checkpoint holds.
  template<typename Derived>
  void recordSlotClone(std::uint16_t slot,
                       std::uint64_t pinInstanceSeq,
                       const Eigen::MatrixBase<Derived> & fClone,
                       bool atFront = false)
  {
    PassiveSlotOp & op = nextSlotOp(slot);
    op.pinInstanceSeq = pinInstanceSeq;
    op.fClone = fClone;
    const PassiveOpRef ref{PassiveOpKind::kSlotClone, static_cast<std::uint32_t>(slotOpCount - 1)};
    order.insert(atFront ? order.begin() : order.end(), ref);
  }

  void recordStaticHold(std::uint16_t anchorSlot)
  {
    nextSlotOp(anchorSlot).pinInstanceSeq = 0;
    order.push_back({PassiveOpKind::kStaticHold, static_cast<std::uint32_t>(slotOpCount - 1)});
  }

private:
  PassiveSlotOp & nextSlotOp(std::uint16_t slot)
  {
    if (slotOpCount == slotOps.size()) {
      slotOps.emplace_back();
    }
    PassiveSlotOp & op = slotOps[slotOpCount++];
    op.slot = slot;
    return op;
  }
};

/// One frame per checkpoint of the ring, found by the checkpoint's scan sequence.
class PassiveReplayLog
{
public:
  void reset(std::size_t capacity)
  {
    frames_.resize(capacity);
    for (PassiveReplayFrame & frame : frames_) {
      frame.valid = false;
    }
    current_ = nullptr;
  }

  void openFrame(std::uint64_t exportEpoch, std::uint64_t scanSequence, const SkfPackedUpperStorage & storage)
  {
    current_ = &frames_[static_cast<std::size_t>(scanSequence % frames_.size())];
    current_->open(exportEpoch, scanSequence, storage);
  }

  /// The frame of the latest checkpoint; null before the first one.
  PassiveReplayFrame * current() noexcept { return current_; }

  const PassiveReplayFrame * find(std::uint64_t exportEpoch, std::uint64_t scanSequence) const noexcept
  {
    if (frames_.empty()) {
      return nullptr;
    }
    const PassiveReplayFrame & frame = frames_[static_cast<std::size_t>(scanSequence % frames_.size())];
    return frame.valid && frame.exportEpoch == exportEpoch && frame.scanSequence == scanSequence ? &frame : nullptr;
  }

  PassiveReplayFrame * find(std::uint64_t exportEpoch, std::uint64_t scanSequence) noexcept
  {
    return const_cast<PassiveReplayFrame *>(std::as_const(*this).find(exportEpoch, scanSequence));
  }

  std::size_t heapBytes() const noexcept
  {
    std::size_t bytes = frames_.capacity() * sizeof(PassiveReplayFrame);
    for (const PassiveReplayFrame & frame : frames_) {
      bytes += frame.order.capacity() * sizeof(PassiveOpRef) + frame.predicts.capacity() * sizeof(PassivePredictOp) +
               frame.updates.capacity() * sizeof(PassiveUpdateOp) + frame.slotOps.capacity() * sizeof(PassiveSlotOp) +
               frame.anchorSlots.capacity() * sizeof(std::uint16_t) + frame.anchorCross.capacity() * sizeof(double);
      for (const PassiveUpdateOp & update : frame.updates) {
        bytes += update.hitSlots.capacity() * sizeof(std::uint16_t) + update.w.capacity() * sizeof(double);
      }
    }
    return bytes;
  }

private:
  std::vector<PassiveReplayFrame> frames_;
  PassiveReplayFrame * current_ = nullptr;
};

/// The run of one base Z pinned afterwards through the journal: its column Cov(x_L, e_Z) and, for every
/// slot B it meets, Cov(e_B, e_Z). Anchors are told apart by storage slot, pinned bases by instance, since
/// a storage slot may have held several bases over the frames repeated.
class PassiveColumnReplay
{
public:
  void begin(int totalSlots)
  {
    anchorCross_.resize(static_cast<std::size_t>(totalSlots));
    anchorValid_.assign(static_cast<std::size_t>(totalSlots), 0);
    pinCount_ = 0;
    columnCount_ = 0;
  }

  /// Cov(e_B, e_Z) of the anchors a checkpoint holds, for Z = F_clone x_L(checkpoint) + independent noise.
  void seedAnchors(const PassiveReplayFrame & frame, const Row6xLiveMatrix & fClone)
  {
    const Eigen::Index dX = fClone.cols();
    for (std::size_t i = 0; i < frame.anchorSlots.size(); ++i) {
      const Eigen::Map<const Eigen::MatrixXd> pLAnchor(
        frame.anchorCross.data() + i * static_cast<std::size_t>(dX) * kPoseTangentDim, dX, kPoseTangentDim);
      Matrix6d zAnchor;
      zAnchor.noalias() = fClone * pLAnchor;
      setAnchor(frame.anchorSlots[i], zAnchor.transpose());
    }
  }

  void setPin(std::uint64_t pinInstanceSeq, const Matrix6d & cross)
  {
    for (std::size_t i = 0; i < pinCount_; ++i) {
      if (pins_[i].pinInstanceSeq == pinInstanceSeq) {
        pins_[i].cross = cross;
        return;
      }
    }
    if (pinCount_ == pins_.size()) {
      pins_.emplace_back();
    }
    pins_[pinCount_++] = PinCross{pinInstanceSeq, cross};
  }

  const Matrix6d * anchor(std::uint16_t slot) const noexcept
  {
    return slot < anchorValid_.size() && anchorValid_[slot] != 0 ? &anchorCross_[slot] : nullptr;
  }

  const Matrix6d * pin(std::uint64_t pinInstanceSeq) const noexcept
  {
    for (std::size_t i = 0; i < pinCount_; ++i) {
      if (pins_[i].pinInstanceSeq == pinInstanceSeq) {
        return &pins_[i].cross;
      }
    }
    return nullptr;
  }

  /// Repeats one frame on the column. addSharedNoise(op, column) adds what an IMU step that ends at or
  /// before Z's stamp shares with Z. False when an operation needs a slot the replay has not met.
  template<typename SharedNoise>
  bool applyFrame(const PassiveReplayFrame & frame,
                  LiveBy6Matrix & column,
                  SharedNoise && addSharedNoise,
                  SlotXiMatrix * mPin = nullptr)
  {
    for (const PassiveOpRef & ref : frame.order) {
      if (ref.kind == PassiveOpKind::kPredict) {
        const PassivePredictOp & op = frame.predicts[ref.index];
        if (mPin != nullptr && op.xiDecay != 1.0) {
          (*mPin) *= op.xiDecay;
        }
        product_.noalias() = op.f * column;
        if (mPin != nullptr && op.hasBXi) {
          product_.noalias() += op.bXi * mPin->transpose();
        }
        column = product_;
        addSharedNoise(op, column);
      } else if (ref.kind == PassiveOpKind::kLidarUpdate) {
        if (!applyUpdate(frame.updates[ref.index], column)) {
          return false;
        }
      } else if (ref.kind == PassiveOpKind::kStaticHold) {
        const Matrix6d * held = anchor(frame.slotOps[ref.index].slot);
        if (held == nullptr) {
          return false;
        }
        column.topRows<kPoseTangentDim>() = *held;
        column.middleRows<kPositionDim>(kPoseTangentDim).setZero();
      } else {
        const PassiveSlotOp & op = frame.slotOps[ref.index];
        Matrix6d cross;
        cross.noalias() = op.fClone * column;
        if (op.pinInstanceSeq != 0) {
          // A base is told by its instance. One pinned afterwards was entered at the head of this frame with
          // the slot it holds now, which may have been an anchor's here: that anchor's block stays.
          setPin(op.pinInstanceSeq, cross);
        } else {
          setAnchor(op.slot, cross);
        }
      }
    }
    return true;
  }

  /// The column as each later checkpoint saw it, in checkpoint order.
  void keepColumn(std::uint64_t scanSequence, const LiveBy6Matrix & column)
  {
    if (columnCount_ == columns_.size()) {
      columns_.emplace_back();
    }
    columns_[columnCount_++] = CheckpointColumn{scanSequence, column};
  }

  std::size_t keptColumnCount() const noexcept { return columnCount_; }
  std::uint64_t keptColumnScanSequence(std::size_t i) const noexcept { return columns_[i].scanSequence; }
  const LiveBy6Matrix & keptColumn(std::size_t i) const noexcept { return columns_[i].column; }

  std::size_t heapBytes() const noexcept
  {
    return anchorCross_.capacity() * sizeof(Matrix6d) + anchorValid_.capacity() + pins_.capacity() * sizeof(PinCross) +
           columns_.capacity() * sizeof(CheckpointColumn);
  }

private:
  struct PinCross
  {
    std::uint64_t pinInstanceSeq = 0;
    Matrix6d cross = Matrix6d::Zero();
  };

  struct CheckpointColumn
  {
    std::uint64_t scanSequence = 0;
    LiveBy6Matrix column;
  };

  void setAnchor(std::uint16_t slot, const Matrix6d & cross)
  {
    anchorCross_[slot] = cross;
    anchorValid_[slot] = 1;
  }

  // A lidar update only hits anchors: a hit on anything else leaves the replay without its block.
  bool applyUpdate(const PassiveUpdateOp & op, LiveBy6Matrix & column)
  {
    Eigen::Matrix<double, kLiveUpdateDim, kPoseTangentDim> top;
    top.noalias() = op.a * column.topRows<kLiveUpdateDim>();
    const Eigen::Map<const Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic>> w(
      op.w.data(), kLiveUpdateDim, static_cast<Eigen::Index>(op.hitSlots.size()) * kPoseTangentDim);
    for (std::size_t r = 0; r < op.hitSlots.size(); ++r) {
      const Matrix6d * hit = anchor(op.hitSlots[r]);
      if (hit == nullptr) {
        return false;
      }
      top.noalias() -= w.middleCols<kPoseTangentDim>(static_cast<Eigen::Index>(r) * kPoseTangentDim) * *hit;
    }
    column.topRows<kLiveUpdateDim>() = top;
    return true;
  }

  std::vector<Matrix6d> anchorCross_;
  std::vector<std::uint8_t> anchorValid_;
  std::vector<PinCross> pins_;
  std::size_t pinCount_ = 0;
  std::vector<CheckpointColumn> columns_;
  std::size_t columnCount_ = 0;
  LiveBy6Matrix product_;
};

}  // namespace lio_slam_core::fe_export_v2

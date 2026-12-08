#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/skf_packed_upper_storage.hpp>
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

  void open(std::uint64_t epoch, std::uint64_t sequence, const SkfPackedUpperStorage & storage);

  const PassivePredictOp & recordPredict(std::int64_t tStartNs,
                                         std::int64_t tEndNs,
                                         bool compound,
                                         const Eigen::Ref<const Eigen::MatrixXd> & f,
                                         const Eigen::Ref<const Eigen::MatrixXd> & q,
                                         const LiveXiMatrix * bXi = nullptr,
                                         double xiDecay = 1.0);

  void recordUpdate(const SkfPackedUpperStorage::Matrix18d & a,
                    const std::vector<std::uint16_t> & hitSlots,
                    const Eigen::Ref<const Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic>> & w);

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

  void recordStaticHold(std::uint16_t anchorSlot);

private:
  PassiveSlotOp & nextSlotOp(std::uint16_t slot);
};

/// One frame per checkpoint of the ring, found by the checkpoint's scan sequence.
class PassiveReplayLog
{
public:
  void reset(std::size_t capacity);

  void openFrame(std::uint64_t exportEpoch, std::uint64_t scanSequence, const SkfPackedUpperStorage & storage);

  /// The frame of the latest checkpoint; null before the first one.
  PassiveReplayFrame * current() noexcept { return current_; }

  const PassiveReplayFrame * find(std::uint64_t exportEpoch, std::uint64_t scanSequence) const noexcept;
  PassiveReplayFrame * find(std::uint64_t exportEpoch, std::uint64_t scanSequence) noexcept;

  std::size_t heapBytes() const noexcept;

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
  void begin(int totalSlots);

  /// Cov(e_B, e_Z) of the anchors a checkpoint holds, for Z = F_clone x_L(checkpoint) + independent noise.
  void seedAnchors(const PassiveReplayFrame & frame, const Row6xLiveMatrix & fClone);

  void setPin(std::uint64_t pinInstanceSeq, const Matrix6d & cross);

  const Matrix6d * anchor(std::uint16_t slot) const noexcept;
  const Matrix6d * pin(std::uint64_t pinInstanceSeq) const noexcept;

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
  void keepColumn(std::uint64_t scanSequence, const LiveBy6Matrix & column);

  std::size_t keptColumnCount() const noexcept { return columnCount_; }
  std::uint64_t keptColumnScanSequence(std::size_t i) const noexcept { return columns_[i].scanSequence; }
  const LiveBy6Matrix & keptColumn(std::size_t i) const noexcept { return columns_[i].column; }

  std::size_t heapBytes() const noexcept;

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

  void setAnchor(std::uint16_t slot, const Matrix6d & cross);
  bool applyUpdate(const PassiveUpdateOp & op, LiveBy6Matrix & column);

  std::vector<Matrix6d> anchorCross_;
  std::vector<std::uint8_t> anchorValid_;
  std::vector<PinCross> pins_;
  std::size_t pinCount_ = 0;
  std::vector<CheckpointColumn> columns_;
  std::size_t columnCount_ = 0;
  LiveBy6Matrix product_;
};

}  // namespace lio_slam_core::fe_export_v2

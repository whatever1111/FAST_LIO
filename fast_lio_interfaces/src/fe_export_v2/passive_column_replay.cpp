#include <fast_lio_interfaces/fe_export_v2/passive_column_replay.hpp>
#include <utility>

namespace lio_slam_core::fe_export_v2
{

void PassiveReplayFrame::open(std::uint64_t epoch, std::uint64_t sequence, const SkfPackedUpperStorage & storage)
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

const PassivePredictOp & PassiveReplayFrame::recordPredict(std::int64_t tStartNs,
                                                           std::int64_t tEndNs,
                                                           bool compound,
                                                           const Eigen::Ref<const Eigen::MatrixXd> & f,
                                                           const Eigen::Ref<const Eigen::MatrixXd> & q,
                                                           const LiveXiMatrix * bXi,
                                                           double xiDecay)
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

void PassiveReplayFrame::recordUpdate(const SkfPackedUpperStorage::Matrix18d & a,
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

void PassiveReplayFrame::recordStaticHold(std::uint16_t anchorSlot)
{
  nextSlotOp(anchorSlot).pinInstanceSeq = 0;
  order.push_back({PassiveOpKind::kStaticHold, static_cast<std::uint32_t>(slotOpCount - 1)});
}

PassiveSlotOp & PassiveReplayFrame::nextSlotOp(std::uint16_t slot)
{
  if (slotOpCount == slotOps.size()) {
    slotOps.emplace_back();
  }
  PassiveSlotOp & op = slotOps[slotOpCount++];
  op.slot = slot;
  return op;
}

void PassiveReplayLog::reset(std::size_t capacity)
{
  frames_.resize(capacity);
  for (PassiveReplayFrame & frame : frames_) {
    frame.valid = false;
  }
  current_ = nullptr;
}

void PassiveReplayLog::openFrame(std::uint64_t exportEpoch,
                                 std::uint64_t scanSequence,
                                 const SkfPackedUpperStorage & storage)
{
  current_ = &frames_[static_cast<std::size_t>(scanSequence % frames_.size())];
  current_->open(exportEpoch, scanSequence, storage);
}

const PassiveReplayFrame * PassiveReplayLog::find(std::uint64_t exportEpoch, std::uint64_t scanSequence) const noexcept
{
  if (frames_.empty()) {
    return nullptr;
  }
  const PassiveReplayFrame & frame = frames_[static_cast<std::size_t>(scanSequence % frames_.size())];
  return frame.valid && frame.exportEpoch == exportEpoch && frame.scanSequence == scanSequence ? &frame : nullptr;
}

PassiveReplayFrame * PassiveReplayLog::find(std::uint64_t exportEpoch, std::uint64_t scanSequence) noexcept
{
  return const_cast<PassiveReplayFrame *>(std::as_const(*this).find(exportEpoch, scanSequence));
}

std::size_t PassiveReplayLog::heapBytes() const noexcept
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

void PassiveColumnReplay::begin(int totalSlots)
{
  anchorCross_.resize(static_cast<std::size_t>(totalSlots));
  anchorValid_.assign(static_cast<std::size_t>(totalSlots), 0);
  pinCount_ = 0;
  columnCount_ = 0;
}

void PassiveColumnReplay::seedAnchors(const PassiveReplayFrame & frame, const Row6xLiveMatrix & fClone)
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

void PassiveColumnReplay::setPin(std::uint64_t pinInstanceSeq, const Matrix6d & cross)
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

const Matrix6d * PassiveColumnReplay::anchor(std::uint16_t slot) const noexcept
{
  return slot < anchorValid_.size() && anchorValid_[slot] != 0 ? &anchorCross_[slot] : nullptr;
}

const Matrix6d * PassiveColumnReplay::pin(std::uint64_t pinInstanceSeq) const noexcept
{
  for (std::size_t i = 0; i < pinCount_; ++i) {
    if (pins_[i].pinInstanceSeq == pinInstanceSeq) {
      return &pins_[i].cross;
    }
  }
  return nullptr;
}

void PassiveColumnReplay::keepColumn(std::uint64_t scanSequence, const LiveBy6Matrix & column)
{
  if (columnCount_ == columns_.size()) {
    columns_.emplace_back();
  }
  columns_[columnCount_++] = CheckpointColumn{scanSequence, column};
}

std::size_t PassiveColumnReplay::heapBytes() const noexcept
{
  return anchorCross_.capacity() * sizeof(Matrix6d) + anchorValid_.capacity() + pins_.capacity() * sizeof(PinCross) +
         columns_.capacity() * sizeof(CheckpointColumn);
}

void PassiveColumnReplay::setAnchor(std::uint16_t slot, const Matrix6d & cross)
{
  anchorCross_[slot] = cross;
  anchorValid_[slot] = 1;
}

bool PassiveColumnReplay::applyUpdate(const PassiveUpdateOp & op, LiveBy6Matrix & column)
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

}  // namespace lio_slam_core::fe_export_v2

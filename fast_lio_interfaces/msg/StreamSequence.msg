# Identity of one sample in a complete-sequence stream.
# source_instance: random per producer start, never all zero.
# clock_epoch: counts the restarts of the producer's input time base (a stamp that ran backwards).
# sequence: 1-based and contiguous per source_instance, across clock epochs; 0 means none.
uint8[16] source_instance
uint32 clock_epoch
uint64 sequence

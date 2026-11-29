# Cumulative state of one complete-sequence producer, published as a snapshot.
# A consumer that has not received every sequence up to last.sequence within the
# stream's lateness bound records the rest as a gap; after end_of_stream no
# sequence above last.sequence follows from this source_instance.
StreamSequence last
uint64 publish_failures   # sequences assigned whose publish call failed; never sent
bool end_of_stream

# Latest-value state of the front end's Export Contract v2 producer (/lio_slam/fe_export_status).
uint16 SCHEMA_VERSION=2
uint16 schema_version
# Nonzero and different for every front-end process: a restarted producer starts again at export_epoch 1.
uint64 producer_boot_id
uint64 export_epoch
uint8 HEALTH_HEALTHY=0
uint8 HEALTH_DEGRADED=1
uint8 HEALTH_LOST=2
uint8 health
int64 complete_through_ns
int64 oldest_checkpoint_ns
uint8 free_pinned_slots
string<=48 clock_domain
# Grows with every change of the fields above within one producer_boot_id: a message with a lower one is older.
uint64 status_revision

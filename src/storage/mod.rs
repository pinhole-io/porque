pub mod index_payload;
pub mod noop_hot_cache;
pub mod noop_vector;
pub mod noop_warm_blob;
pub mod outbox;
pub mod postgres;
pub mod redis_cache;
pub mod traits;

#[cfg(feature = "server")]
pub mod turn_store;

#[cfg(feature = "qdrant")]
pub mod qdrant_index;

pub use noop_hot_cache::LocalHotCache;
pub use noop_vector::NoopVectorIndex;
pub use noop_warm_blob::LocalWarmBlobCache;
pub use postgres::PostgresMemoryStore;
pub use redis_cache::{RedisHotCache, RedisWarmBlobCache};
pub use traits::{
    ContradictionResolve, HotContextCache, IndexOutboxItem, InsertProfileVersion,
    InsertSuccessorHint, MemoryVectorIndex, PorqueMemoryStore, UpsertContradictionEntry,
    UpsertGoal, UpsertMemory, UpsertMemoryEdge, WarmPathBlobCache,
};

#[cfg(feature = "server")]
pub use turn_store::{InsertFeedback, InsertTurn, PostgresTurnStore, TurnStore};

#[cfg(feature = "qdrant")]
pub use qdrant_index::QdrantMemoryIndex;

pub use outbox::{drain_memory_outbox, drain_memory_outbox_with_embedder};

pub use index_payload::finalize_memory_qdrant_payload;

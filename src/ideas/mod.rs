//! Ideas generation engine, seams, novelty filtering, and isolated persistence.

pub mod engine;
pub mod novelty;
pub mod seams;
pub mod slices;
pub mod store;
pub mod types;

pub use engine::{IdeasEngine, IdeasEngineConfig, SpawnedIdeaRun};
pub use novelty::{
    bind_grounded_sources, cosine_similarity, extract_obvious_list, fact_matches_unproven_idea,
    structural_filter, token_jaccard, DraftCandidate, VerifiedDraft,
};
pub use seams::{
    IdeaError, IdeaModelClient, IdeaResearcher, IdeaTestCase, IdeaTestOutcome, IdeaTester,
    PriorWorkCandidate, PriorWorkCheck, RecordedResearchCall, ResearchPassKind, ResearchPassOutput,
    ResearchPassRequest, ScriptedModelClient, ScriptedResearcher, ScriptedTester, TestFile,
};
pub use slices::{
    caller_allows_cross_scope, IdeaMemoryReader, IdeaMemorySlices, InMemoryIdeaMemoryReader,
    PostgresIdeaMemoryReader, ScopedMemorySnippet,
};
pub use store::{IdeaStore, InMemoryIdeaStore, PostgresIdeaStore};
pub use types::{
    ClosestMatch, IdeaDecomposition, IdeaFacet, IdeaRecord, IdeaRunCounts, IdeaRunRecord,
    IdeaRunStage, IdeaRunView, IdeaSource, IdeaSpark, IdeaStatus, IdeaTestStatus, IdeaUserOutcome,
    NewIdeaRecord, UpdateRunProgress,
};

//! Ideas generation engine, seams, novelty filtering, and isolated persistence.

pub mod engine;
pub mod novelty;
pub mod seams;
pub mod slices;
pub mod store;
pub mod types;

pub use engine::{IdeasEngine, IdeasEngineConfig, SpawnedIdeaRun};
pub use novelty::{
    DraftCandidate, VerifiedDraft, bind_grounded_sources, cosine_similarity, extract_obvious_list,
    fact_matches_unproven_idea, structural_filter, token_jaccard,
};
pub use seams::{
    IdeaError, IdeaExpandRequest, IdeaModelClient, IdeaResearcher, IdeaTestCase, IdeaTestOutcome,
    IdeaTester, PriorWorkCandidate, PriorWorkCheck, RecordedResearchCall, ResearchPassKind,
    ResearchPassOutput, ResearchPassRequest, ScriptedModelClient, ScriptedResearcher,
    ScriptedTester, TestFile,
};
pub use slices::{
    IdeaMemoryReader, IdeaMemorySlices, InMemoryIdeaMemoryReader, PostgresIdeaMemoryReader,
    ScopedMemorySnippet, caller_allows_cross_scope,
};
pub use store::{IdeaStore, InMemoryIdeaStore, PostgresIdeaStore};
pub use types::{
    ClosestMatch, IdeaDecomposition, IdeaExpandView, IdeaExpansion, IdeaFacet, IdeaNoveltyUpdate,
    IdeaRecord, IdeaRunCounts, IdeaRunRecord, IdeaRunStage, IdeaRunView, IdeaSource, IdeaSpark,
    IdeaStatus, IdeaTestStatus, IdeaUserOutcome, NewIdeaExpansion, NewIdeaRecord,
    UpdateRunProgress,
};

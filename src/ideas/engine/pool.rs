use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::ideas::seams::IdeaError;

/// Run `work` over `items` with at most `limit` tasks in flight.
pub(super) async fn map_bounded<T, R, F, Fut>(
    items: Vec<T>,
    limit: usize,
    cancel: Option<Arc<AtomicBool>>,
    work: F,
) -> Result<Vec<R>, IdeaError>
where
    T: Send + 'static,
    R: Send + 'static,
    F: Fn(T) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<R, IdeaError>> + Send + 'static,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let limit = limit.max(1);
    let sem = Arc::new(Semaphore::new(limit));
    let work = Arc::new(work);
    let mut set = JoinSet::new();
    for item in items {
        if cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            set.abort_all();
            return Err(IdeaError::Cancelled);
        }
        let permit_sem = Arc::clone(&sem);
        let work = Arc::clone(&work);
        let cancel = cancel.clone();
        set.spawn(async move {
            if cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                return Err(IdeaError::Cancelled);
            }
            let permit = permit_sem
                .acquire_owned()
                .await
                .map_err(|_| IdeaError::Model("ideas worker pool closed".to_string()))?;
            if cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                return Err(IdeaError::Cancelled);
            }
            let result = work(item).await;
            drop(permit);
            result
        });
    }

    let mut out = Vec::new();
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok(value)) => out.push(value),
            Ok(Err(err)) => {
                set.abort_all();
                return Err(err);
            }
            Err(err) => {
                set.abort_all();
                return Err(IdeaError::Model(format!("ideas worker join failed: {err}")));
            }
        }
    }
    Ok(out)
}

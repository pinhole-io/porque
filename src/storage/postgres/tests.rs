use super::fallback_ilike_pattern;

#[test]
fn fallback_ilike_pattern_wraps_plain_text() {
    assert_eq!(fallback_ilike_pattern("hello"), "%hello%");
}

#[test]
fn fallback_ilike_pattern_strips_like_metachars() {
    assert_eq!(fallback_ilike_pattern(r"50%\x"), "%50x%");
}

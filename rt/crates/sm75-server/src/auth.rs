use crate::protocol::ApiErrorResponse;
use crate::routes::ServerState;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// Compute lowercase hex `SHA-256(api_key)` matching Ultra console's `x-api-key-hash` contract.
pub fn sha256_hex(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    hex::encode(digest)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Extract bearer token from `Authorization: Bearer <token>`.
pub fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?.trim();
    if raw.len() > 7 && raw[..7].eq_ignore_ascii_case("bearer ") {
        Some(raw[7..].trim())
    } else {
        None
    }
}

/// Extract API key token from `x-api-key: <token>` (Anthropic SDK / Claude Code header).
pub fn extract_x_api_key(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get("x-api-key")?.to_str().ok()?.trim();
    if raw.is_empty() {
        None
    } else {
        Some(raw)
    }
}

/// Verify `Authorization: Bearer <api_key>` when `expected_key` is configured and non-empty.
pub fn check_bearer_auth(headers: &HeaderMap, expected_key: Option<&str>) -> bool {
    let Some(expected) = expected_key.filter(|k| !k.is_empty()) else {
        return true;
    };
    let Some(token) = extract_bearer_token(headers) else {
        return false;
    };
    constant_time_eq(token.as_bytes(), expected.as_bytes())
}

/// Verify either `Authorization: Bearer <api_key>` or `x-api-key: <api_key>` when
/// `expected_key` is configured and non-empty.
///
/// Leaves requests open when no API key is configured, and allows optional headers
/// such as `anthropic-version`.
pub fn check_api_key_auth(headers: &HeaderMap, expected_key: Option<&str>) -> bool {
    let Some(expected) = expected_key.filter(|k| !k.is_empty()) else {
        return true;
    };
    if let Some(token) = extract_bearer_token(headers) {
        if constant_time_eq(token.as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    if let Some(token) = extract_x_api_key(headers) {
        if constant_time_eq(token.as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    false
}

/// Verify `/monitor/spec_decode` auth: accepts EITHER `x-api-key-hash: <sha256(api_key)>`
/// OR `Authorization: Bearer <api_key>` when `expected_key` is configured.
pub fn check_spec_monitor_auth(headers: &HeaderMap, expected_key: Option<&str>) -> bool {
    let Some(expected) = expected_key.filter(|k| !k.is_empty()) else {
        return true;
    };
    if let Some(hash_hdr) = headers.get("x-api-key-hash").and_then(|v| v.to_str().ok()) {
        let provided = hash_hdr.trim().to_ascii_lowercase();
        let expected_hash = sha256_hex(expected);
        if constant_time_eq(provided.as_bytes(), expected_hash.as_bytes()) {
            return true;
        }
    }
    check_bearer_auth(headers, Some(expected))
}

pub fn unauthorized_response(msg: &str) -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(ApiErrorResponse::new("authentication_error", msg)),
    )
        .into_response()
}

/// Axum middleware enforcing `Authorization: Bearer <api_key>` or `x-api-key: <api_key>`
/// on `/v1/*` routes (while allowing optional `anthropic-version` and open mode when unset).
pub async fn bearer_auth_middleware(
    State(state): State<Arc<ServerState>>,
    req: Request,
    next: Next,
) -> Response {
    let expected = state.executor.config().api_key.as_deref();
    if !check_api_key_auth(req.headers(), expected) {
        return unauthorized_response(
            "Invalid or missing API key (expected Authorization: Bearer or x-api-key)",
        );
    }
    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn api_key_auth_accepts_bearer_and_x_api_key_and_open_mode() {
        let empty = HeaderMap::new();
        assert!(check_api_key_auth(&empty, None));
        assert!(check_api_key_auth(&empty, Some("")));
        assert!(!check_api_key_auth(&empty, Some("secret")));

        let mut bearer = HeaderMap::new();
        bearer.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer secret"));
        assert!(check_api_key_auth(&bearer, Some("secret")));
        assert!(check_bearer_auth(&bearer, Some("secret")));
        assert!(!check_api_key_auth(&bearer, Some("other")));

        let mut xkey = HeaderMap::new();
        xkey.insert("x-api-key", HeaderValue::from_static("secret"));
        xkey.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        assert!(check_api_key_auth(&xkey, Some("secret")));
        assert!(!check_bearer_auth(&xkey, Some("secret")));
        assert!(!check_api_key_auth(&xkey, Some("other")));

        let mut blank_xkey = HeaderMap::new();
        blank_xkey.insert("x-api-key", HeaderValue::from_static("   "));
        assert_eq!(extract_x_api_key(&blank_xkey), None);
        assert!(!check_api_key_auth(&blank_xkey, Some("secret")));

        // Valid x-api-key succeeds even when Authorization carries a different/non-bearer value.
        let mut both = HeaderMap::new();
        both.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
        both.insert("x-api-key", HeaderValue::from_static("secret"));
        assert!(check_api_key_auth(&both, Some("secret")));
    }
}

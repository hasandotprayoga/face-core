//! Domain errors. Codes and HTTP statuses match the Python service (stable codes for API responses).

use serde_json::Value;

#[derive(Debug, Clone, thiserror::Error)]
#[error("{code}: {message}")]
pub struct FaceError {
    pub code: &'static str,
    pub message: String,
    pub status: u16,
    pub details: Option<Value>,
}

impl FaceError {
    pub fn new(code: &'static str, message: impl Into<String>, status: u16) -> Self {
        Self { code, message: message.into(), status, details: None }
    }

    pub fn with_details(mut self, details: Value) -> Self {
        self.details = Some(details);
        self
    }

    /// `{"error": {"code", "message", "details"?}}`, same shape as the Python service.
    pub fn to_json(&self) -> Value {
        let mut body = serde_json::json!({ "code": self.code, "message": self.message });
        if let Some(d) = &self.details {
            body["details"] = d.clone();
        }
        serde_json::json!({ "error": body })
    }
}

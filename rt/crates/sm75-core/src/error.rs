use thiserror::Error;

#[derive(Debug, Error)]
pub enum Sm75Error {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("CUDA error (code {code}): {msg}")]
    Cuda { code: i32, msg: String },
    #[error("AOT kernel error (status {status}): {op}")]
    AotKernel { status: i32, op: &'static str },
    #[error("model loader error: {0}")]
    Loader(String),
    #[error("KV cache exhausted: {0}")]
    OutOfKvBlocks(String),
    #[error("capacity unavailable: {0}")]
    CapacityUnavailable(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("vision error: {0}")]
    Vision(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, Sm75Error>;

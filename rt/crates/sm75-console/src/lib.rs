pub mod attachments;
pub mod auth;
pub mod benchlocal;
pub mod benchmarks;
pub mod config;
pub mod db;
pub mod dsh_pool;
pub mod gateway;
pub mod hardware;
pub mod models;
pub mod routes;
pub mod rt_schema;
pub mod sse;
pub mod supervisor;
pub mod telemetry;

pub use config::{ConsoleConfig, CONSOLE_VERSION};
pub use routes::{build_router, AppState};

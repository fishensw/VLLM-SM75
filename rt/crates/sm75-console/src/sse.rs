use crate::config::now_ms;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::broadcast;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SseMessage {
    pub event: &'static str,
    pub data: Value,
}

pub struct SseHub {
    tx: broadcast::Sender<SseMessage>,
}

impl Default for SseHub {
    fn default() -> Self {
        Self::new()
    }
}

impl SseHub {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(256);
        Self { tx }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<SseMessage> {
        self.tx.subscribe()
    }

    pub fn emit(&self, event: &'static str, mut data: Value) {
        if let Some(obj) = data.as_object_mut() {
            obj.entry("serverNowMs".to_string())
                .or_insert_with(|| json!(now_ms()));
        }
        let _ = self.tx.send(SseMessage { event, data });
    }

    pub fn emit_runtime(&self, payload: Value) {
        self.emit("runtime", payload);
    }

    pub fn emit_gpu_telemetry(&self, payload: Value) {
        self.emit("gpu_telemetry", payload);
    }

    pub fn emit_metrics_tick(&self, payload: Value) {
        self.emit("metrics_tick", payload);
    }

    pub fn emit_job_update(&self, payload: Value) {
        self.emit("job_update", payload);
    }
}

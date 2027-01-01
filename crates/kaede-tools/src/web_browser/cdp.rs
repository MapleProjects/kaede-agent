//! Minimal Chrome DevTools Protocol client over a WebSocket.
//!
//! One socket, one id counter, one background reader. Every call is a
//! request/response pair with a deadline, so a wedged page can never hang the
//! agent: it gets an error and moves on.

use anyhow::{Context, Result, anyhow};
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;

type Reply = oneshot::Sender<Result<Value, String>>;

/// How long a single CDP command may take before it is abandoned.
const CALL_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub struct Cdp {
    tx: mpsc::UnboundedSender<String>,
    pending: Arc<Mutex<HashMap<u64, Reply>>>,
    next: Arc<AtomicU64>,
    /// The last few failures the page reported on its own. They explain a
    /// click that did nothing far better than the click's own result does.
    pub events: Arc<Mutex<Vec<String>>>,
}

impl Cdp {
    pub async fn connect(ws_url: &str) -> Result<Self> {
        let (stream, _) = tokio_tungstenite::connect_async(ws_url)
            .await
            .with_context(|| format!("cannot open the CDP socket at {ws_url}"))?;
        let (mut sink, mut source) = stream.split();
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let pending: Arc<Mutex<HashMap<u64, Reply>>> = Arc::new(Mutex::new(HashMap::new()));
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                if sink.send(Message::Text(msg.into())).await.is_err() {
                    break;
                }
            }
        });

        let p = pending.clone();
        let ev = events.clone();
        tokio::spawn(async move {
            while let Some(Ok(msg)) = source.next().await {
                let txt = match msg {
                    Message::Text(t) => t.to_string(),
                    Message::Binary(b) => String::from_utf8_lossy(&b).to_string(),
                    Message::Close(_) => break,
                    _ => continue,
                };
                let Ok(v) = serde_json::from_str::<Value>(&txt) else {
                    continue;
                };
                if let Some(id) = v.get("id").and_then(Value::as_u64) {
                    if let Some(tx) = p.lock().await.remove(&id) {
                        let out = match v.get("error") {
                            Some(e) => Err(e
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("CDP error")
                                .to_string()),
                            None => Ok(v.get("result").cloned().unwrap_or(Value::Null)),
                        };
                        let _ = tx.send(out);
                    }
                } else if let Some(m) = v.get("method").and_then(Value::as_str) {
                    if matches!(
                        m,
                        "Runtime.exceptionThrown"
                            | "Log.entryAdded"
                            | "Network.loadingFailed"
                            | "Page.frameNavigated"
                            | "Page.javascriptDialogOpening"
                    ) {
                        let mut buf = ev.lock().await;
                        if buf.len() > 40 {
                            buf.remove(0);
                        }
                        buf.push(format!(
                            "{m} {}",
                            v.get("params").cloned().unwrap_or(Value::Null)
                        ));
                    }
                }
            }
        });

        Ok(Self {
            tx,
            pending,
            next: Arc::new(AtomicU64::new(1)),
            events,
        })
    }

    pub async fn call(&self, method: &str, params: Value) -> Result<Value> {
        self.call_within(method, params, CALL_TIMEOUT).await
    }

    /// Like [`call`], but inside an attached child target (a cross-origin
    /// iframe, an OOPIF). The session id comes from `Target.attachToTarget`
    /// with `flatten: true`; without it the command lands on the top document
    /// and a card field that lives in another process is unreachable.
    pub async fn call_in(&self, session: Option<&str>, method: &str, params: Value) -> Result<Value> {
        self.call_within_in(session, method, params, CALL_TIMEOUT)
            .await
    }

    /// Like [`call`], but gives up after `budget`.
    ///
    /// Optional setup commands (`Page.enable` and friends) are why this exists:
    /// a freshly created target can answer them seconds late or never, and
    /// waiting the full call timeout for a command whose result nobody reads is
    /// pure latency in front of the navigation the caller actually asked for.
    pub async fn call_within(
        &self,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> Result<Value> {
        self.call_within_in(None, method, params, budget).await
    }

    /// [`call_within`] with an optional child-target session.
    pub async fn call_within_in(
        &self,
        session: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> Result<Value> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);
        let msg = match session {
            Some(s) => json!({"id": id, "method": method, "params": params, "sessionId": s}).to_string(),
            None => json!({"id": id, "method": method, "params": params}).to_string(),
        };
        self.tx
            .send(msg)
            .map_err(|_| anyhow!("the CDP socket is closed"))?;
        match tokio::time::timeout(budget, rx).await {
            Ok(Ok(Ok(v))) => Ok(v),
            Ok(Ok(Err(e))) => Err(anyhow!("{method}: {e}")),
            Ok(Err(_)) => Err(anyhow!("{method}: the reply was dropped")),
            Err(_) => {
                self.pending.lock().await.remove(&id);
                // A wedged page is the usual cause, and the page's own last
                // errors say why far better than the timeout does. Without
                // them the agent reads "no reply in 30s" and retries the same
                // call, which is what the user saw on a dead host.
                let tail = {
                    let buf = self.events.lock().await;
                    buf.iter()
                        .rev()
                        .take(3)
                        .cloned()
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join(" | ")
                };
                if tail.is_empty() {
                    Err(anyhow!(
                        "{method}: no reply in {budget:?} (the page never answered; it may be blocked on a dead host or a modal dialog)"
                    ))
                } else {
                    Err(anyhow!(
                        "{method}: no reply in {budget:?} (the page never answered; last page errors: {tail})"
                    ))
                }
            }
        }
    }

    /// Send a command without waiting for its reply.
    ///
    /// For setup commands whose result nobody reads (`Page.enable` and
    /// friends). A freshly created target can answer them seconds late or never,
    /// and awaiting that put hundreds of milliseconds in front of every
    /// navigation. The reply, if it ever arrives, is dropped by the reader.
    pub fn fire(&self, method: &str, params: Value) -> Result<()> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let msg = json!({"id": id, "method": method, "params": params}).to_string();
        self.tx
            .send(msg)
            .map_err(|_| anyhow!("the CDP socket is closed"))
    }

    /// Evaluate an expression in the page and return its value.
    ///
    /// A thrown exception is an error here, not a null result: a selector that
    /// silently evaluates to `undefined` reads as "the element is gone" when
    /// the truth is "the script was wrong".
    pub async fn eval(&self, expr: &str) -> Result<Value> {
        self.eval_in(None, expr).await
    }

    /// [`eval`] inside an attached child target (cross-origin iframe).
    pub async fn eval_in(&self, session: Option<&str>, expr: &str) -> Result<Value> {
        let r = self
            .call_in(
                session,
                "Runtime.evaluate",
                json!({
                    "expression": expr,
                    "returnByValue": true,
                    "awaitPromise": true,
                    "userGesture": true,
                }),
            )
            .await?;
        if let Some(ex) = r.get("exceptionDetails") {
            let msg = ex
                .get("exception")
                .and_then(|e| e.get("description"))
                .and_then(Value::as_str)
                .or_else(|| ex.get("text").and_then(Value::as_str))
                .unwrap_or("javascript error");
            return Err(anyhow!("{msg}"));
        }
        Ok(r.get("result")
            .and_then(|r| r.get("value"))
            .cloned()
            .unwrap_or(Value::Null))
    }

    /// Evaluate and return the value as a string, whatever it was.
    pub async fn eval_str(&self, expr: &str) -> Result<String> {
        self.eval_str_in(None, expr).await
    }

    /// [`eval_str`] inside an attached child target (cross-origin iframe).
    pub async fn eval_str_in(&self, session: Option<&str>, expr: &str) -> Result<String> {
        let v = self.eval_in(session, expr).await?;
        Ok(match v {
            Value::String(s) => s,
            Value::Null => String::new(),
            other => other.to_string(),
        })
    }

    pub async fn drain_events(&self) -> Vec<String> {
        std::mem::take(&mut *self.events.lock().await)
    }
}

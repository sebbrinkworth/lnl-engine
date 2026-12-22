//! HTTP server. Connections are handled on their own threads; one worker
//! thread owns the model and runs requests in arrival order.

use std::io::Write;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use npu4_backend::Res;
use npu4_core::json::json_escape;
use npu4_core::power::{PowerMode, PowerMonitor};

use crate::engine::{Engine, Finish, Reject};
use crate::http::{peer_closed, read_request, response_head};
use crate::hud::{render_hud, HudHistory, HUD_DEFAULT_WIDTH};
use crate::metrics::Metrics;
use crate::openai::{delta_json, error_json, sse_event, ChatRequest, ResponseId, Usage};
use crate::output::{collect, Delta};

const MAX_CONNECTIONS: usize = 64;
const KEEP_ALIVE: Duration = Duration::from_secs(3);
/// Between looks at whether the client is still there.
const PEER_CHECK: Duration = Duration::from_millis(100);

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    /// Reasoning for requests that do not say.
    pub thinking: bool,
    /// Origin allowed to call from a browser, or `*`. By default none is: any
    /// open web page could otherwise use the model and read `/metrics`.
    pub cors: Option<String>,
    pub power_mode: PowerMode,
    /// Draw the HUD on stderr.
    pub hud: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            model_id: "local".into(),
            thinking: true,
            cors: None,
            power_mode: PowerMode::Auto,
            hud: false,
        }
    }
}

enum Event {
    Delta(Delta),
    Done(Finish, Usage),
    Failed(Reject),
}

struct Job {
    req: ChatRequest,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}

/// State shared by connection threads.
struct Shared {
    cfg: ServerConfig,
    metrics: Metrics,
    jobs: Mutex<Sender<Job>>,
    open: AtomicUsize,
}

pub struct Server {
    listener: TcpListener,
    shared: Arc<Shared>,
    jobs: Receiver<Job>,
    engine: Engine,
}

impl Server {
    /// Bind the address. `metrics` must be the ones the engine reports to.
    pub fn bind(engine: Engine, metrics: Metrics, cfg: ServerConfig) -> Res<Self> {
        let addr = format!("{}:{}", cfg.host, cfg.port);
        let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
        let (tx, jobs) = mpsc::channel();
        let shared = Arc::new(Shared { cfg, metrics, jobs: Mutex::new(tx), open: AtomicUsize::new(0) });
        Ok(Self { listener, shared, jobs, engine })
    }

    pub fn addr(&self) -> Res<SocketAddr> {
        self.listener.local_addr().map_err(|e| e.to_string())
    }

    /// Serve until the process ends.
    pub fn run(self) -> Res<()> {
        let Self { listener, shared, jobs, engine } = self;
        spawn("lnl-worker", move || work(engine, jobs))?;
        let (metrics, mode) = (shared.metrics.clone(), shared.cfg.power_mode);
        spawn("lnl-power", move || {
            let mut power = PowerMonitor::new(mode);
            loop {
                let status = power.poll(Instant::now());
                metrics.update(|m| m.set_power(&status));
                std::thread::sleep(Duration::from_secs(1));
            }
        })?;
        if shared.cfg.hud {
            let metrics = shared.metrics.clone();
            spawn("lnl-hud", move || {
                let mut history = HudHistory::default();
                loop {
                    let snapshot = metrics.read();
                    history.push(&snapshot, 48);
                    eprint!("\x1b[2J\x1b[H{}\n", render_hud(&snapshot, &history, HUD_DEFAULT_WIDTH, true));
                    std::thread::sleep(Duration::from_millis(250));
                }
            })?;
        }
        for stream in listener.incoming() {
            let Ok(stream) = stream else {
                // For example out of file descriptors: give connections time to end.
                std::thread::sleep(Duration::from_millis(20));
                continue;
            };
            let shared = shared.clone();
            if shared.open.fetch_add(1, Ordering::Relaxed) >= MAX_CONNECTIONS {
                shared.open.fetch_sub(1, Ordering::Relaxed);
                Connection::new(stream, &shared).error("503 Service Unavailable", "server_error", "too many connections");
                continue;
            }
            let handler = shared.clone();
            let spawned = spawn("lnl-http", move || {
                Connection::new(stream, &handler).handle();
                handler.open.fetch_sub(1, Ordering::Relaxed);
            });
            if spawned.is_err() {
                shared.open.fetch_sub(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) -> Res<()> {
    std::thread::Builder::new().name(name.into()).spawn(f).map(|_| ()).map_err(|e| format!("spawn {name}: {e}"))
}

fn work(mut engine: Engine, jobs: Receiver<Job>) {
    loop {
        // Write checkpoints once no request is waiting.
        let job = match jobs.recv_timeout(Duration::from_millis(200)) {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) => {
                if engine.has_unsaved() {
                    engine.persist();
                }
                match jobs.recv() {
                    Ok(job) => job,
                    Err(_) => return,
                }
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        if job.cancel.load(Ordering::Relaxed) {
            continue;
        }
        let result = engine.generate(&job.req, &job.cancel, &mut |d| job.events.send(Event::Delta(d)).is_ok());
        let _ = job.events.send(match result {
            Ok((finish, usage)) => Event::Done(finish, usage),
            Err(reject) => Event::Failed(reject),
        });
    }
}

struct Connection<'a> {
    stream: TcpStream,
    shared: &'a Shared,
    /// When the client was last seen to be there.
    seen: Instant,
}

impl<'a> Connection<'a> {
    fn new(stream: TcpStream, shared: &'a Shared) -> Self {
        Self { stream, shared, seen: Instant::now() }
    }

    fn cors(&self) -> Option<&str> {
        self.shared.cfg.cors.as_deref()
    }

    fn json(&mut self, status: &str, body: &str) {
        let head = response_head(status, "application/json", Some(body.len()), self.cors());
        let _ = self.stream.write_all((head + body).as_bytes());
    }

    fn error(&mut self, status: &str, kind: &str, message: &str) {
        self.json(status, &error_json(kind, message));
    }

    fn handle(&mut self) {
        let _ = self.stream.set_nodelay(true);
        let _ = self.stream.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = self.stream.set_write_timeout(Some(Duration::from_secs(120)));
        let req = match read_request(&mut self.stream) {
            Ok(r) => r,
            Err(e) => return self.error("400 Bad Request", "invalid_request_error", &e),
        };
        let model = json_escape(&self.shared.cfg.model_id);
        match (req.method.as_str(), req.path.as_str()) {
            ("OPTIONS", _) => {
                let head = response_head("204 No Content", "text/plain", None, self.cors());
                let _ = self.stream.write_all(head.as_bytes());
            }
            ("GET", "/health" | "/v1/health") => {
                let m = self.shared.metrics.read();
                self.json(
                    "200 OK",
                    &format!(
                        r#"{{"status":"ok","model":{model},"state":{},"uptime_s":{:.1},"rss_mb":{:.1},"swap_bytes":{}}}"#,
                        json_escape(&m.phase),
                        m.uptime_s,
                        m.rss_mb,
                        m.swap_bytes
                    ),
                );
            }
            ("GET", "/metrics") => self.json("200 OK", &self.shared.metrics.read().to_json_string()),
            ("GET", "/v1/models" | "/models") => {
                let entry = format!(r#"{{"id":{model},"object":"model","created":{},"owned_by":"local"}}"#, unix_time());
                self.json("200 OK", &format!(r#"{{"object":"list","data":[{entry}]}}"#));
            }
            ("GET", "/") => self.json(
                "200 OK",
                &format!(
                    r#"{{"service":"lnl-engine","model":{model},"endpoints":["/health","/metrics","/v1/models","/v1/chat/completions"]}}"#
                ),
            ),
            ("POST", "/v1/chat/completions" | "/chat/completions") => self.chat(&req.body),
            _ => self.error("404 Not Found", "invalid_request_error", "not found"),
        }
    }

    fn chat(&mut self, body: &[u8]) {
        let cfg = &self.shared.cfg;
        let req = match ChatRequest::parse(body, &cfg.model_id, cfg.thinking) {
            Ok(r) => r,
            Err(e) => return self.error("400 Bad Request", "invalid_request_error", &e),
        };
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let created = unix_time();
        let id = format!("chatcmpl-{created:x}-{:x}", NEXT.fetch_add(1, Ordering::Relaxed));
        let id = ResponseId { id, model: req.model.clone(), created };
        let (stream, include_usage) = (req.stream, req.include_usage);
        let (events, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job { req, events, cancel: cancel.clone() };
        let sent = self.shared.jobs.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_ok();
        if !sent {
            return self.error("503 Service Unavailable", "server_error", "the model worker has stopped");
        }
        let finished = if stream { self.stream_events(&rx, &id, include_usage) } else { self.collect_events(&rx, &id) };
        if !finished {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Next event; `None` if the client is gone. Sends keep-alives if `ping`.
    fn next(&mut self, rx: &Receiver<Event>, ping: bool) -> Option<Event> {
        let mut last = Instant::now();
        loop {
            let event = match rx.recv_timeout(PEER_CHECK) {
                // The model is done, so there is nothing to cancel.
                Ok(e @ (Event::Done(..) | Event::Failed(_))) => return Some(e),
                Ok(e) => Some(e),
                Err(RecvTimeoutError::Disconnected) => {
                    return Some(Event::Failed(Reject::Engine("the model worker has stopped".into())));
                }
                Err(RecvTimeoutError::Timeout) => None,
            };
            // Also while output arrives: a response that is not streamed writes
            // nothing until the end, so no write would fail.
            if event.is_none() || self.seen.elapsed() >= PEER_CHECK {
                if peer_closed(&self.stream) {
                    return None;
                }
                self.seen = Instant::now();
            }
            if event.is_some() {
                return event;
            }
            if ping && last.elapsed() >= KEEP_ALIVE {
                self.stream.write_all(b": keep-alive\n\n").ok()?;
                last = Instant::now();
            }
        }
    }

    /// Whether the response was completed.
    fn stream_events(&mut self, rx: &Receiver<Event>, id: &ResponseId, include_usage: bool) -> bool {
        // Wait for the first event, so that bad requests get a proper status,
        // but not long enough for clients to time out.
        let mut early = rx.recv_timeout(Duration::from_millis(500)).ok();
        if let Some(Event::Failed(r)) = early {
            self.reject(&r);
            return true;
        }
        let head = response_head("200 OK", "text/event-stream; charset=utf-8", None, self.cors());
        let role = sse_event(&id.chunk(r#"{"role":"assistant","content":""}"#, None));
        if self.stream.write_all((head + &role).as_bytes()).is_err() {
            return false;
        }
        let mut tool_calls = 0;
        loop {
            let Some(event) = early.take().or_else(|| self.next(rx, true)) else { return false };
            let (text, last) = match event {
                Event::Delta(d) => {
                    let text = sse_event(&id.chunk(&delta_json(&d, tool_calls), None));
                    tool_calls += usize::from(matches!(d, Delta::ToolCall(_)));
                    (text, false)
                }
                Event::Done(finish, usage) => {
                    let mut text = sse_event(&id.chunk("{}", Some(finish.as_str())));
                    if include_usage {
                        text += &sse_event(&id.usage_chunk(&usage));
                    }
                    (text + "data: [DONE]\n\n", true)
                }
                Event::Failed(Reject::Request(e)) => (sse_event(&error_json("invalid_request_error", &e)), true),
                Event::Failed(Reject::Engine(e)) => (sse_event(&error_json("server_error", &e)), true),
            };
            if self.stream.write_all(text.as_bytes()).is_err() {
                return false;
            }
            if last {
                return true;
            }
        }
    }

    fn collect_events(&mut self, rx: &Receiver<Event>, id: &ResponseId) -> bool {
        let mut deltas = Vec::new();
        loop {
            match self.next(rx, false) {
                None => return false,
                Some(Event::Delta(d)) => deltas.push(d),
                Some(Event::Done(finish, usage)) => {
                    self.json("200 OK", &id.completion(&collect(deltas), finish.as_str(), &usage));
                    return true;
                }
                Some(Event::Failed(r)) => {
                    self.reject(&r);
                    return true;
                }
            }
        }
    }

    fn reject(&mut self, r: &Reject) {
        match r {
            Reject::Request(e) => self.error("400 Bad Request", "invalid_request_error", e),
            Reject::Engine(e) => self.error("500 Internal Server Error", "server_error", e),
        }
    }
}

fn unix_time() -> u64 {
    crate::slots::now_ms() / 1000
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineOptions;
    use crate::hud::fetch_metrics;
    use crate::metrics::MetricsSnapshot;
    use crate::testkit::{ToyChat, ToyCodec, ToyRuntime};
    use npu4_core::json::parse_str;
    use std::io::Read;

    fn start(script: &str) -> SocketAddr {
        let codec = Arc::new(ToyCodec::new());
        let runtime = Box::new(ToyRuntime::new(&codec, script));
        let metrics = Metrics::new(MetricsSnapshot::default());
        let engine = Engine::new(runtime, codec, Arc::new(ToyChat), EngineOptions::default(), metrics.clone());
        let cfg = ServerConfig { port: 0, model_id: "toy".into(), thinking: false, ..Default::default() };
        let server = Server::bind(engine, metrics, cfg).unwrap();
        let addr = server.addr().unwrap();
        std::thread::spawn(move || server.run());
        addr
    }

    fn send(addr: SocketAddr, method: &str, path: &str, body: &str) -> (String, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        write!(s, "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut text = String::new();
        s.read_to_string(&mut text).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        (head.to_string(), body.to_string())
    }

    const CHAT: &str = "/v1/chat/completions";

    #[test]
    fn serves_openai_clients() {
        let addr = start("Hi there. <tool_call>\n<function=run>\n</function>\n</tool_call>");
        let body = r#""messages":[{"role":"user","content":"x"}],"tools":[{"function":{"name":"run"}}]"#;

        let (head, text) = send(addr, "POST", CHAT, &format!("{{{body}}}"));
        assert!(head.starts_with("HTTP/1.1 200") && !head.contains("Access-Control"), "{head}");
        let v = parse_str(&text).unwrap();
        let choice = &v.get("choices").unwrap().as_arr().unwrap()[0];
        assert_eq!(choice.get("finish_reason").unwrap().as_str(), Some("tool_calls"));
        assert_eq!(choice.get("message").unwrap().get("content").unwrap().as_str(), Some("Hi there."));

        let (head, text) =
            send(addr, "POST", CHAT, &format!(r#"{{{body},"stream":true,"stream_options":{{"include_usage":true}}}}"#));
        assert!(head.contains("text/event-stream"));
        let events: Vec<&str> = text.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).collect();
        assert_eq!(*events.last().unwrap(), "[DONE]");
        let mut content = String::new();
        let mut calls = 0;
        for e in &events[..events.len() - 1] {
            let v = parse_str(e).unwrap();
            let Some(delta) = v.get("choices").unwrap().as_arr().unwrap().first().and_then(|c| c.get("delta")) else { continue };
            content += delta.get("content").and_then(|c| c.as_str()).unwrap_or("");
            calls += delta.get("tool_calls").map_or(0, |c| c.as_arr().unwrap().len());
        }
        assert_eq!((content.trim(), calls), ("Hi there.", 1));
        let usage = parse_str(events[events.len() - 2]).unwrap();
        assert!(usage.get("usage").unwrap().get("completion_tokens").unwrap().as_f64().unwrap() > 10.0);

        let m = fetch_metrics(&format!("http://{addr}/metrics")).unwrap();
        assert_eq!((m.model.as_str(), m.total_requests, m.cache_hits), ("toy", 2, 1));
        assert!(send(addr, "GET", "/health", "").1.contains(r#""status":"ok""#));
        assert!(send(addr, "GET", "/v1/models?x=1", "").1.contains(r#""id":"toy""#));
        assert!(send(addr, "OPTIONS", CHAT, "").0.starts_with("HTTP/1.1 204"));
    }

    #[test]
    fn errors_have_matching_status_codes() {
        let addr = start("ok");
        let status = |method: &str, path: &str, body: &str| send(addr, method, path, body).0[9..12].to_string();
        assert_eq!(status("GET", "/nope", ""), "404");
        assert_eq!(status("POST", CHAT, "{"), "400");
        let image = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///etc/passwd"}}]}]"#;
        assert_eq!(status("POST", CHAT, &format!("{image}}}")), "400");
        assert_eq!(status("POST", CHAT, &format!("{image},\"stream\":true}}")), "400");
        let fail = r#"{"messages":[{"role":"user","content":"fail"}]}"#;
        assert_eq!(status("POST", CHAT, fail), "500");
        assert_eq!(status("POST", CHAT, r#"{"messages":[{"role":"user","content":"x"}]}"#), "200");
    }

    /// The answer goes on for at least ten seconds, without a pause in which
    /// the server would look at the connection.
    #[test]
    fn hanging_up_cancels_a_request_that_is_not_streamed() {
        let addr = start(&"ab c ".repeat(10_000));
        // Not greedy, hence not speculative: one pass per token.
        let body = r#"{"messages":[{"role":"user","content":"x"}],"temperature":0.01,"max_tokens":1000000}"#;
        let mut s = TcpStream::connect(addr).unwrap();
        write!(s, "POST {CHAT} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        std::thread::sleep(Duration::from_millis(150));
        drop(s);
        let metrics = || fetch_metrics(&format!("http://{addr}/metrics")).unwrap();
        let end = Instant::now() + Duration::from_secs(60);
        while metrics().total_requests == 0 {
            assert!(Instant::now() < end, "still generating");
            std::thread::sleep(Duration::from_millis(20));
        }
        let tokens = metrics().total_completion_tokens;
        assert!((1..15_000).contains(&tokens), "{tokens} tokens for nobody");
    }

    #[test]
    fn deeply_nested_bodies_are_refused() {
        let addr = start("ok");
        for depth in [129, 7_000, 1_000_000] {
            assert!(send(addr, "POST", CHAT, &"[".repeat(depth)).0.starts_with("HTTP/1.1 400"));
        }
        assert!(send(addr, "GET", "/health", "").0.starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn hanging_up_cancels_the_request() {
        let addr = start(&"ab c ".repeat(200_000));
        let body = r#"{"messages":[{"role":"user","content":"x"}],"stream":true,"max_tokens":1000000}"#;
        let mut s = TcpStream::connect(addr).unwrap();
        write!(s, "POST {CHAT} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        s.read_exact(&mut [0; 300]).unwrap();
        drop(s);
        let end = Instant::now() + Duration::from_secs(20);
        let done = || fetch_metrics(&format!("http://{addr}/metrics")).unwrap().total_requests == 1;
        while !done() {
            assert!(Instant::now() < end, "still generating");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

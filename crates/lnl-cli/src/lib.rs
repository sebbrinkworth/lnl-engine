//! The `lnl` command line, as a library.
//!
//! A binary outside this workspace can add accelerators that the workspace does
//! not ship: it calls [`main_with`] with a [`Plugin`] and is otherwise `lnl`.

pub mod args;
mod checks;
mod models;
mod suite;

use std::io::Write;
use std::sync::atomic::AtomicBool;

pub use args::{Accelerators, Plugin};
use args::{Args, Backend, Mode};
use npu4_backend::Res;
use npu4_core::json::json_escape;
use npu4_serve::disk_cache::{model_fingerprint, DiskPrefixCache, DEFAULT_CAP_BYTES};
use npu4_serve::engine::{Engine, EngineOptions, Reject};
use npu4_serve::hud;
use npu4_serve::metrics::{Metrics, MetricsSnapshot};
use npu4_serve::openai::ChatRequest;
use npu4_serve::output::Delta;
use npu4_serve::server::Server;

/// Run the command line of this process and exit on errors.
pub fn main_with(plugin: Option<Plugin>) {
    let mut argv = std::env::args().skip(1).peekable();
    let result = match argv.peek().map(String::as_str) {
        None | Some("-h" | "--help" | "help") => {
            print!("{}", args::usage());
            Ok(())
        }
        Some("top") => hud::run_cli(argv.skip(1)),
        _ => Args::parse(argv).and_then(|args| run(Args { plugin, ..args })),
    };
    if let Err(e) = result {
        eprintln!("lnl: {e}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Res<()> {
    match &args.mode {
        Mode::Bench => checks::bench(&args),
        Mode::Verify => checks::verify(&args),
        Mode::Suite => suite::run(&args),
        Mode::Trace(prompt) => suite::trace(&args, prompt),
        Mode::Score(text) => checks::score(&args, text),
        Mode::Prompt(text) => prompt(&args, text),
        Mode::Serve => {
            let (engine, metrics) = engine(&args)?;
            let server = Server::bind(engine, metrics, args.server)?;
            eprintln!("lnl: http://{}/v1", server.addr()?);
            server.run()
        }
    }
}

fn engine(args: &Args) -> Res<(Engine, Metrics)> {
    let disk = args.disk_cache.as_ref().map(|dir| open_disk_cache(args, dir)).transpose()?;
    let runtime = models::load(args, args.backend)?;
    let (codec, chat) = models::text(args, runtime.config().vocab)?;
    let file_name = |p: &std::path::Path| p.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let metrics = Metrics::new(MetricsSnapshot {
        backend: match args.backend {
            Backend::Npu => "/dev/accel/accel0".into(),
            Backend::Cpu => "cpu".into(),
        },
        pack: file_name(&args.weights),
        drafter: args.draft.as_deref().map(file_name).unwrap_or_default(),
        ..MetricsSnapshot::default()
    });
    let opts = EngineOptions {
        max_ctx: args.ctx,
        tree_nodes: args.tree_nodes,
        disk,
        calibrate: args.backend == Backend::Npu,
        ..EngineOptions::default()
    };
    Ok((Engine::new(runtime, codec, chat, opts, metrics.clone()), metrics))
}

/// States depend on the weights of the model and of its drafter.
fn open_disk_cache(args: &Args, dir: &str) -> Res<DiskPrefixCache> {
    let fail = |e: std::io::Error| format!("disk cache: {e}");
    let mut id = 0;
    if let Some(draft) = &args.draft {
        id = model_fingerprint(draft, "drafter").map_err(fail)?;
    }
    id = model_fingerprint(&args.weights, &format!("{}/{id:x}", args.model)).map_err(fail)?;
    let dir = if dir == "default" { DiskPrefixCache::default_dir() } else { dir.into() };
    DiskPrefixCache::open(dir, id, DEFAULT_CAP_BYTES).map_err(fail)
}

fn prompt(args: &Args, text: &str) -> Res<()> {
    let (mut engine, metrics) = engine(args)?;
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":{}}}],"max_tokens":{}}}"#,
        json_escape(text),
        args.max_tokens
    );
    let req = ChatRequest::parse(body.as_bytes(), &args.model, args.server.thinking)?;
    let mut out = std::io::stdout();
    // Stop once stdout is closed.
    let mut sink = |delta: Delta| match delta {
        Delta::Content(s) => out.write_all(s.as_bytes()).and_then(|()| out.flush()).is_ok(),
        Delta::Reasoning(s) => {
            eprint!("{s}");
            true
        }
        Delta::ToolCall(_) => true,
    };
    let result = engine.generate(&req, &AtomicBool::new(false), &mut sink);
    let (finish, usage) = result.map_err(|(Reject::Request(e) | Reject::Engine(e))| e)?;
    let m = metrics.read();
    println!();
    eprintln!(
        "lnl: {} + {} tokens ({}), prefill {:.0} tok/s, decode {:.1} tok/s",
        usage.prompt_tokens,
        usage.completion_tokens,
        finish.as_str(),
        m.prefill_tok_s,
        m.decode_tok_s
    );
    Ok(())
}

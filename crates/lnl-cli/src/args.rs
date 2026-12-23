//! Command-line arguments.

use std::path::PathBuf;
use std::sync::Arc;

use model_lfm3::Offload;
use npu4_backend::{ModelConfig, Res};
use npu4_core::drm::Device;
use npu4_core::power::PowerMode;
use npu4_serve::hud::TOP_USAGE;
use npu4_serve::server::ServerConfig;

pub fn usage() -> String {
    format!(
        "\
lnl: local inference on Intel Lunar Lake

usage: lnl --model NAME --weights FILE MODE [OPTIONS]
       lnl top {TOP_USAGE}

models:  lfm3-vl-2b, lfm3-1.7b

modes:
  --serve              OpenAI-compatible HTTP server
  --prompt TEXT        answer one prompt on stdout
  --bench              measure prefill, decode and speculative decode
  --suite              decode eight prompts, and the --corpus tasks, with and
                       without speculation; report speed and compare tokens
  --trace FILE         answer the prompt in FILE speculatively; the --json log
                       has the tokens and time of every round
  --score FILE         read the text in FILE token by token and write the
                       logits, for tools/eval/kl.py
  --verify             compare the backend with the CPU reference, and
                       speculative with plain decoding

options:
  --weights FILE       .nnpu pack made by tools/repack
  --draft FILE         DFlash2 .nnpu pack
  --draft-head FILE    smaller LM head for the drafter
  --tokenizer FILE     tokenizer.json (all but --bench and --verify)
  --backend npu|cpu    cpu is the slow reference backend [npu]
  --tree-nodes N       rows per draft tree, 0 for no speculation [16]
  --ctx N              context limit in tokens [32768]
  --max-tokens N       output limit for --prompt and --trace [512]
  --thinking on|off    reasoning unless a request says otherwise [on]

measurement:
  --json FILE          append one JSON object per round and per case
  --corpus FILE        text of the 4K and 16K token tasks of --suite
  --prompts FILE       user messages for --suite, one per line, instead of its
                       own prompts; answers have up to --max-tokens
  --cases A,B          only cases whose name contains one of these
  --plain FILE         take the plain tokens from this earlier --json log
  --positions A:B      logits after the tokens A..B of the --score text
  --logits FILE        where to put them, as f16; the tokens go to FILE.tokens

server:
  --host ADDR          [127.0.0.1]
  --port N             [8080]
  --cors ORIGIN        browser origin allowed to call, or *
  --disk-cache DIR     keep prompt states in DIR; `default` for the user cache
  --power-mode MODE    auto, ac or battery [auto]
  --hud                draw the live view on stderr
"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Npu,
    Cpu,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mode {
    Serve,
    Prompt(String),
    Bench,
    Verify,
    Suite,
    Trace(PathBuf),
    Score(PathBuf),
}

#[derive(Debug)]
pub struct Args {
    pub mode: Mode,
    pub model: String,
    pub weights: PathBuf,
    pub draft: Option<PathBuf>,
    pub draft_head: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub backend: Backend,
    pub tree_nodes: usize,
    pub ctx: usize,
    pub max_tokens: usize,
    pub disk_cache: Option<String>,
    pub measure: Measure,
    pub server: ServerConfig,
    /// Set by the binary, not by the parser.
    pub plugin: Option<Plugin>,
}

/// The optional accelerators of a binary.
#[derive(Clone, Copy, Debug)]
pub struct Plugin {
    pub name: &'static str,
    /// Commit it was built from, for measurement logs.
    pub version: &'static str,
    /// Builds them on the opened NPU.
    pub open: fn(&Arc<Device>, &ModelConfig) -> Res<Accelerators>,
}

#[derive(Default)]
pub struct Accelerators {
    pub target: Offload,
    /// For the drafter's layers.
    pub draft: Offload,
}

/// Options of `--suite`, `--trace` and `--score`.
#[derive(Clone, Debug, Default)]
pub struct Measure {
    pub json: Option<PathBuf>,
    pub corpus: Option<PathBuf>,
    pub prompts: Option<PathBuf>,
    pub cases: Vec<String>,
    pub plain: Option<PathBuf>,
    pub positions: std::ops::Range<usize>,
    pub logits: Option<PathBuf>,
}

impl Args {
    pub fn parse(mut args: impl Iterator<Item = String>) -> Res<Self> {
        let (mut mode, mut model, mut weights) = (None, None, None);
        let (mut draft, mut draft_head, mut tokenizer, mut disk_cache) = (None, None, None, None);
        let mut measure = Measure::default();
        let (mut backend, mut tree_nodes, mut ctx, mut max_tokens) = (Backend::Npu, 16, 32_768, 512);
        let mut server = ServerConfig::default();
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("missing value for {arg}"));
            let bad = |v: String| format!("bad value {v:?} for {arg}");
            let number = |v: String| v.parse::<usize>().map_err(|_| bad(v));
            let new_mode = match arg.as_str() {
                "--serve" => Some(Mode::Serve),
                "--prompt" => Some(Mode::Prompt(value()?)),
                "--bench" => Some(Mode::Bench),
                "--verify" => Some(Mode::Verify),
                "--suite" => Some(Mode::Suite),
                "--trace" => Some(Mode::Trace(value()?.into())),
                "--score" => Some(Mode::Score(value()?.into())),
                _ => None,
            };
            if let Some(m) = new_mode {
                if mode.replace(m).is_some() {
                    return Err("choose one of --serve, --prompt, --bench, --verify, --suite, --trace and --score".into());
                }
                continue;
            }
            match arg.as_str() {
                "--model" => model = Some(value()?),
                "--weights" => weights = Some(value()?.into()),
                "--draft" => draft = Some(value()?.into()),
                "--draft-head" => draft_head = Some(value()?.into()),
                "--json" => measure.json = Some(value()?.into()),
                "--corpus" => measure.corpus = Some(value()?.into()),
                "--prompts" => measure.prompts = Some(value()?.into()),
                "--cases" => measure.cases = value()?.split(',').map(String::from).collect(),
                "--plain" => measure.plain = Some(value()?.into()),
                "--positions" => {
                    let v = value()?;
                    let (a, b) = v.split_once(':').ok_or_else(|| bad(v.clone()))?;
                    measure.positions = number(a.into())?..number(b.into())?;
                }
                "--logits" => measure.logits = Some(value()?.into()),
                "--tokenizer" => tokenizer = Some(value()?.into()),
                "--backend" => {
                    backend = match value()?.as_str() {
                        "npu" => Backend::Npu,
                        "cpu" => Backend::Cpu,
                        v => return Err(bad(v.into())),
                    }
                }
                "--tree-nodes" => tree_nodes = number(value()?)?,
                "--ctx" => ctx = number(value()?)?,
                "--max-tokens" => max_tokens = number(value()?)?,
                "--thinking" => {
                    server.thinking = match value()?.as_str() {
                        "on" => true,
                        "off" => false,
                        v => return Err(bad(v.into())),
                    }
                }
                "--host" => server.host = value()?,
                "--port" => server.port = value()?.parse().map_err(|_| "bad port")?,
                "--cors" => server.cors = Some(value()?),
                "--disk-cache" => disk_cache = Some(value()?),
                "--power-mode" => server.power_mode = PowerMode::parse(&value()?)?,
                "--hud" => server.hud = true,
                _ => return Err(format!("unknown argument {arg}; see lnl --help")),
            }
        }
        let model: String = model.ok_or("--model is required; see lnl --help")?;
        server.model_id = model.clone();
        let args = Self {
            mode: mode.ok_or("choose one of --serve, --prompt, --bench, --verify, --suite, --trace and --score")?,
            model,
            weights: weights.ok_or("--weights is required")?,
            draft,
            draft_head,
            tokenizer,
            backend,
            tree_nodes,
            ctx,
            max_tokens,
            disk_cache,
            measure,
            server,
            plugin: None,
        };
        if args.tokenizer.is_none() && !matches!(args.mode, Mode::Bench | Mode::Verify) {
            return Err("this mode needs --tokenizer".into());
        }
        if args.draft.is_none() && (args.draft_head.is_some() || matches!(args.mode, Mode::Trace(_))) {
            return Err("--draft-head and --trace need --draft".into());
        }
        if matches!(args.mode, Mode::Score(_)) && (args.measure.logits.is_none() || args.measure.positions.is_empty()) {
            return Err("--score needs --logits and --positions".into());
        }
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Res<Args> {
        Args::parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn arguments() {
        let a = parse("--model lfm3-1.7b --weights w.nnpu --bench --backend cpu --thinking off --port 9000").unwrap();
        assert_eq!((a.mode, a.backend, a.server.port), (Mode::Bench, Backend::Cpu, 9000));
        assert_eq!((a.server.model_id.as_str(), a.server.thinking), ("lfm3-1.7b", false));
        for bad in [
            "--bench --weights w",
            "--model m --bench",
            "--model m --weights w",
            "--model m --weights w --bench --verify",
            "--model m --weights w --serve",
            "--model m --weights w --suite",
            "--model m --weights w --trace p --tokenizer t",
            "--model m --weights w --bench --draft-head h",
            "--model m --weights w --bench --ctx many",
            "--model m --weights w --bench --port 99999",
            "--model m --weights w --bench --backend gpu",
            "--model m --weights w --bench --draft",
            "--model m --weights w --tokenizer t --score f --positions 1:9",
            "--model m --weights w --tokenizer t --score f --logits l --positions 9:9",
            "--model m --weights w --tokenizer t --score f --logits l --positions 9",
            "--nope",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}

//! Command-line arguments.

use std::path::PathBuf;

use npu4_backend::Res;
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
  --verify             compare the backend with the CPU reference, and
                       speculative with plain decoding

options:
  --weights FILE       .nnpu pack made by tools/repack
  --draft FILE         DFlash2 .nnpu pack
  --tokenizer FILE     tokenizer.json (--serve and --prompt)
  --backend npu|cpu    cpu is the slow reference backend [npu]
  --tree-nodes N       rows per draft tree, 0 for no speculation [16]
  --ctx N              context limit in tokens [32768]
  --max-tokens N       output limit for --prompt [512]
  --thinking on|off    reasoning unless a request says otherwise [on]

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
}

#[derive(Debug)]
pub struct Args {
    pub mode: Mode,
    pub model: String,
    pub weights: PathBuf,
    pub draft: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub backend: Backend,
    pub tree_nodes: usize,
    pub ctx: usize,
    pub max_tokens: usize,
    pub disk_cache: Option<String>,
    pub server: ServerConfig,
}

impl Args {
    pub fn parse(mut args: impl Iterator<Item = String>) -> Res<Self> {
        let (mut mode, mut model, mut weights) = (None, None, None);
        let (mut draft, mut tokenizer, mut disk_cache) = (None, None, None);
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
                _ => None,
            };
            if let Some(m) = new_mode {
                if mode.replace(m).is_some() {
                    return Err("choose one of --serve, --prompt, --bench and --verify".into());
                }
                continue;
            }
            match arg.as_str() {
                "--model" => model = Some(value()?),
                "--weights" => weights = Some(value()?.into()),
                "--draft" => draft = Some(value()?.into()),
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
            mode: mode.ok_or("choose one of --serve, --prompt, --bench and --verify")?,
            model,
            weights: weights.ok_or("--weights is required")?,
            draft,
            tokenizer,
            backend,
            tree_nodes,
            ctx,
            max_tokens,
            disk_cache,
            server,
        };
        if args.tokenizer.is_none() && matches!(args.mode, Mode::Serve | Mode::Prompt(_)) {
            return Err("--serve and --prompt need --tokenizer".into());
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
            "--model m --weights w --bench --ctx many",
            "--model m --weights w --bench --port 99999",
            "--model m --weights w --bench --backend gpu",
            "--model m --weights w --bench --draft",
            "--nope",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}

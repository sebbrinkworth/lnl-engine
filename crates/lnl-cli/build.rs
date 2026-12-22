//! Records the commit the binary was built from, for measurement logs.

use std::process::Command;

fn main() {
    let git = |args: &[&str]| {
        let out = Command::new("git").args(args).output().ok().filter(|o| o.status.success())?;
        String::from_utf8(out.stdout).ok()
    };
    let mut version = git(&["rev-parse", "--short=12", "HEAD"]).map_or("unknown".into(), |s| s.trim().to_string());
    if git(&["status", "--porcelain", "--", "../.."]).is_some_and(|s| !s.is_empty()) {
        version.push_str("-dirty");
    }
    println!("cargo:rustc-env=LNL_GIT_SHA={version}");
    // Any change of the sources or a new commit.
    println!("cargo:rerun-if-changed=../../crates");
    println!("cargo:rerun-if-changed=../../.git/logs/HEAD");
}

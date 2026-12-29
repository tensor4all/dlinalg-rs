//! Capture the compiler and git revision at build time for the benchmark records.

use std::{
    env,
    ffi::OsStr,
    path::{Path, PathBuf},
    process::Command,
};

fn output(program: impl AsRef<OsStr>, args: &[&str], dir: Option<&Path>) -> Option<String> {
    let mut command = Command::new(program);
    command.args(args);
    if let Some(dir) = dir {
        command.current_dir(dir);
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"));
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| OsStr::new("rustc").to_os_string());
    let rustc_version =
        output(&rustc, &["--version"], None).unwrap_or_else(|| "unknown".to_string());
    let git_commit = output("git", &["rev-parse", "HEAD"], Some(&manifest))
        .unwrap_or_else(|| "unknown".to_string());
    let git_dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(&manifest)
        .output()
        .ok()
        .is_some_and(|output| output.status.success() && !output.stdout.is_empty());
    println!("cargo:rustc-env=DLINALG_BUILD_RUSTC={rustc_version}");
    println!("cargo:rustc-env=DLINALG_BUILD_GIT_COMMIT={git_commit}");
    println!("cargo:rustc-env=DLINALG_BUILD_GIT_DIRTY={git_dirty}");
    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=benches");
    println!("cargo:rerun-if-changed=tests");
    println!("cargo:rerun-if-changed=../Cargo.lock");
    println!("cargo:rerun-if-changed=../.git/HEAD");
    println!("cargo:rerun-if-changed=../.git/index");
    println!("cargo:rerun-if-changed=../.git/refs");
}

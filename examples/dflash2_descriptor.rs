//! Offline metadata-only DFlash2 export / independent readback. No target
//! loader, device or inference dispatch is linked into the inspection path.
//!
//! cargo run --locked --example dflash2_descriptor -- --help

use clap::Parser;
use std::{io::Write, path::PathBuf};

// The inference modules are binary-private. Import only these three leaves,
// so the example uses exactly the same reader without widening the lib API.
#[path = "../src/inference/spec_decode/dflash2/config.rs"]
pub mod config;
#[path = "../src/inference/spec_decode/dflash2/metadata.rs"]
pub mod metadata;
#[path = "../src/inference/spec_decode/dflash2/schema.rs"]
pub mod schema;

#[derive(Parser)]
#[command(about = "Inspect a pinned DFlash2 config; does not establish runtime compatibility")]
struct Args {
    repository: String,
    revision: String,
    target_architecture: String,
    target_model: String,
    config: PathBuf,
    /// Verify a separately produced descriptor and report required tensor shapes
    /// instead of emitting a descriptor. Both operations require the original config.
    #[arg(long)]
    readback: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let descriptor = metadata::inspect(
        &args.repository,
        &args.revision,
        &args.target_architecture,
        &args.target_model,
        &args.config,
    )?;
    let mut out = std::io::stdout().lock();
    if let Some(path) = args.readback {
        let plan = descriptor.readback(&path)?;
        serde_json::to_writer_pretty(&mut out, &plan.requirements())?;
    } else {
        serde_json::to_writer_pretty(&mut out, &descriptor)?;
    }
    writeln!(out)?;
    Ok(())
}

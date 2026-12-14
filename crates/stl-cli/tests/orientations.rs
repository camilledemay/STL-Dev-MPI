//! Regression checks for `L` (orientations) and the orientation-aligned
//! frame: the plan follows `--L`, and a frame estimated with other
//! orientations is refused (it is another statistic, ADR 0002).

use std::path::Path;
use stl_cli::ensemble::cli::{setup, setup_rotated};
use stl_mpi::io;

const NSIDE: usize = 8;

fn frame(dir: &Path, orientations: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let npix = 12 * NSIDE * NSIDE;
    io::write_npy(&dir.join("angle_dg0.npy"), &vec![0.0; npix]).unwrap();
    let report = serde_json::json!({"schema": "stl-ensemble-rotation-1", "nside": NSIDE,
                                    "orientations": orientations, "kernel": 5, "smooth": 2});
    std::fs::write(dir.join("rotation.json"), report.to_string()).unwrap();
}

/// The plan and the geometry carry the requested number of orientations; the
/// aligned-frame setup takes a matching frame and refuses a mismatched one.
#[test]
fn orientations_reach_the_plan_and_the_frame() {
    let scales = NSIDE.ilog2() as usize + 1;
    let plan = |l: usize| setup(NSIDE, scales, 64, l);
    let (geo4, _, p4) = plan(4);
    let (geo8, _, p8) = plan(8);
    assert_eq!((geo4.l, geo8.l), (4, 8));
    assert!(p8.len() > 4 * p4.len(), "S3/S4 grow as L^2/L^3: {} -> {}", p4.len(), p8.len());

    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("orientations_frame");
    std::fs::create_dir_all(&root).unwrap();
    let matching = root.join("matching");
    frame(&matching, 8);
    let (geo, _, plan) = setup_rotated(NSIDE, scales, 64, 8, Some(&matching)).unwrap();
    assert_eq!(geo.l, 8);
    assert_eq!(plan.len(), p8.len());

    let stale = root.join("stale");
    frame(&stale, 4);
    let err = setup_rotated(NSIDE, scales, 64, 8, Some(&stale)).unwrap_err();
    assert!(err.contains("L = 4") && err.contains("L = 8"), "{err}");
}

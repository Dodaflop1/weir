//! Design 0036, phase 4: the trade state (IR 31, §3.9, §5.2). A hand case through both schedules and every block
//! size, the goldens (`v31_trade_state*`, which the Python engine wrote), what the parser refuses, and the planted
//! bugs of §8 that phase 4 can hold, each caught. (The Python suite checks random strategies bit for bit against the
//! Python engine, and the shared generator draws `trade` nodes for the no-allocation, snapshot and robustness tests.)

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::batch::{run_blocked, BLOCK};
use crate::broker::N_TRADE;
use crate::cs::Bug;
use crate::ir::Op;
use crate::panel_tests::{assert_caught, check_goldens, golden_dir, same};
use crate::Program;

const NAN: f64 = f64::NAN;
const BLOCKS: [usize; 5] = [1, 2, 7, 64, BLOCK];

/// A strategy on `(open, high, low, close, sig)`: long 10 units on `sig`, a stop 4% under the fill, out at the open after
/// the third bar with prices in the trade, once it has been held on more than two rows (a running sum, so that a node
/// with state is in the region). Its outputs are the trade's fields
/// and the broker's exit price. `edit` changes a line of it.
fn program(edit: impl Fn(&str) -> String) -> Result<Program, crate::LoadError> {
    let mut lines: Vec<String> = ["open", "high", "low", "close", "sig"].iter().enumerate()
        .map(|(i, n)| format!("input {i} {n} Price")).collect();
    let mut nodes: Vec<String> = (0..5).map(|i| format!("input 0 1 {i}.0")).collect();
    nodes.push("const 0 1 0.0".into()); // 5: no market-on-close
    nodes.push("trade 5 0 1 2 3 5 0".into()); // 6, and its slots 7 to 22
    nodes.extend((1..N_TRADE).map(|j| format!("slot 1 6 1 {j}.0")));
    nodes.push("cumsum 1 8 0".into()); // 23: of in_position
    nodes.push("const 0 1 2.0".into()); // 24
    nodes.push("ge 2 10 24 0".into()); // 25: bars >= 2
    nodes.push("gt 2 23 24 0".into()); // 26
    nodes.push("and 2 25 26 0".into()); // 27
    nodes.push("const 0 1 -0.04".into()); // 28
    nodes.push("const 0 1 nan".into()); // 29
    nodes.push("broker 12 0 1 2 3 4 27 28 29 29 5 29 6 18 0.0 0.0 10.0 1.0 10000.0 0.0 0.0 0.0 1.0 2.0 0.0 0.0 0.0 0.0 \
                0.0 0 0 32768".into()); // 30
    nodes.extend((1..15).map(|j| format!("slot 1 30 1 {j}.0")));
    let outs: Vec<usize> = (6..6 + N_TRADE).chain([35]).collect();
    lines.extend(outs.iter().enumerate().map(|(j, _)| format!("output {j} y{j} Ratio")));
    lines.push("inputs 5".into());
    lines.push(format!("nodes {}", nodes.len()));
    lines.extend(nodes);
    let o: Vec<String> = outs.iter().map(usize::to_string).collect();
    lines.push(format!("outputs {} {}", o.len(), o.join(" ")));
    Program::from_ir(&format!("weir-ir 31\n{}\n", lines.iter().map(|l| edit(l)).collect::<Vec<_>>().join("\n")))
}

/// Seven bars: decided at the first close, filled at 100, one of them without prices, out at the open of the sixth.
fn bars() -> Vec<Vec<f64>> {
    let rows = [[100.0, 100.0, 100.0, 100.0, 1.0], [100.0, 103.0, 99.0, 102.0, 0.0], [102.0, 107.0, 101.0, 106.0, 0.0],
                [NAN, NAN, NAN, NAN, 0.0], [106.0, 108.0, 104.0, 105.0, 0.0], [104.0, 104.0, 104.0, 104.0, 0.0],
                [104.0, 104.0, 104.0, 104.0, 0.0]];
    (0..5).map(|c| rows.iter().map(|r| r[c]).collect()).collect()
}

/// Bar, output, value: the trade's fields in `engine_py.TRADE_FIELDS`' order, then the exit price (17).
const WANT: [(usize, usize, f64); 28] = [
    (0, 0, 0.0), (0, 4, NAN), (0, 16, 0.0),
    // the fill bar: long 10 at 100, R 4, no stop acting yet
    (1, 0, 10.0), (1, 1, 1.0), (1, 2, 1.0), (1, 3, 100.0), (1, 4, 0.0), (1, 6, 1.0), (1, 9, 2.0), (1, 10, 19.0),
    (1, 11, 0.5), (1, 12, 103.0), (1, 13, 99.0), (1, 14, NAN), (1, 16, 1.0),
    (2, 4, 1.0), (2, 11, 1.5), (2, 12, 107.0), (2, 14, 96.0),
    // no prices: the trade as it was, unmarked
    (3, 4, 1.0), (3, 9, NAN), (3, 12, 107.0),
    // the third bar in the trade: the exit it decides fills at the next open
    (4, 4, 2.0), (4, 17, NAN), (5, 7, 1.0), (5, 8, 3.0), (5, 17, 104.0),
];

fn hand_mismatch() -> Option<String> {
    let p = program(str::to_string).unwrap();
    let cols = bars();
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let (t, k) = (cols[0].len(), p.outputs().len());
    let check = |what: &str, got: &dyn Fn(usize, usize) -> f64| {
        WANT.iter().find(|&&(r, j, w)| !same(got(r, j), w))
            .map(|&(r, j, w)| format!("{what}: output {j} on bar {r} is {}, not {w}", got(r, j)))
    };
    let mut live = vec![0.0; t * k];
    let mut s = p.stream();
    for (r, row) in live.chunks_mut(k).enumerate() {
        s.update_into(&cols.iter().map(|c| c[r]).collect::<Vec<_>>(), row).unwrap();
    }
    check("live", &|r, j| live[r * k + j]).or_else(|| {
        BLOCKS.iter().find_map(|&block| {
            let mut out = vec![0.0; t * k];
            run_blocked(&p.inner.ir, &refs, t, &mut out, block);
            check(&format!("blocks of {block}"), &|r, j| out[j * t + r])
        })
    })
}

/// `v31_trade_state` in blocks of every size and through a stream snapshotted every seven rows, then the panel goldens.
fn goldens_mismatch() -> Option<String> {
    replay_mismatch("v31_trade_state").or_else(check_goldens)
}

/// A one-instrument golden in blocks of every size, then through a stream snapshotted every seven rows.
pub(crate) fn replay_mismatch(name: &str) -> Option<String> {
    let p = Program::load(golden_dir().join(format!("{name}.weir-ir"))).unwrap();
    let text = std::fs::read_to_string(golden_dir().join(format!("{name}.golden"))).unwrap();
    let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let rows: Vec<(Vec<f64>, Vec<f64>)> = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| {
        let (ins, outs) = l.split_once("->").unwrap();
        (ins.split_whitespace().map(hex).collect(), outs.split_whitespace().map(hex).collect())
    }).collect();
    let (t, k) = (rows.len(), p.outputs().len());
    let cols: Vec<Vec<f64>> = (0..p.inputs().len()).map(|c| rows.iter().map(|r| r.0[c]).collect()).collect();
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    for block in BLOCKS {
        let mut out = vec![0.0; t * k];
        run_blocked(&p.inner.ir, &refs, t, &mut out, block);
        for (r, (_, want)) in rows.iter().enumerate() {
            if let Some(j) = (0..k).find(|&j| !same(out[j * t + r], want[j])) {
                return Some(format!("blocks of {block}: output {j} at row {r}: {} != {}", out[j * t + r], want[j]));
            }
        }
    }
    let (mut s, mut live) = (p.stream(), vec![0.0; k]);
    for (r, (ins, want)) in rows.iter().enumerate() {
        if r % 7 == 6 {
            s = crate::Stream::restore(&p, &s.snapshot()).unwrap();
        }
        s.update_into(ins, &mut live).unwrap();
        if let Some(j) = (0..k).find(|&j| !same(live[j], want[j])) {
            return Some(format!("live: output {j} at row {r}: {} != {}", live[j], want[j]));
        }
    }
    None
}

#[test]
fn a_trade_bar_by_bar() {
    assert_eq!(hand_mismatch(), None);
}

#[test]
#[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
fn the_trade_state_goldens_hold() {
    assert_eq!(goldens_mismatch(), None);
}

#[test]
#[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
fn planted_trade_state_bugs_are_caught() {
    for bug in [Bug::TradeStateLate, Bug::RegionColumnwise] {
        assert_caught(bug, hand_mismatch);
        assert_caught(bug, goldens_mismatch);
    }
}

#[test]
fn the_region_is_what_lies_between_the_trade_and_its_broker() {
    let p = program(str::to_string).unwrap();
    let g = p.inner.ir.region.as_ref().unwrap();
    assert_eq!((g.trade, &g.nodes[..]), (6, &[6, 23, 25, 26, 27, 30][..]));
    assert_eq!(g.reads, [0, 1, 2, 3, 4, 5, 24, 28, 29]);
    assert_eq!(g.exports, (6..23).chain([35]).collect::<Vec<_>>());
    assert!(g.order.iter().all(|&i| i == 6 || matches!(p.inner.ir.ops[i], Op::Input(_) | Op::Const(_))));
    // a program without a `trade` node has none, and keeps its own order
    let plain = Program::load(golden_dir().join("v7_strategy.weir-ir")).unwrap();
    assert!(plain.inner.ir.region.is_none());
}

#[test]
fn what_the_parser_refuses() {
    let refused = |from: &'static str, to: &'static str| {
        program(|l| if l.starts_with(from) { to.to_string() } else { l.to_string() }).unwrap_err().to_string()
    };
    // the halves of the step must read the same bar: another node for the market-on-close
    assert!(refused("trade 5", "trade 5 0 1 2 3 4 0").contains("must have the args its broker"));
    assert!(refused("trade 5", "trade 5 0 1 3 2 5 0").contains("must have the args its broker"));
    assert!(refused("trade 5", "trade 4 0 1 2 3 0").contains("takes 5 to 17 args and no params"));
    assert!(refused("trade 5", "trade 5 0 1 2 3 5 1 1.0").contains("takes 5 to 17 args and no params"));
    // a broker that names another node
    let e = program(|l| l.replace("29 6 18 0.0", "29 5 18 0.0")).unwrap_err().to_string();
    assert!(e.contains("doesn't name the `trade` node"), "{e}");
    // a trade without its broker: the bit cleared
    let e = program(|l| l.replace("broker 12", "broker 11").replace("29 6 18 0.0", "29 18 0.0").replace(" 32768", " 0"))
        .unwrap_err().to_string();
    assert!(e.contains("flag word") || e.contains("1 `trade` nodes and 0 brokers"), "{e}");
    // an older file, as one of IR 30 with the op
    let text = std::fs::read_to_string(golden_dir().join("v31_trade_state.weir-ir")).unwrap();
    let e = Program::from_ir(&text.replace("weir-ir 31", "weir-ir 30")).unwrap_err().to_string();
    assert!(e.contains("needs IR 31 or later"), "{e}");
    // a comparison across instruments in the region
    let ranked = |l: &str| match l {
        "inputs 5" => "inputs 5\nlanes 1".to_string(),
        "const 0 1 2.0" => "const 0 1 nan".to_string(),
        "gt 2 23 24 0" => "cs_rank 3 23 24 24 1 1.0".to_string(),
        l => l.to_string(),
    };
    let e = program(ranked).unwrap_err().to_string();
    assert!(e.contains("compares instruments") && e.contains("W0231"), "{e}");
}

#[test]
fn a_state_no_stream_can_be_in_is_refused() {
    use crate::broker::{Blocks, Broker, N_ARGS, N_PARAMS};
    use crate::snapshot::{Reader, Writer};
    let mut p = [0.0; N_PARAMS];
    p[2] = 1.0;
    p[3] = 1.0;
    p[4] = 100.0;
    let new = || {
        let args: Vec<usize> = (0..=N_ARGS).collect();
        Broker::with_blocks(&args, &p, None, Blocks { trade: true, ..Blocks::default() }).unwrap()
    };
    let b = new();
    let mut bytes = [0u8; 256];
    let mut w = Writer::new(&mut bytes);
    b.save(&mut w);
    let n = w.written();
    // the last seven values: best, bars, worst, R, stop, target, the pending side
    assert!(new().load(&mut Reader::body(&bytes[..n])).is_ok());
    for (at, v) in [(6, 3.0), (1, 0.5)] {
        let mut bad = bytes;
        let i = n - 8 * at;
        bad[i..i + 8].copy_from_slice(&f64::to_le_bytes(v));
        assert!(new().load(&mut Reader::body(&bad[..n])).is_err(), "value {at} from the end");
    }
}

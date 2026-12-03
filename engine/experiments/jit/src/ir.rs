//! A small parser for the subset of Weir IR the prototype compiles.
//! The real parser is `engine/src/program.rs`; this one only keeps what the
//! lowering needs (it trusts the IR, which the real parser has already checked).

#[derive(Clone, Debug)]
pub enum Node {
    Input(usize),
    Const(f64),
    Op(String, Vec<usize>, Vec<f64>),
    /// captures, initial state, body, yields
    Scan(Vec<usize>, Vec<f64>, Vec<Node>, Vec<usize>),
    Slot(#[allow(dead_code)] usize),
}

pub struct Ir {
    pub n_inputs: usize,
    pub nodes: Vec<Node>,
    pub outputs: Vec<usize>,
}

fn nums<T: std::str::FromStr>(tok: &mut std::str::SplitWhitespace) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    let n: usize = tok.next().unwrap().parse().unwrap();
    (0..n).map(|_| tok.next().unwrap().parse().unwrap()).collect()
}

fn parse_nodes(lines: &mut dyn Iterator<Item = &str>, end: &str) -> (Vec<Node>, Vec<usize>) {
    let mut nodes = Vec::new();
    loop {
        let line = lines.next().expect("IR ended early");
        let mut tok = line.split_whitespace();
        let head = tok.next().unwrap();
        if head == end || (end == "output" && head == "outputs") {
            let idx = if head == "output" { vec![tok.next().unwrap().parse().unwrap()] } else { nums(&mut tok) };
            return (nodes, idx);
        }
        let args: Vec<usize> = nums(&mut tok);
        let params: Vec<f64> = nums(&mut tok);
        nodes.push(match head {
            "input" => Node::Input(params[0] as usize),
            "const" => Node::Const(params[0]),
            "slot" => Node::Slot(args[0]),
            "scan" => {
                assert_eq!(lines.next().map(str::trim), Some("{"));
                let (body, yields) = parse_nodes(lines, "yield");
                assert_eq!(lines.next().map(str::trim), Some("}"));
                Node::Scan(args, params, body, yields)
            }
            op => Node::Op(op.to_string(), args, params),
        });
    }
}

pub fn parse(text: &str) -> Ir {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    lines.next(); // header
    let n_inputs = lines.next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    lines.next(); // nodes N
    let (nodes, outputs) = parse_nodes(&mut lines, "output");
    Ir { n_inputs, nodes, outputs }
}

/// The text of each top-level node (a scan spans several lines), for building
/// prefix programs in the profiler.
pub fn top_level_blocks(text: &str) -> (Vec<String>, Vec<String>) {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let header = lines[..2].iter().map(|s| s.to_string()).collect();
    let mut blocks = Vec::new();
    let mut i = 3;
    while i < lines.len() {
        let l = lines[i].trim();
        if l.starts_with("output") {
            break;
        }
        let mut block = lines[i].to_string();
        if l.starts_with("scan") {
            let mut depth = 0;
            loop {
                i += 1;
                let t = lines[i].trim();
                block.push('\n');
                block.push_str(lines[i]);
                if t == "{" {
                    depth += 1;
                } else if t == "}" {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
        }
        blocks.push(block);
        i += 1;
    }
    (header, blocks)
}

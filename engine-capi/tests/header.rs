//! `include/weir.h` mirrors `src/lib.rs` one to one (design 0006, D10): the
//! same functions, and for each the same return and argument types. The
//! header is hand-written, so this test reads both files and compares them;
//! `tests/c/smoke.c` then calls the functions through the header in CI.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn read(rel: &str) -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)).unwrap()
}

/// A Rust type of the C ABI as the C type it must be declared with.
fn c_type(rust: &str) -> String {
    let rust = rust.trim();
    if let Some(inner) = rust.strip_prefix("*const ") {
        return format!("{}*", c_pointee(inner, true));
    }
    if let Some(inner) = rust.strip_prefix("*mut ") {
        return format!("{}*", c_pointee(inner, false));
    }
    match rust {
        "" | "()" => "void",
        "usize" => "size_t",
        "i32" => "int",
        "u32" => "uint32_t",
        "u64" => "uint64_t",
        "i64" => "int64_t",
        "u8" => "uint8_t",
        "f64" => "double",
        "c_char" => "char",
        other => panic!("no C type for `{other}`"),
    }
    .to_string()
}

/// The pointee of a pointer; `const` pointees are written `const T` in C.
fn c_pointee(inner: &str, is_const: bool) -> String {
    let inner = inner.trim();
    let base = match inner {
        "Program" => "WeirProgram".to_string(),
        "CStream" => "WeirStream".to_string(),
        "CPanelStream" => "WeirPanelStream".to_string(),
        "CBatchRun" => "WeirBatchRun".to_string(),
        "CPanelBatchRun" => "WeirPanelBatchRun".to_string(),
        "WeirOverflow" | "WeirPanelOverflow" | "WeirTickError" | "WeirSnapshotError" | "WeirEventInfo"
        | "WeirEventTable" | "WeirTakenEvent" | "WeirAbsentFill" => inner.to_string(),
        p => c_type(p),
    };
    // as C spells it, without spaces: `const T *` for a const value, `T *const *` for a const pointer
    match (is_const, inner.starts_with('*')) {
        (false, _) => base,
        (true, false) => format!("const{base}"),
        (true, true) => format!("{base}const"),
    }
}

/// Remove spaces and normalise `T const *` spellings: "const double *const *" -> "constdouble*const*".
fn squash(c: &str) -> String {
    c.split_whitespace().collect::<String>()
}

/// `fn name(args) -> ret` signatures of the `extern "C"` functions in lib.rs.
fn rust_signatures() -> BTreeMap<String, (String, Vec<String>)> {
    let src = read("src/lib.rs");
    let mut out = BTreeMap::new();
    for (start, _) in src.match_indices("extern \"C\" fn ") {
        let rest = &src[start + "extern \"C\" fn ".len()..];
        let name = &rest[..rest.find('(').unwrap()];
        // the argument list, up to its matching parenthesis
        let open = rest.find('(').unwrap();
        let mut depth = 0;
        let mut close = open;
        for (i, ch) in rest[open..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = open + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        let args: Vec<String> = rest[open + 1..close]
            .split(',')
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .map(|a| squash(&c_type(a.split_once(':').unwrap().1)))
            .collect();
        let after = &rest[close + 1..rest[close..].find('{').unwrap() + close];
        let ret = after.trim().strip_prefix("->").unwrap_or("").trim();
        out.insert(name.to_string(), (squash(&c_type(ret)), args));
    }
    out
}

/// The prototypes in weir.h, with parameter names dropped.
fn header_signatures() -> BTreeMap<String, (String, Vec<String>)> {
    signatures(&read("include/weir.h"))
}

/// The prototypes in a piece of the header.
fn signatures(h: &str) -> BTreeMap<String, (String, Vec<String>)> {
    // drop comments and preprocessor lines
    let mut text = String::new();
    let mut rest = h;
    while let Some(i) = rest.find("/*") {
        text.push_str(&rest[..i]);
        rest = &rest[i + rest[i..].find("*/").unwrap() + 2..];
    }
    text.push_str(rest);
    let text: String =
        text.lines().filter(|l| !l.trim_start().starts_with('#')).collect::<Vec<_>>().join("\n");
    let mut out = BTreeMap::new();
    for decl in text.split(';') {
        let decl = decl.trim();
        let Some(open) = decl.find("weir_").and_then(|w| decl[w..].find('(').map(|o| w + o)) else { continue };
        if !decl.ends_with(')') || decl.starts_with("typedef") || decl.contains('{') {
            continue;
        }
        let head = &decl[..open];
        let name_at = head.rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map_or(0, |i| i + 1);
        let name = head[name_at..].to_string();
        let ret = squash(&head[..name_at]);
        let params = &decl[open + 1..decl.len() - 1];
        let args: Vec<String> = if params.trim() == "void" {
            Vec::new()
        } else {
            params
                .split(',')
                .map(|p| {
                    let p = p.trim();
                    // drop the parameter's name: the last identifier
                    let cut = p.rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map_or(0, |i| i + 1);
                    squash(&p[..cut])
                })
                .collect()
        };
        out.insert(name, (ret, args));
    }
    out
}

#[test]
fn the_header_declares_every_function_with_its_types() {
    let rust = rust_signatures();
    let header = header_signatures();
    assert!(rust.len() >= 30, "found only {} functions in lib.rs", rust.len());
    let missing: Vec<&String> = rust.keys().filter(|k| !header.contains_key(*k)).collect();
    let extra: Vec<&String> = header.keys().filter(|k| !rust.contains_key(*k)).collect();
    assert!(missing.is_empty(), "weir.h doesn't declare {missing:?}");
    assert!(extra.is_empty(), "weir.h declares functions lib.rs doesn't export: {extra:?}");
    let mut wrong = Vec::new();
    for (name, sig) in &rust {
        if &header[name] != sig {
            wrong.push(format!("{name}: lib.rs has {sig:?}, weir.h has {:?}", header[name]));
        }
    }
    assert!(wrong.is_empty(), "prototypes differ:\n{}", wrong.join("\n"));
}

/// Design 0042, Appendix C: the functions for Weir's own Python package. Every other one is public, and from 1.0
/// can't be moved here.
const PRIVATE: [&str; 15] = [
    "weir_compile",
    "weir_compile_with_time_inputs",
    "weir_panel_batch_long_absent_fills",
    "weir_panel_batch_run_absent_fills",
    "weir_panel_stream_adjust_state",
    "weir_panel_stream_push_event_raw",
    "weir_panel_stream_set_adjust_memo",
    "weir_panel_stream_set_split_memo",
    "weir_panel_stream_split_memo",
    "weir_stream_adjust_state",
    "weir_stream_push_event_raw",
    "weir_stream_set_adjust_memo",
    "weir_stream_set_split_memo",
    "weir_stream_split_memo",
    "weir_stream_update",
];

#[test]
fn the_private_section_holds_the_python_packages_functions_and_no_other() {
    let h = read("include/weir.h");
    let at = h.find("-- private").expect("weir.h has a private section");
    let (public, private) = h.split_at(h[..at].rfind("/*").unwrap());
    let names: Vec<String> = signatures(private).into_keys().collect();
    assert_eq!(names, PRIVATE);
    // the public part doesn't send its reader to a private function, in a prototype or a comment
    // (`weir_stream_update*` is a pattern for the public ones)
    let ends = |rest: &str| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_' || c == '*');
    let names_it = |p: &&&str| public.match_indices(**p).any(|(i, _)| ends(&public[i + p.len()..]));
    let named: Vec<&&str> = PRIVATE.iter().filter(names_it).collect();
    assert!(named.is_empty(), "the public part of weir.h names {named:?}");
}

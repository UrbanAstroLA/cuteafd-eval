//! Offline replay of CuteAFD's shipped RepeatGuard (v5.0.0 = v6.0.0, blob d65d07d9) over saved token streams.
//! Input (stdin): one JSON object per line, {"id": "<key>", "tokens": [u32, ...]}; the stream is every generated
//! token in emission order, as glm5_flash/serve.rs:466 feeds it. Output (stdout): one JSON object per line.
//! No dependencies: the input parser accepts exactly this shape.
mod repeat_guard;
use repeat_guard::{LoopHit, RepeatGuard};
use std::io::{self, BufRead, Write};

fn first_hit(ids: &[u32], run: u32, copies: u32, span: u32, fast_copies: u32) -> String {
    let mut g = RepeatGuard::new(run, copies, span, fast_copies);
    for (i, &t) in ids.iter().enumerate() {
        if let Some(hit) = g.push(t) {
            return match hit {
                LoopHit::Repeat { period } => format!(
                    "{{\"at\":{},\"rule\":\"R\",\"period\":{},\"run\":{},\"span_from_first\":{}}}",
                    i + 1, period, g.consecutive(), g.period_hint().map_or(0, |p| p)),
                LoopHit::Fast { period } => format!(
                    "{{\"at\":{},\"rule\":\"F\",\"period\":{},\"span\":{}}}", i + 1, period, g.fast_span(period)),
            };
        }
    }
    "null".to_string()
}

fn parse(line: &str) -> Option<(String, Vec<u32>)> {
    let id_key = line.find("\"id\"")?;
    let rest = &line[id_key + 4..];
    let q1 = rest.find('"')? + 1;
    let q2 = q1 + rest[q1..].find('"')?;
    let id = rest[q1..q2].to_string();
    let tk = line.find("\"tokens\"")?;
    let lb = tk + line[tk..].find('[')? + 1;
    let rb = lb + line[lb..].find(']')?;
    let ids = line[lb..rb].split(',').filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<u32>()).collect::<Result<Vec<_>, _>>().ok()?;
    Some((id, ids))
}

fn main() {
    let stdin = io::stdin();
    let mut out = io::BufWriter::new(io::stdout());
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        if line.trim().is_empty() { continue; }
        let (id, ids) = parse(&line).expect("each line is {\"id\": str, \"tokens\": [u32]}");
        writeln!(out, "{{\"id\":\"{}\",\"n\":{},\"shipped\":{},\"r_only\":{},\"f_only\":{},\"copies4\":{}}}",
            id, ids.len(),
            first_hit(&ids, 512, 8, 1024, 8),
            first_hit(&ids, 512, 8, 0, 8),
            first_hit(&ids, 0, 8, 1024, 8),
            first_hit(&ids, 512, 4, 1024, 4)).unwrap();
    }
}

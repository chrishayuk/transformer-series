//! Q-LM's learned-attention block (FBLOCK arm F1, ATTENTION-SCALE-001 BC-100k), run from its
//! immutable checkpoint by the engine itself: `qlm-format` opens and verifies the checkpoint,
//! `qlm-block` computes. Nothing here computes a score, a weight, a read or a logit.
//!
//! What this file adds is the `qlm` command's front end, copied from `qlm-cli/src/block.rs` at
//! the same revision (aa0c986) so the browser gives the command's answers: its tokenizer, its
//! splitmix64 generator, its sampling loop and its printed layout. Each answer carries `text`,
//! exactly what `qlm block explain | generate | score` prints, and the tests compare the two.
use qlm_block::{Mode, Model, Policy, Session};
use qlm_format::Checkpoint;
use serde_json::{json, Value as Json};
use std::collections::HashMap;
use std::fmt::Write;

/// Bounds, so a request cannot make the page compute for long.
const MAX_TOKENS: usize = 64;
const MAX_SAMPLES: usize = 10;
const MAX_TOP: usize = 20;
const MAX_SENTENCES: usize = 5000;

pub struct Loaded {
    ck: Checkpoint,
    m: Model,
    index: HashMap<String, usize>,
}

/// Open and verify the checkpoint (format, every file's sha256, the id), then build the model.
pub fn load(path: &str) -> Result<Loaded, String> {
    let ck = Checkpoint::open(path).map_err(|e| format!("{path}: {e}"))?;
    let m = Model::from_checkpoint(&ck).map_err(|e| format!("{path}: {e}"))?;
    let index = ck.vocab.iter().enumerate().map(|(i, w)| (w.clone(), i)).collect();
    Ok(Loaded { ck, m, index })
}

/// ts_prep's normalisation, as the command has it: lowercase; [a-z]+ | [0-9]+ | one other
/// non-space character; the literal `<unk>` stays one token.
fn tokenize(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    for (i, part) in lower.split("<unk>").enumerate() {
        if i > 0 {
            out.push("<unk>".to_string());
        }
        tokenize_plain(part, &mut out);
    }
    out
}

fn tokenize_plain(text: &str, out: &mut Vec<String>) {
    let mut cur = String::new();
    let mut kind = 0u8; // 1 letters, 2 digits
    for c in text.chars() {
        let k = if c.is_ascii_lowercase() {
            1
        } else if c.is_ascii_digit() {
            2
        } else {
            0
        };
        if k != 0 && k == kind {
            cur.push(c);
            continue;
        }
        if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        kind = k;
        if k != 0 {
            cur.push(c);
        } else if !c.is_whitespace() {
            out.push(c.to_string());
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
}

/// Token ids; a word outside the vocabulary becomes `<unk>`, as in the command.
fn ids(l: &Loaded, text: &str) -> Result<Vec<usize>, String> {
    let unk = l.index.get("<unk>").copied();
    let toks: Result<Vec<usize>, String> = tokenize(text)
        .iter()
        .map(|w| l.index.get(w).copied().or(unk).ok_or_else(|| format!("{w:?} is not in the vocabulary")))
        .collect();
    let toks = toks?;
    if toks.len() > MAX_TOKENS {
        return Err(format!("at most {MAX_TOKENS} words"));
    }
    Ok(toks)
}

fn word(l: &Loaded, i: usize) -> &str {
    if i == l.m.start() {
        "START"
    } else if i == l.m.end() {
        "END"
    } else {
        &l.ck.vocab[i]
    }
}

/// splitmix64: the command's generator for reproducible sampling.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The checkpoint's identity and shape (`qlm block inspect`'s first lines).
pub fn inspect(l: &Loaded) -> Result<Json, String> {
    let m = &l.m;
    let files: Json = l.ck.manifest["arrays"]
        .as_object()
        .map(|a| a.iter().map(|(k, v)| (k.clone(), v["sha256"].clone())).collect())
        .unwrap_or_default();
    Ok(json!({"id": l.ck.id, "arm": m.arm.name(), "attention": m.attention.to_json(), "words": m.v, "d": m.d(),
              "bands": m.address.bands, "vocab_sha256": l.ck.manifest["vocab"]["sha256"], "array_sha256": files,
              "train_sentences": l.ck.manifest["data"]["train_sentences"]}))
}

/// `qlm block generate CKPT --prompt P --seed S --samples N --max M`: one session per sample,
/// sampled with the command's generator, until END or `max` words.
pub fn generate(l: &Loaded, prompt: &str, seed: u64, samples: usize, max: usize) -> Result<Json, String> {
    if samples == 0 || samples > MAX_SAMPLES || max == 0 || max > MAX_TOKENS {
        return Err(format!("between 1 and {MAX_SAMPLES} samples of at most {MAX_TOKENS} words"));
    }
    let mut rng = Rng(seed);
    let prompt = ids(l, prompt)?;
    let mut lines = Vec::new();
    for _ in 0..samples {
        let mut s = Session::new(&l.m, Policy::Threshold)?;
        prompt.iter().for_each(|&t| {
            s.push(t);
        });
        while s.tokens().len() < max {
            let t = s.sample(rng.next());
            if t == l.m.end() {
                break;
            }
            s.push(t);
        }
        lines.push(s.tokens().iter().map(|&t| word(l, t)).collect::<Vec<_>>());
    }
    let text: String = lines.iter().map(|w| w.join(" ") + "\n").collect();
    Ok(json!({"prompt": prompt.iter().map(|&t| word(l, t)).collect::<Vec<_>>(), "lines": lines, "text": text}))
}

/// `qlm block score CKPT FILE --tokens OUT`: each sentence with END appended, scored in Fast mode;
/// the per-token costs in bits at full precision.
pub fn score(l: &Loaded, sentences: &[String]) -> Result<Json, String> {
    if sentences.len() > MAX_SENTENCES {
        return Err(format!("at most {MAX_SENTENCES} sentences"));
    }
    let (mut total, mut costs) = (0.0f64, Vec::new());
    let mut n_sent = 0;
    for line in sentences.iter().filter(|s| !s.trim().is_empty()) {
        let mut seq = ids(l, line)?;
        seq.push(l.m.end());
        let lp = l.m.execute(&seq, &Policy::Threshold, Mode::Fast).logp;
        let bits: Vec<f64> = lp.iter().map(|x| -x / std::f64::consts::LN_2).collect();
        total += bits.iter().sum::<f64>();
        costs.push(bits);
        n_sent += 1;
    }
    let n: usize = costs.iter().map(Vec::len).sum();
    if n_sent == 0 {
        return Err("no sentences".into());
    }
    let text = format!("{n_sent} sentences, {n} tokens (END included): {:.6} bits per token\n", total / n as f64);
    Ok(json!({"bits": costs, "text": text}))
}

/// A distance band as the distances it covers: bands [1, 3, 7] are "1", "2-3", "4-7", "8+".
fn band_name(l: &Loaded, b: usize) -> String {
    let e = l.m.address.bands;
    if b == 3 {
        return format!("{}+", e[2] + 1);
    }
    let lo = if b == 0 { 1 } else { e[b - 1] + 1 };
    if lo == e[b] {
        format!("{lo}")
    } else {
        format!("{lo}-{}", e[b])
    }
}

/// `qlm block explain CKPT PREFIX --top K`: every stage of one next-word prediction, from
/// [`Model::explain`]. The prediction without the read is the engine's recomputation
/// (`logits_without_read`: the state rebuilt with r = 0 and decoded again).
pub fn explain(l: &Loaded, text: &str, k: usize) -> Result<Json, String> {
    if k == 0 || k > MAX_TOP {
        return Err(format!("top must be between 1 and {MAX_TOP}"));
    }
    let prefix = ids(l, text)?;
    let m = &l.m;
    let e = m.explain(&prefix)?;
    let w = |x: usize| word(l, x);
    let weighting = m.attention.to_json()["weighting"].as_str().unwrap_or("weighting").to_string();
    let near = e.nearest_to_read(m, 6);
    let read_length = e.read.iter().map(|a| a * a).sum::<f64>().sqrt();
    let (p, p0) = (e.probs(), e.probs_without_read());
    let top = qlm_block::explain::top(&p, k);
    let top0 = qlm_block::explain::top(&p0, k);

    // the command's printout, line for line
    let mut o = String::new();
    let _ = writeln!(o, "prefix   {}", prefix.iter().map(|&x| w(x)).collect::<Vec<_>>().join(" "));
    let _ = writeln!(o, "query    {} (the current word), predicting word {}", w(e.query), e.t + 1);
    if !m.arm.attention {
        let _ = writeln!(o, "\nwhere to look   this checkpoint has no attention");
    } else if e.candidates.is_empty() {
        let _ = writeln!(o, "\nwhere to look   no earlier word to read yet");
    } else {
        let _ = writeln!(o, "\nwhere to look   score = content + distance + by-query; weight = the engine's {weighting}");
        let _ = writeln!(
            o,
            "  {:>3}  {:<12} {:>4} {:>5}  {:>8} {:>9} {:>9} {:>8}  {:>7}",
            "pos", "word", "dist", "band", "content", "distance", "by-query", "score", "weight"
        );
        for c in &e.candidates {
            let _ = writeln!(
                o,
                "  {:>3}  {:<12} {:>4} {:>5}  {:>+8.3} {:>+9.3} {:>+9.3} {:>+8.3}  {:>6.1}% {}",
                c.node + 1,
                w(c.token),
                c.dist,
                band_name(l, c.band),
                c.content,
                c.distance,
                c.by_query,
                c.score,
                100.0 * c.weight,
                "#".repeat((c.weight * 40.0).round() as usize)
            );
        }
        let _ = writeln!(
            o,
            "  {} candidates; effective reads {:.2} (entropy {:.2} bits)",
            e.candidates.len(),
            e.effective_reads,
            e.entropy_bits
        );
    }
    if !near.is_empty() {
        let _ = writeln!(o, "\nwhat it reads   the weighted blend of those words' vectors (length {read_length:.3})");
        let _ = writeln!(
            o,
            "  closest words to the blend (cosine): {}",
            near.iter().map(|&(x, c)| format!("{} {c:.2}", w(x))).collect::<Vec<_>>().join(", ")
        );
    }
    let _ = writeln!(o, "\nnext word       logit = current word + read + bias");
    let _ = writeln!(o, "  {:<12} {:>7}  {:>8} {:>8} {:>8}  {:>12}", "word", "p", "current", "read", "bias", "without read");
    let mut rows = Vec::new();
    for &c in &top {
        let [zc, zr, zb] = e.contributions(m, c);
        let _ = writeln!(
            o,
            "  {:<12} {:>6.2}%  {:>+8.3} {:>+8.3} {:>+8.3}  {:>11.2}%",
            w(c),
            100.0 * p[c],
            zc,
            zr,
            zb,
            100.0 * p0[c]
        );
        rows.push(json!({"word": w(c), "p": p[c], "current": zc, "read": zr, "bias": zb, "logit": e.logits[c],
                         "p_without_read": p0[c], "logit_without_read": e.logits_without_read[c]}));
    }
    let _ = writeln!(
        o,
        "  with the read removed (state recomputed with r = 0): {}",
        top0.iter().map(|&c| format!("{} {:.2}%", w(c), 100.0 * p0[c])).collect::<Vec<_>>().join(", ")
    );

    Ok(json!({
        "checkpoint": l.ck.id,
        "prefix": prefix.iter().map(|&x| w(x)).collect::<Vec<_>>(),
        "query": w(e.query), "t": e.t, "attention": m.arm.attention, "weighting": weighting,
        "candidates": e.candidates.iter().map(|c| json!({"pos": c.node + 1, "word": w(c.token), "dist": c.dist,
            "band": band_name(l, c.band), "content": c.content, "distance": c.distance, "by_query": c.by_query,
            "score": c.score, "weight": c.weight})).collect::<Vec<_>>(),
        "effective_reads": e.effective_reads, "entropy_bits": e.entropy_bits,
        "read_length": read_length,
        "nearest": near.iter().map(|&(x, c)| json!({"word": w(x), "cos": c})).collect::<Vec<_>>(),
        "top": rows,
        "without_read": top0.iter().map(|&c| json!({"word": w(c), "p": p0[c], "p_with_read": p[c]})).collect::<Vec<_>>(),
        "text": o,
    }))
}

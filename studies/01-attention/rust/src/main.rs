//! FIND is not READ, as one program the browser runs (wasm32-wasip1): a JSON request on stdin,
//! a JSON answer on stdout.
//!
//! - `toy`: attention by hand. Scores are keys · query, the weights their softmax, the read the
//!   weighted sum of the values. The arithmetic of the video's `attention.py`.
//! - `lily`: the sentence toy. Every word's value is itself; its key is either itself or the word
//!   before it. Searching for the last word shows which key finds what.
//! - `qlm`: Q-LM's working graph, the real engine (`qlm-graph` at release `trace-golden-v1`), with
//!   WG-001's learned (w, w) lift table, under value type `w` or `succ`. Every pass at every
//!   position runs as in scoring, and each pass's trace is returned.
//! - `explain`, `generate`, `score`, `inspect`: Q-LM's learned-attention block (`qlm-block`),
//!   from the checkpoint directory given as the program's first argument (`learned.rs`). Each
//!   answers as `qlm block explain | generate | score` does, and carries the command's printout.
mod learned;

use indexmap::IndexMap;
use qlm_graph::{Graph, LiftTable, Op, Predict, ValueKind};
use serde::Deserialize;
use serde_json::{json, Value as Json};
use std::io::Read;

/// The exported model: the vocabulary, classes, unigram and lift table the golden trace used.
const MODEL: &str = include_str!("../../data/qlm-model.json");
/// Inputs are bounded so a request cannot make the page compute for long.
const MAX_WORDS: usize = 64;
const MAX_ITEMS: usize = 64;

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "lowercase")]
enum Request {
    Toy { q: Vec<f64>, keys: Vec<Vec<f64>>, values: Vec<Vec<f64>>, #[serde(default = "one")] scale: f64 },
    Lily { text: String, key: String },
    Qlm { text: String, value: String },
    Explain { text: String, #[serde(default = "five")] top: usize },
    Generate { #[serde(default)] prompt: String, #[serde(default = "seed")] seed: u64, #[serde(default = "five")] samples: usize,
               #[serde(default = "forty")] max: usize },
    Score { sentences: Vec<String> },
    Inspect {},
}

// The `qlm block` command's defaults.
fn five() -> usize {
    5
}
fn seed() -> u64 {
    42
}
fn forty() -> usize {
    40
}

fn one() -> f64 {
    1.0
}

/// The softmax, after subtracting the largest score (which leaves it unchanged).
fn softmax(x: &[f64]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// attention(q, K, V): scores = K q, weights = softmax(scores), read = weights V.
fn attention(q: &[f64], keys: &[Vec<f64>], values: &[Vec<f64>], scale: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let scores: Vec<f64> = keys.iter().map(|k| scale * dot(k, q)).collect();
    let weights = softmax(&scores);
    let width = values.first().map_or(0, Vec::len);
    let read = (0..width).map(|d| weights.iter().zip(values).map(|(w, v)| w * v[d]).sum()).collect();
    (scores, weights, read)
}

fn argmax(x: &[f64]) -> usize {
    x.iter().enumerate().fold(0, |b, (i, v)| if *v > x[b] { i } else { b })
}

fn toy(q: Vec<f64>, keys: Vec<Vec<f64>>, values: Vec<Vec<f64>>, scale: f64) -> Result<Json, String> {
    if q.is_empty() || keys.is_empty() {
        return Err("give a query and at least one key".into());
    }
    if keys.len() > MAX_ITEMS || q.len() > MAX_ITEMS {
        return Err(format!("at most {MAX_ITEMS} keys of at most {MAX_ITEMS} numbers"));
    }
    if keys.len() != values.len() || keys.iter().any(|k| k.len() != q.len()) {
        return Err("every key must be as long as the query, and there must be one value per key".into());
    }
    let width = values[0].len();
    if width == 0 || width > MAX_ITEMS || values.iter().any(|v| v.len() != width) {
        return Err("every value must have the same, non-zero length".into());
    }
    let finite = |x: &f64| x.is_finite();
    if !scale.is_finite() || !q.iter().all(finite) || !keys.iter().flatten().all(finite) || !values.iter().flatten().all(finite) {
        return Err("every number must be finite".into());
    }
    let (scores, weights, read) = attention(&q, &keys, &values, scale);
    Ok(json!({"scores": scores, "weights": weights, "read": read, "found": argmax(&weights), "read_index": argmax(&read)}))
}

fn lily(text: &str, key: &str) -> Result<Json, String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 2 || words.len() > MAX_WORDS {
        return Err(format!("give between 2 and {MAX_WORDS} words"));
    }
    let mut vocab: Vec<&str> = words.clone();
    vocab.sort();
    vocab.dedup();
    let vec = |w: &str| {
        let mut v = vec![0.0; vocab.len()];
        v[vocab.binary_search(&w).expect("in vocab")] = 2.0;
        v
    };
    let (past, now) = (&words[..words.len() - 1], words[words.len() - 1]);
    let values: Vec<Vec<f64>> = past.iter().map(|w| vec(w)).collect();
    let keys: Vec<Vec<f64>> = match key {
        "self" => values.clone(),
        "previous" => (0..past.len()).map(|i| if i == 0 { vec![0.0; vocab.len()] } else { vec(past[i - 1]) }).collect(),
        other => return Err(format!("key must be \"self\" or \"previous\", not {other:?}")),
    };
    let (scores, weights, read) = attention(&vec(now), &keys, &values, 1.0);
    let found = argmax(&weights);
    Ok(json!({"past": past, "query": now, "key_of": keys.iter().enumerate().map(|(i, _)| match key {
                 "self" => past[i].to_string(), _ => if i == 0 { "".into() } else { past[i - 1].to_string() } }).collect::<Vec<_>>(),
              "scores": scores, "weights": weights, "found": found, "found_word": past[found],
              "reads": vocab[argmax(&read)]}))
}

struct Model {
    vocab: Vec<String>,
    index: IndexMap<String, i64>,
    classes: Vec<i64>,
    p_uni: Vec<f64>,
    end: i64,
    lift: LiftTable,
}

fn model() -> Model {
    let m: Json = serde_json::from_str(MODEL).expect("the embedded model is valid JSON");
    let vocab: Vec<String> = m["vocab"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let index = vocab.iter().enumerate().filter(|(_, w)| !w.is_empty()).map(|(i, w)| (w.clone(), i as i64)).collect();
    let classes = m["classes"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let p_uni = m["p_uni"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let mut lift = LiftTable::default();
    for e in m["lift"].as_array().unwrap() {
        let e = e.as_array().unwrap();
        lift.map.insert((e[0].as_i64().unwrap(), e[1].as_i64().unwrap()), e[2].as_f64().unwrap());
    }
    Model { vocab, index, classes, p_uni, end: m["end"].as_i64().unwrap(), lift }
}

fn qlm(text: &str, value: &str) -> Result<Json, String> {
    let m = model();
    let v = match value {
        "w" => ValueKind::Word,
        "succ" => ValueKind::Successor,
        other => return Err(format!("value must be \"w\" or \"succ\", not {other:?}")),
    };
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    if words.is_empty() || words.len() > MAX_WORDS {
        return Err(format!("give between 1 and {MAX_WORDS} words"));
    }
    let mut toks = Vec::new();
    for &w in &words {
        toks.push(*m.index.get(w).ok_or_else(|| format!("{w:?} is not in the model's vocabulary"))?);
        if matches!(w, "." | "!" | "?") {
            toks.push(m.end); // the model reads a sentence end after sentence-final punctuation
        }
    }
    let word = |t: i64| m.vocab.get(t as usize).cloned().unwrap_or_default();
    let mut out = json!({"tokens": toks.iter().map(|&t| word(t)).collect::<Vec<_>>(), "value": value});
    for (name, predict) in [("identity", Predict::Identity), ("final", Predict::Final)] {
        let mut g = Graph::new(&[Op::new("w", "w", v)], vec![m.lift.clone()], m.classes.clone(), m.end, false, predict);
        g.tracing = true;
        for (t, &tok) in toks.iter().enumerate() {
            if t >= 1 {
                g.run(); // every pass at every position, as in scoring
            }
            g.add(tok);
        }
        let earlier = g.take_trace();
        let dist = g.dist(&m.p_uni);
        let last = g.take_trace();
        let mut top: Vec<(i64, f64)> = dist.explicit.iter().map(|(&y, &p)| (y, p)).collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        out[name] = json!({"top": top.iter().take(5).map(|&(y, p)| json!({"token": word(y), "p": p})).collect::<Vec<_>>(), "rest": dist.rest});
        if name == "identity" {
            let pass = |p: &qlm_graph::PassTrace| json!({
                "node": p.node,
                "matches": p.matches.iter().map(|&(n, s)| json!({"node": n, "token": word(toks[n]),
                    "score": s, "lift": m.lift.get(toks[p.node], toks[n])})).collect::<Vec<_>>(),
                "total": p.total, "strength": p.strength,
                "read": p.read.iter().map(|&(n, x, w)| json!({"from": n, "value": word(x), "weight": w})).collect::<Vec<_>>(),
                "written": p.written.iter().map(|&(x, w)| json!({"value": word(x), "weight": w})).collect::<Vec<_>>()});
            out["passes"] = json!(earlier.iter().chain(&last).map(pass).collect::<Vec<_>>());
            out["final_pass"] = last.first().map(pass).unwrap_or(Json::Null);
        }
    }
    Ok(out)
}

fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).expect("stdin");
    let answer = serde_json::from_str::<Request>(&input)
        .map_err(|e| format!("bad request: {e}"))
        .and_then(|r| match r {
            Request::Toy { q, keys, values, scale } => toy(q, keys, values, scale),
            Request::Lily { text, key } => lily(&text, &key),
            Request::Qlm { text, value } => qlm(&text, &value),
            block => {
                let dir = std::env::args().nth(1).ok_or("this request needs the checkpoint directory as the first argument")?;
                let l = learned::load(&dir)?;
                match block {
                    Request::Explain { text, top } => learned::explain(&l, &text, top),
                    Request::Generate { prompt, seed, samples, max } => learned::generate(&l, &prompt, seed, samples, max),
                    Request::Score { sentences } => learned::score(&l, &sentences),
                    _ => learned::inspect(&l),
                }
            }
        });
    match answer {
        Ok(j) => println!("{j}"),
        Err(e) => {
            println!("{}", json!({"error": e}));
            std::process::exit(1);
        }
    }
}

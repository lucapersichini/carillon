//! The Rust Nemotron-H model against the outputs of the model's own code on a TINY RANDOM checkpoint (`docs/benchmarks/nemotron-tiny-reference.py`, float32 on a CPU): the stream after the embeddings, after every
//! block and after the final norm, the experts every MoE layer chose, the logits and a greedy continuation. The model is also run in other cuts of the same sequence, which must give the same bits.
use mesh_engine::nemotron::{NemotronModel, Trace};
use mesh_model::nemotron::{SafetensorsDir, load_nemotron};
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/nemotron-tiny")
}

fn model() -> NemotronModel {
    let (cfg, weights) = load_nemotron(&fixture()).expect("the tiny checkpoint loads");
    NemotronModel::new(cfg, weights).expect("the tiny model is built")
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0_f32, |m, (x, y)| m.max((x - y).abs()))
}

fn reference() -> SafetensorsDir {
    SafetensorsDir::open_file(&fixture().join("reference.safetensors")).unwrap()
}

#[test]
fn the_rust_model_gives_what_the_models_own_code_gives() {
    let reference = reference();
    let ids: Vec<u32> = reference
        .i32s("ids")
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect();
    let mut m = model();
    let (h, vocab) = (m.config().hidden, m.config().vocab);
    let rows = ids.len();
    let mut trace = Trace::default();
    let logits = m.forward(&ids, Some(&mut trace)).unwrap();
    assert_eq!(m.positions(), rows);

    assert!(
        worst(&trace.embeddings, &reference.f32s("emb", rows * h).unwrap()) == 0.0,
        "embeddings"
    );
    let mut report = Vec::new();
    for (i, block) in trace.blocks.iter().enumerate() {
        let want = reference.f32s(&format!("h.{i}"), rows * h).unwrap();
        let gap = worst(block, &want);
        report.push(format!("h.{i} {gap:.2e}"));
        assert!(
            gap < 2e-3,
            "block {i}: the stream differs from the model's by {gap}; {report:?}"
        );
    }
    let final_gap = worst(
        &trace.final_norm,
        &reference.f32s("final", rows * h).unwrap(),
    );
    let logit_gap = worst(&logits, &reference.f32s("logits", rows * vocab).unwrap());
    println!("{report:?} final {final_gap:.2e} logits {logit_gap:.2e}");
    assert!(final_gap < 2e-3, "final norm {final_gap}");
    assert!(logit_gap < 2e-3, "logits {logit_gap}");

    // the router chose the same experts (as sets: the model's own order of equal choices is not defined)
    let k = m.config().top_k;
    assert_eq!(trace.routes.len(), 3);
    for (layer, chosen) in &trace.routes {
        let want = reference.i32s(&format!("route.{layer}")).unwrap();
        assert_eq!(chosen.len(), want.len());
        for r in 0..rows {
            let mut a: Vec<i32> = chosen[r * k..(r + 1) * k]
                .iter()
                .map(|&e| e as i32)
                .collect();
            let mut b = want[r * k..(r + 1) * k].to_vec();
            a.sort();
            b.sort();
            assert_eq!(a, b, "layer {layer} row {r}");
        }
    }

    // the tokens that follow: the same greedy continuation
    let greedy = reference.i32s("greedy").unwrap();
    let got = m.generate_greedy(&ids, greedy.len()).unwrap();
    assert_eq!(got.iter().map(|&t| t as i32).collect::<Vec<_>>(), greedy);
}

#[test]
fn a_sequence_cut_anywhere_gives_the_same_bits() {
    let reference = reference();
    let ids: Vec<u32> = reference
        .i32s("ids")
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect();
    let mut whole = model();
    let all = whole.forward(&ids, None).unwrap();
    let vocab = whole.config().vocab;
    for cut in [1_usize, 7, 16, 39] {
        let mut m = model();
        let mut got = m.forward(&ids[..cut], None).unwrap();
        got.extend(m.forward(&ids[cut..], None).unwrap());
        assert!(
            got.iter()
                .zip(&all)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "cut at {cut}"
        );
    }
    // one token at a time, and the last row alone after the rest
    let mut m = model();
    let mut one_by_one = Vec::new();
    for id in &ids {
        one_by_one.extend(m.forward(&[*id], None).unwrap());
    }
    assert!(
        one_by_one
            .iter()
            .zip(&all)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let mut m = model();
    m.forward(&ids[..ids.len() - 1], None).unwrap();
    let last = m.next_token_logits(&ids[ids.len() - 1..]).unwrap();
    assert!(
        last.iter()
            .zip(&all[all.len() - vocab..])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    // a reset starts the sequence over
    m.reset();
    assert_eq!(m.positions(), 0);
    let again = m.forward(&ids, None).unwrap();
    assert!(
        again
            .iter()
            .zip(&all)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn the_model_built_layer_by_layer_threads_and_the_integer_stack_behave() {
    use mesh_engine::hybrid_owner::IntParts;
    use mesh_model::nemotron::load_nemotron_model;
    let reference = reference();
    let ids: Vec<u32> = reference
        .i32s("ids")
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect();
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let want = model().forward(&ids, None).unwrap();

    // built layer by layer from the directory, as the real checkpoint is loaded: the same model
    let mut layers_read = 0;
    let (_, mut streamed) = load_nemotron_model(&fixture(), |_| layers_read += 1).unwrap();
    assert_eq!(layers_read, streamed.config().pattern.len());
    assert!(same(&want, &streamed.forward(&ids, None).unwrap()));

    // the bits do not depend on the threads
    for threads in [2, 3, 4] {
        let mut m = model();
        m.set_threads(threads);
        assert!(
            same(&want, &m.forward(&ids, None).unwrap()),
            "{threads} threads"
        );
    }

    // the integer stack: a part at a time, the same result as all at once, the same bits at any thread count,
    // an approximation of the BF16 model (not its bits), and converting a part again changes nothing
    let (vocab, rows) = (streamed.config().vocab, ids.len());
    let mut stepwise = model();
    for mask in [1, 5, 13] {
        stepwise = stepwise
            .with_integer_stack(IntParts::from_mask(mask).with_attention_bits(6))
            .unwrap();
    }
    stepwise = stepwise.with_integer_stack(IntParts::BASE).unwrap();
    assert_eq!(stepwise.integer_parts(), IntParts::BASE);
    stepwise = stepwise.with_integer_stack(IntParts::BASE).unwrap();
    let a = stepwise.forward(&ids, None).unwrap();
    let mut at_once = model().with_integer_stack(IntParts::BASE).unwrap();
    at_once.set_threads(3);
    assert!(same(&a, &at_once.forward(&ids, None).unwrap()));
    assert!(!same(&a, &want));
    // close to the BF16 model: the root mean square of the logits' difference against that of the logits (a random tiny model can flip an expert choice, which moves single logits a lot; the worst one is no measure)
    let (mut diff, mut size) = (0_f64, 0_f64);
    for (x, y) in a.iter().zip(&want) {
        diff += f64::from(x - y).powi(2);
        size += f64::from(*y).powi(2);
    }
    let ratio = (diff / size).sqrt();
    assert!(
        ratio < 0.5,
        "the integer stack moved the logits by {ratio} of their size (root mean square)"
    );
    assert_eq!(a.len(), rows * vocab);
}

#[test]
fn the_attention_at_more_bits_is_closer_to_the_bf16_model() {
    use mesh_engine::hybrid_owner::IntParts;
    let reference = reference();
    let ids: Vec<u32> = reference
        .i32s("ids")
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect();
    let want = model().forward(&ids, None).unwrap();
    let error = |bits: u8| -> f64 {
        let mut m = model()
            .with_integer_stack(IntParts::from_mask(8).with_attention_bits(bits))
            .unwrap();
        assert_eq!(m.integer_parts().attention_bits, bits);
        assert!(m.integer_parts().attention && !m.integer_parts().routed);
        let got = m.forward(&ids, None).unwrap();
        want.iter()
            .zip(&got)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
    };
    let (four, six, seven) = (error(4), error(6), error(7));
    assert!(
        four > 0. && six < four && seven < six,
        "{four} {six} {seven}"
    );
    // a width outside 4 to 7 is refused
    assert!(
        model()
            .with_integer_stack(IntParts::from_mask(8).with_attention_bits(3))
            .is_err()
    );
}

/// The config of Nemotron 3.5 Lightning names the layers in a list (`layers_block_type`) instead of the Nano's string, with the same trunk: the reader gives the Nano's pattern for it, and refuses a latent mixture of experts.
#[test]
fn the_config_of_lightning_gives_the_nano_pattern() {
    use mesh_model::nemotron::nemotron_config;
    let pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
    let names: Vec<&str> = pattern
        .chars()
        .map(|c| match c {
            'M' => "mamba",
            'E' => "moe",
            _ => "attention",
        })
        .collect();
    let mut config = serde_json::json!({
        "mamba_hidden_act": "silu", "mlp_hidden_act": "relu2", "attention_bias": false, "mlp_bias": false, "mamba_proj_bias": false, "use_bias": false,
        "tie_word_embeddings": false, "n_group": 1, "topk_group": 1, "layer_norm_epsilon": 1e-5, "use_conv_bias": true, "num_hidden_layers": 52,
        "hidden_size": 2688, "vocab_size": 131072, "mamba_num_heads": 64, "mamba_head_dim": 64, "ssm_state_size": 128, "n_groups": 8, "conv_kernel": 4,
        "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6, "moe_intermediate_size": 1856,
        "moe_shared_expert_intermediate_size": 3712, "routed_scaling_factor": 2.5, "norm_topk_prob": true, "moe_latent_size": null,
        "layers_block_type": names,
    });
    let cfg = nemotron_config(&config).expect("the Lightning config is read");
    assert_eq!(cfg.pattern, pattern);
    assert_eq!((cfg.hidden, cfg.experts, cfg.top_k), (2688, 128, 6));
    config["moe_latent_size"] = serde_json::json!(1024);
    assert!(
        nemotron_config(&config).is_err(),
        "a latent mixture of experts is refused"
    );
    config["moe_latent_size"] = serde_json::Value::Null;
    config["layers_block_type"][3] = serde_json::json!("lstm");
    assert!(
        nemotron_config(&config).is_err(),
        "an unknown block is refused"
    );
}

// ---- the draft layer (Nemotron 3.5 Lightning's MTP), on random weights of the tiny model's sizes: its cache and its rows behave as a layer of the trunk does

fn noise(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

fn bf16s(values: Vec<f32>) -> Vec<u16> {
    values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
}

fn random_mtp(
    cfg: &mesh_engine::nemotron::NemotronConfig,
    seed: u64,
) -> mesh_engine::nemotron::MtpWeights {
    use mesh_engine::nemotron::{AttentionWeights, ExpertWeights, MoeWeights, MtpWeights};
    let h = cfg.hidden;
    let (q, kv) = (
        cfg.attention_heads * cfg.attention_head_dim,
        cfg.kv_heads * cfg.attention_head_dim,
    );
    let ones = |n: usize, s: u64| {
        noise(n, s, 0.2)
            .iter()
            .map(|v| v + 1.)
            .collect::<Vec<f32>>()
    };
    let expert = |width: usize, s: u64| ExpertWeights {
        up: bf16s(noise(width * h, s, 0.3)),
        down: bf16s(noise(h * width, s + 1, 0.3)),
    };
    MtpWeights {
        eh_proj: bf16s(noise(h * 2 * h, seed, 0.2)),
        enorm: ones(h, seed + 1),
        hnorm: ones(h, seed + 2),
        attention: AttentionWeights {
            norm: ones(h, seed + 3),
            wq: bf16s(noise(q * h, seed + 4, 0.3)),
            wk: bf16s(noise(kv * h, seed + 5, 0.3)),
            wv: bf16s(noise(kv * h, seed + 6, 0.3)),
            wo: bf16s(noise(h * q, seed + 7, 0.3)),
        },
        moe: MoeWeights {
            norm: ones(h, seed + 8),
            router: noise(cfg.experts * h, seed + 9, 0.5),
            router_bias: noise(cfg.experts, seed + 10, 0.1),
            experts: (0..cfg.experts)
                .map(|e| expert(cfg.moe_width, seed + 20 + 2 * e as u64))
                .collect(),
            shared: expert(cfg.shared_width, seed + 11),
        },
        final_norm: ones(h, seed + 12),
    }
}

fn model_with_mtp() -> (NemotronModel, mesh_engine::nemotron::NemotronConfig) {
    let (cfg, weights) = load_nemotron(&fixture()).expect("the tiny checkpoint loads");
    let mut m = NemotronModel::new(cfg.clone(), weights).expect("the tiny model is built");
    m.set_mtp(random_mtp(&cfg, 7))
        .expect("the draft layer is set");
    (m, cfg)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The rows of a batch give the bits of the rows one at a time (the layer's cache is a sequence), and the trunk's `forward_with_hidden` gives the logits `forward` gives.
#[test]
fn a_batch_of_draft_rows_gives_the_rows_one_at_a_time() {
    let (mut batch, cfg) = model_with_mtp();
    let h = cfg.hidden;
    let tokens: Vec<u32> = vec![3, 17, 5, 90, 41];
    let hidden = noise(tokens.len() * h, 5, 1.0);
    let (logits, out) = batch.mtp_rows(&tokens, &hidden, true).unwrap();
    assert_eq!(batch.mtp_positions(), 5);
    let (mut single, _) = model_with_mtp();
    let (mut want_logits, mut want_out) = (Vec::new(), Vec::new());
    for r in 0..tokens.len() {
        let (l, o) = single
            .mtp_rows(&tokens[r..r + 1], &hidden[r * h..(r + 1) * h], true)
            .unwrap();
        want_logits.extend(l);
        want_out.extend(o);
    }
    assert!(
        same_bits(&logits, &want_logits) && same_bits(&out, &want_out),
        "a batch against one row at a time"
    );
    // the trunk side
    let ids: Vec<u32> = vec![1, 2, 3, 4];
    let (mut a, mut b) = (model(), model());
    let (with_hidden, hid) = a.forward_with_hidden(&ids).unwrap();
    assert!(same_bits(&with_hidden, &b.forward(&ids, None).unwrap()));
    assert_eq!(hid.len(), ids.len() * h);
}

/// Rows that are not kept leave the cache as it was (a chain of drafts that is not verified), and `mtp_truncate` takes it back: the next row is the same as on a layer that never saw those rows.
#[test]
fn draft_rows_that_are_not_kept_leave_the_cache_as_it_was() {
    let (mut a, cfg) = model_with_mtp();
    let h = cfg.hidden;
    let hidden = noise(8 * h, 9, 1.0);
    let tokens: Vec<u32> = vec![7, 8, 9, 10, 11, 12, 13, 14];
    a.mtp_rows(&tokens[..3], &hidden[..3 * h], true).unwrap();
    // two rows tried and dropped
    let (tried, _) = a
        .mtp_rows(&tokens[3..5], &hidden[3 * h..5 * h], false)
        .unwrap();
    assert_eq!(a.mtp_positions(), 3);
    // a layer that never saw them gives the same next row, and the same as the dropped rows gave when they were tried
    let (mut b, _) = model_with_mtp();
    b.mtp_rows(&tokens[..3], &hidden[..3 * h], true).unwrap();
    let (next_a, _) = a
        .mtp_rows(&tokens[5..6], &hidden[5 * h..6 * h], true)
        .unwrap();
    let (next_b, _) = b
        .mtp_rows(&tokens[5..6], &hidden[5 * h..6 * h], true)
        .unwrap();
    assert!(same_bits(&next_a, &next_b));
    let (mut c, _) = model_with_mtp();
    c.mtp_rows(&tokens[..3], &hidden[..3 * h], true).unwrap();
    let (again, _) = c
        .mtp_rows(&tokens[3..5], &hidden[3 * h..5 * h], true)
        .unwrap();
    assert!(
        same_bits(&tried, &again),
        "dropped rows give what kept rows give"
    );
    // truncate and reset
    c.mtp_truncate(3);
    assert_eq!(c.mtp_positions(), 3);
    c.reset();
    assert_eq!(c.mtp_positions(), 0);
}

/// A model without a draft layer refuses, and so does a draft layer's input of the wrong shape or a token outside the vocabulary.
#[test]
fn the_draft_layer_checks_its_inputs() {
    let mut plain = model();
    let h = plain.config().hidden;
    assert!(!plain.has_mtp());
    assert!(plain.mtp_rows(&[1], &vec![0.; h], true).is_err());
    let (mut m, cfg) = model_with_mtp();
    assert!(m.has_mtp());
    assert!(
        m.mtp_rows(&[1, 2], &vec![0.; h], true).is_err(),
        "two tokens, one hidden row"
    );
    assert!(
        m.mtp_rows(&[cfg.vocab as u32], &vec![0.; h], true).is_err(),
        "a token outside the vocabulary"
    );
    assert!(m.mtp_rows(&[], &[], true).is_err());
    let mut bad = random_mtp(&cfg, 1);
    bad.eh_proj.pop();
    assert!(
        plain.set_mtp(bad).is_err(),
        "a draft layer of the wrong size"
    );
}

/// Two layers run on the same input (`set_parallel_pairs`, PERF-231): no pair is the model as it is; the first layer of a pair writes what it writes in the model, the second reads the same stream and its output is added
/// on top, so the stream after the pair is the model's approximated, not equal; pairs outside the model or overlapping are refused.
#[test]
fn a_parallel_pair_runs_the_second_layer_on_the_first_ones_input() {
    let ids: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 30).collect();
    let mut plain = model();
    let mut plain_trace = Trace::default();
    let want = plain.forward(&ids, Some(&mut plain_trace)).unwrap();

    let mut none = model();
    none.set_parallel_pairs(&[]).unwrap();
    assert!(
        worst(&none.forward(&ids, None).unwrap(), &want) == 0.0,
        "no pair: the model as it is"
    );

    // pair (2, 3) of the pattern MEM*EMEM: a Mamba-2 layer and an attention layer on the same input
    let mut pair = model();
    pair.set_parallel_pairs(&[2]).unwrap();
    let mut trace = Trace::default();
    let got = pair.forward(&ids, Some(&mut trace)).unwrap();
    assert_eq!(
        trace.blocks.len(),
        plain_trace.blocks.len(),
        "one block of the trace for every layer"
    );
    for i in 0..=2 {
        assert!(
            worst(&trace.blocks[i], &plain_trace.blocks[i]) == 0.0,
            "layer {i} and what comes before it are the model's own"
        );
    }
    let (h, rows) = (pair.config().hidden, ids.len());
    // the pair's first layer's output is the model's (block 2 above); the second layer reads block 1 (what the first read), so block 3 is not the model's but is close to it
    let gap = worst(&trace.blocks[3], &plain_trace.blocks[3]);
    assert!(
        gap > 0.0 && gap.is_finite(),
        "the second layer of the pair reads another stream, the result moves: {gap}"
    );
    assert!(trace.blocks[3].len() == rows * h);
    assert!(got.iter().all(|x| x.is_finite()), "the logits are finite");
    assert!(worst(&got, &want) > 0.0, "an approximation, not the model");

    let mut bad = model();
    assert!(
        bad.set_parallel_pairs(&[7]).is_err(),
        "the last layer has no next layer"
    );
    assert!(bad.set_parallel_pairs(&[2, 3]).is_err(), "pairs overlap");
    assert!(
        bad.set_parallel_pairs(&[2, 2]).is_err(),
        "the same pair twice"
    );
    assert!(
        bad.set_parallel_pairs(&[0, 2, 4]).is_ok(),
        "pairs side by side are fine"
    );
}

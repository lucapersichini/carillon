//! A node's share of the real model as one FILE (a "bundle"): the sixteenth of every layer the node keeps, already cut, in BF16, so that a node of a ring starts from its own 4 GB file instead of reading the checkpoint's 63 GB and
//! throwing 15/16 of it away (the first cloud run spent 208 s of every node on that read and 6 minutes more on copying the checkpoint to each disk).
//!
//! `BundleWriters` writes the bundles of ALL the nodes of a ring in one pass over the checkpoint, a layer at a time (the raw layer is dropped after it has been cut and written: a MoE layer's 2.6 GB is never held), and
//! `read_bundle` builds a `RingNode` from one. Both go through the same functions that build a node from the checkpoint's layers (`mamba_layer`, `attention_layer`, `MoeLayerBuilder`), so a node read from its bundle is the
//! node the checkpoint makes, bit for bit (tested). The integer stack is NOT in the bundle: it is put on the loaded share (`RingNode::with_integer_stack`, 7 to 8 s), so that one bundle serves the BF16 and the integer runs.
//!
//! Layout, little endian: the magic `MNRB0001`; the ring's size and this node's index (u64); the model's sizes (u64s, `routed_scale` as f32, the pattern as a length and bytes); the final norm (f32s), this node's rows of the head
//! and the whole embedding table (u16s); then one record a layer: its letter, and the vectors of the layer, each as a u64 length and the values; then the end mark. A vector is at most 2^31 values.
use super::*;
use std::io::{Read, Write};

const MAGIC: &[u8; 8] = b"MNRB0001";
const END: u64 = 0x454E_4442_554E_444C;
/// After the layers and before the end mark, a bundle of a checkpoint with a draft layer (Lightning's MTP) holds this mark and the node's share of the draft layer; a bundle without it (the Nano's) ends at once, as before.
const MTP_MARK: u64 = 0x4D54_5053_4841_5245;
const MAX_VALUES: u64 = 1 << 31;

fn io_error(_: std::io::Error) -> EngineError {
    EngineError::InvalidConfig("a share bundle could not be written or read")
}

fn put_u64<W: Write>(w: &mut W, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes()).map_err(io_error)
}

fn put_u16s<W: Write>(w: &mut W, v: &[u16]) -> Result<()> {
    put_u64(w, v.len() as u64)?;
    let mut bytes = Vec::with_capacity(1 << 17);
    for chunk in v.chunks(1 << 16) {
        bytes.clear();
        for x in chunk {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&bytes).map_err(io_error)?;
    }
    Ok(())
}

fn put_f32s<W: Write>(w: &mut W, v: &[f32]) -> Result<()> {
    put_u64(w, v.len() as u64)?;
    let mut bytes = Vec::with_capacity(1 << 18);
    for chunk in v.chunks(1 << 16) {
        bytes.clear();
        for x in chunk {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&bytes).map_err(io_error)?;
    }
    Ok(())
}

fn get_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b).map_err(io_error)?;
    Ok(u64::from_le_bytes(b))
}

fn get_len<R: Read>(r: &mut R) -> Result<usize> {
    let n = get_u64(r)?;
    if n > MAX_VALUES {
        return Err(EngineError::InvalidConfig(
            "a vector of a share bundle is too long",
        ));
    }
    Ok(n as usize)
}

fn get_u16s<R: Read>(r: &mut R) -> Result<Vec<u16>> {
    let n = get_len(r)?;
    let mut out = Vec::with_capacity(n);
    let mut bytes = vec![0_u8; 1 << 17];
    let mut left = n;
    while left > 0 {
        let take = left.min(1 << 16);
        r.read_exact(&mut bytes[..take * 2]).map_err(io_error)?;
        out.extend(
            bytes[..take * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b)),
        );
        left -= take;
    }
    Ok(out)
}

fn get_f32s<R: Read>(r: &mut R) -> Result<Vec<f32>> {
    let n = get_len(r)?;
    let mut out = Vec::with_capacity(n);
    let mut bytes = vec![0_u8; 1 << 18];
    let mut left = n;
    while left > 0 {
        let take = left.min(1 << 16);
        r.read_exact(&mut bytes[..take * 4]).map_err(io_error)?;
        out.extend(
            bytes[..take * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b)),
        );
        left -= take;
    }
    Ok(out)
}

fn put_config<W: Write>(w: &mut W, c: &NemotronConfig) -> Result<()> {
    for v in [
        c.hidden,
        c.vocab,
        c.mamba_heads,
        c.mamba_head_dim,
        c.ssm_state,
        c.n_groups,
        c.conv_kernel,
        c.attention_heads,
        c.kv_heads,
        c.attention_head_dim,
        c.experts,
        c.top_k,
        c.moe_width,
        c.shared_width,
        usize::from(c.norm_topk_prob),
    ] {
        put_u64(w, v as u64)?;
    }
    w.write_all(&c.routed_scale.to_le_bytes())
        .map_err(io_error)?;
    put_u64(w, c.pattern.len() as u64)?;
    w.write_all(c.pattern.as_bytes()).map_err(io_error)
}

fn get_config<R: Read>(r: &mut R) -> Result<NemotronConfig> {
    let mut v = [0_usize; 15];
    for x in v.iter_mut() {
        *x = get_len(r)?;
    }
    let mut scale = [0_u8; 4];
    r.read_exact(&mut scale).map_err(io_error)?;
    let n = get_len(r)?;
    if n == 0 || n > 4096 {
        return Err(EngineError::InvalidConfig(
            "the pattern of a share bundle is not a pattern",
        ));
    }
    let mut pattern = vec![0_u8; n];
    r.read_exact(&mut pattern).map_err(io_error)?;
    Ok(NemotronConfig {
        hidden: v[0],
        pattern: String::from_utf8(pattern)
            .map_err(|_| EngineError::InvalidConfig("the pattern of a share bundle is not text"))?,
        vocab: v[1],
        mamba_heads: v[2],
        mamba_head_dim: v[3],
        ssm_state: v[4],
        n_groups: v[5],
        conv_kernel: v[6],
        attention_heads: v[7],
        kv_heads: v[8],
        attention_head_dim: v[9],
        experts: v[10],
        top_k: v[11],
        moe_width: v[12],
        shared_width: v[13],
        routed_scale: f32::from_le_bytes(scale),
        norm_topk_prob: v[14] != 0,
    })
}

fn put_layer<W: Write>(w: &mut W, layer: &NodeLayer) -> Result<()> {
    match layer {
        NodeLayer::Mamba { shards } => {
            w.write_all(b"M").map_err(io_error)?;
            put_u64(w, shards.len() as u64)?;
            for share in shards {
                if share.has_int_projections() {
                    return Err(EngineError::InvalidConfig("a bundle holds the BF16 share"));
                }
                let c = share.config();
                for v in [c.hidden, c.heads, c.head_dim, c.state, c.kernel] {
                    put_u64(w, v as u64)?;
                }
                let weights = share.weights();
                put_u16s(w, &weights.in_proj)?;
                put_u16s(w, &weights.out_proj)?;
                for v in [
                    &weights.conv_w,
                    &weights.conv_b,
                    &weights.dt_bias,
                    &weights.a_log,
                    &weights.d,
                    &weights.norm,
                    &weights.pre_norm,
                ] {
                    put_f32s(w, v)?;
                }
            }
        }
        NodeLayer::Attention {
            norm,
            wq,
            wk,
            wv,
            wo,
            ..
        } => {
            w.write_all(b"*").map_err(io_error)?;
            put_f32s(w, norm)?;
            for m in [wq, wk, wv, wo] {
                match m {
                    Matrix::Words(words) => put_u16s(w, words)?,
                    Matrix::Int(_) => {
                        return Err(EngineError::InvalidConfig("a bundle holds the BF16 share"));
                    }
                }
            }
        }
        NodeLayer::Moe {
            norm,
            router,
            router_bias,
            slices,
            shared,
        } => {
            w.write_all(b"E").map_err(io_error)?;
            put_f32s(w, norm)?;
            put_f32s(w, router)?;
            put_f32s(w, router_bias)?;
            put_u64(w, slices.len() as u64)?;
            for expert in slices.iter().chain(std::iter::once(shared)) {
                if expert.has_int_up() {
                    return Err(EngineError::InvalidConfig("a bundle holds the BF16 share"));
                }
                let [up, down] = expert.weight_slices();
                put_u16s(w, up)?;
                put_u16s(w, down)?;
            }
        }
    }
    Ok(())
}

fn get_layer<R: Read>(r: &mut R, cfg: &NemotronConfig, s: &Shape) -> Result<NodeLayer> {
    let mut tag = [0_u8; 1];
    r.read_exact(&mut tag).map_err(io_error)?;
    let h = cfg.hidden;
    match tag[0] {
        b'M' => {
            let count = get_len(r)?;
            if count != s.group_count {
                return Err(EngineError::InvalidConfig(
                    "a Mamba-2 record of a share bundle has the wrong number of shares",
                ));
            }
            let mut shards = Vec::with_capacity(count);
            for _ in 0..count {
                let mut v = [0_usize; 5];
                for x in v.iter_mut() {
                    *x = get_len(r)?;
                }
                let share_cfg = Mamba2ShardConfig {
                    hidden: v[0],
                    heads: v[1],
                    head_dim: v[2],
                    state: v[3],
                    kernel: v[4],
                };
                let weights = Mamba2ShardWeights {
                    in_proj: get_u16s(r)?.into(),
                    out_proj: get_u16s(r)?.into(),
                    conv_w: get_f32s(r)?,
                    conv_b: get_f32s(r)?,
                    dt_bias: get_f32s(r)?,
                    a_log: get_f32s(r)?,
                    d: get_f32s(r)?,
                    norm: get_f32s(r)?,
                    pre_norm: get_f32s(r)?,
                };
                shards.push(Mamba2Shard::new(share_cfg, weights)?);
            }
            Ok(NodeLayer::Mamba { shards })
        }
        b'*' => {
            let hd = cfg.attention_head_dim;
            let norm = get_f32s(r)?;
            check_len(h, norm.len())?;
            let mut matrix = |rows: usize, cols: usize| -> Result<Matrix> {
                let words = get_u16s(r)?;
                check_len(rows * cols, words.len())?;
                Ok(Matrix::Words(words.into()))
            };
            let (qn, kvn) = (s.q_count * hd, s.kv_count * hd);
            Ok(NodeLayer::Attention {
                norm,
                wq: matrix(qn, h)?,
                wk: matrix(kvn, h)?,
                wv: matrix(kvn, h)?,
                wo: matrix(h, qn)?,
                keys: Vec::new(),
                values: Vec::new(),
            })
        }
        b'E' => {
            let norm = get_f32s(r)?;
            let router = get_f32s(r)?;
            let router_bias = get_f32s(r)?;
            check_len(h, norm.len())?;
            check_len(cfg.experts * h, router.len())?;
            check_len(cfg.experts, router_bias.len())?;
            let count = get_len(r)?;
            check_len(cfg.experts, count)?;
            let mut slices = Vec::with_capacity(count);
            for i in 0..=count {
                let (up, down) = (get_u16s(r)?, get_u16s(r)?);
                let width = if i < count { s.moe_len } else { s.shared_len };
                check_len(width * h, up.len())?;
                check_len(width * h, down.len())?;
                let expert = Relu2Expert::new(h, width, up, down)?;
                if i < count {
                    slices.push(expert);
                } else {
                    return Ok(NodeLayer::Moe {
                        norm,
                        router: router.into(),
                        router_bias,
                        slices,
                        shared: expert,
                    });
                }
            }
            Err(EngineError::InvalidConfig("unreachable"))
        }
        _ => Err(EngineError::InvalidConfig(
            "a record of a share bundle is of no known kind",
        )),
    }
}

/// The bundles of every node of a ring, written in one pass over the checkpoint's layers (`push_layer` for a Mamba-2 or attention layer, `begin_moe` / `add_expert` / `set_shared` / `finish_moe` for a mixture of experts,
/// as `RingBuilder`).
pub struct BundleWriters<W: Write> {
    cfg: NemotronConfig,
    shapes: Vec<Shape>,
    writers: Vec<W>,
    layers: usize,
}

impl<W: Write> BundleWriters<W> {
    /// The headers of the bundles: node `i` writes to `writers[i]`; every bundle carries the whole embedding table, the final norm and its own rows of the output head.
    pub fn new(
        cfg: NemotronConfig,
        embed: &[u16],
        norm_f: &[f32],
        head: &[u16],
        mut writers: Vec<W>,
    ) -> Result<Self> {
        let nodes = writers.len();
        check_len(cfg.vocab * cfg.hidden, embed.len())?;
        check_len(cfg.vocab * cfg.hidden, head.len())?;
        check_len(cfg.hidden, norm_f.len())?;
        let mut shapes = Vec::with_capacity(nodes);
        for (me, w) in writers.iter_mut().enumerate() {
            let s = shape(&cfg, nodes, me)?;
            w.write_all(MAGIC).map_err(io_error)?;
            put_u64(w, nodes as u64)?;
            put_u64(w, me as u64)?;
            put_config(w, &cfg)?;
            put_f32s(w, norm_f)?;
            let h = cfg.hidden;
            put_u16s(
                w,
                &head[s.vocab_first * h..(s.vocab_first + s.vocab_len) * h],
            )?;
            put_u16s(w, embed)?;
            shapes.push(s);
        }
        Ok(Self {
            cfg,
            shapes,
            writers,
            layers: 0,
        })
    }

    /// The next layer of the pattern, a Mamba-2 or an attention layer: every node's share of it is cut and written.
    pub fn push_layer(&mut self, weights: &LayerWeights) -> Result<()> {
        let letter =
            self.cfg
                .pattern
                .chars()
                .nth(self.layers)
                .ok_or(EngineError::InvalidConfig(
                    "more layers than the pattern has",
                ))?;
        for (s, w) in self.shapes.iter().zip(&mut self.writers) {
            let layer = match (letter, weights) {
                ('M', LayerWeights::Mamba(mw)) => mamba_layer(&self.cfg, s, mw)?,
                ('*', LayerWeights::Attention(aw)) => attention_layer(&self.cfg, s, aw)?,
                _ => {
                    return Err(EngineError::InvalidConfig(
                        "a Mamba-2 or attention layer of the pattern, or a mixture of experts given as a whole",
                    ));
                }
            };
            put_layer(w, &layer)?;
        }
        self.layers += 1;
        Ok(())
    }

    /// The next layer, a mixture of experts, given expert by expert.
    pub fn begin_moe(
        &self,
        norm: Vec<f32>,
        router: Vec<f32>,
        router_bias: Vec<f32>,
    ) -> Result<MoeLayerBuilder> {
        if self.cfg.pattern.chars().nth(self.layers) != Some('E') {
            return Err(EngineError::InvalidConfig(
                "the next layer of the pattern is not a mixture of experts",
            ));
        }
        let h = self.cfg.hidden;
        check_len(h, norm.len())?;
        check_len(self.cfg.experts * h, router.len())?;
        check_len(self.cfg.experts, router_bias.len())?;
        Ok(MoeLayerBuilder {
            cfg: self.cfg.clone(),
            shapes: self.shapes.clone(),
            norm,
            router,
            router_bias,
            slices: self.shapes.iter().map(|_| Vec::new()).collect(),
            shared: self.shapes.iter().map(|_| None).collect(),
        })
    }

    /// Writes every node's slices of the layer and drops them.
    pub fn finish_moe(&mut self, layer: MoeLayerBuilder) -> Result<()> {
        check_len(
            self.cfg.experts,
            layer.slices.first().map_or(self.cfg.experts, Vec::len),
        )?;
        for ((w, slices), shared) in self.writers.iter_mut().zip(layer.slices).zip(layer.shared) {
            let node_layer = NodeLayer::Moe {
                norm: layer.norm.clone(),
                router: layer.router.as_slice().into(),
                router_bias: layer.router_bias.clone(),
                slices,
                shared: shared.ok_or(EngineError::InvalidConfig(
                    "the shared expert of the layer was not set",
                ))?,
            };
            put_layer(w, &node_layer)?;
        }
        self.layers += 1;
        Ok(())
    }

    /// The draft layer of the checkpoint (after every layer of the pattern): every node's share of it is cut and written.
    pub fn push_mtp(&mut self, weights: &MtpWeights) -> Result<()> {
        check_len(self.cfg.pattern.len(), self.layers)?;
        for (s, w) in self.shapes.iter().zip(&mut self.writers) {
            let share = mtp_share(&self.cfg, s, weights)?;
            put_u64(w, MTP_MARK)?;
            put_u64(w, share.eh_cols as u64)?;
            match &share.eh {
                Matrix::Words(words) => put_u16s(w, words)?,
                Matrix::Int(_) => {
                    return Err(EngineError::InvalidConfig("a bundle holds the BF16 share"));
                }
            }
            for v in [&share.enorm, &share.hnorm, &share.final_norm] {
                put_f32s(w, v)?;
            }
            put_layer(w, &share.attention)?;
            put_layer(w, &share.moe)?;
        }
        Ok(())
    }

    /// The end marks; the writers come back (flushed).
    pub fn finish(mut self) -> Result<Vec<W>> {
        check_len(self.cfg.pattern.len(), self.layers)?;
        for w in &mut self.writers {
            put_u64(w, END)?;
            w.flush().map_err(io_error)?;
        }
        Ok(self.writers)
    }
}

/// A node from its bundle.
pub fn read_bundle<R: Read>(r: &mut R) -> Result<RingNode> {
    let mut magic = [0_u8; 8];
    r.read_exact(&mut magic).map_err(io_error)?;
    if &magic != MAGIC {
        return Err(EngineError::InvalidConfig(
            "not a share bundle of this version",
        ));
    }
    let (nodes, me) = (get_len(r)?, get_len(r)?);
    let cfg = get_config(r)?;
    let s = shape(&cfg, nodes, me)?;
    let norm_f = get_f32s(r)?;
    let head = get_u16s(r)?;
    let embed = get_u16s(r)?;
    check_len(cfg.hidden, norm_f.len())?;
    check_len(s.vocab_len * cfg.hidden, head.len())?;
    check_len(cfg.vocab * cfg.hidden, embed.len())?;
    let mut layers = Vec::with_capacity(cfg.pattern.len());
    for _ in 0..cfg.pattern.len() {
        layers.push(get_layer(r, &cfg, &s)?);
    }
    let mut mark = get_u64(r)?;
    let mut mtp = None;
    if mark == MTP_MARK {
        let h = cfg.hidden;
        let cols = get_len(r)?;
        if cols == 0 || cols * s.nodes != 2 * h {
            return Err(EngineError::InvalidConfig(
                "the draft layer of a share bundle has the wrong number of columns",
            ));
        }
        let eh = get_u16s(r)?;
        check_len(h * cols, eh.len())?;
        let (enorm, hnorm, final_norm) = (get_f32s(r)?, get_f32s(r)?, get_f32s(r)?);
        check_len(h, enorm.len())?;
        check_len(h, hnorm.len())?;
        check_len(h, final_norm.len())?;
        let attention = get_layer(r, &cfg, &s)?;
        let moe = get_layer(r, &cfg, &s)?;
        if !matches!(attention, NodeLayer::Attention { .. })
            || !matches!(moe, NodeLayer::Moe { .. })
        {
            return Err(EngineError::InvalidConfig(
                "the draft layer of a share bundle is not an attention layer and a mixture of experts",
            ));
        }
        mtp = Some(NodeMtp {
            eh: Matrix::Words(eh.into()),
            eh_first: s.me * cols,
            eh_cols: cols,
            enorm,
            hnorm,
            final_norm,
            attention,
            moe,
        });
        mark = get_u64(r)?;
    }
    if mark != END {
        return Err(EngineError::InvalidConfig(
            "a share bundle does not end where its pattern says",
        ));
    }
    Ok(RingNode {
        cfg,
        shape: s,
        mtp,
        last_hidden: Vec::new(),
        embed: embed.into(),
        norm_f,
        head: head.into(),
        layers,
        positions: 0,
        threads: 1,
        expert_threads: 1,
        expert_parallel: 1,
        head_threads: 1,
        skip_zero: true,
        int: IntParts::default(),
        read_ahead: true,
        router_ahead: true,
        gate: ReadAheadGate::new(),
        last_rows: 0,
        speculative: false,
    })
}

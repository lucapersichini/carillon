//! Model-independent greedy decoding; checkpoint loading and transport are caller-owned.
use crate::{
    DecoderStack, Drafter, LayerAttend, LayerOut, LayerQkv, LayerQkvTokens, Result,
    SpeculationStats, TokenGroup, accepted,
};
use mesh_engine::{OutputHead, Tensor};

/// Most sessions one batch advances together.
pub const MAX_BATCH_SESSIONS: usize = 16;
/// Longest prompt of a run that feeds it to the stack in one chunk (the engine takes at most 128 rows an append).
pub const MAX_PROMPT_TOKENS: usize = 128;
/// Longest prompt of a run whose attention is computed by the owners of the heads (`generate_attend`, `generate_speculative`): beyond `MAX_PROMPT_TOKENS` it goes in chunks of
/// `MAX_SPECULATION_ROWS` rows. The prompt, the tokens generated and the guesses of a pass must fit the 4,096 positions that a cache holds, which the session checks.
pub const MAX_CHUNKED_PROMPT_TOKENS: usize = 4095;
/// Most tokens such a run generates (a run that keeps the cache itself generates 64 at most).
pub const MAX_ATTEND_NEW_TOKENS: usize = 256;

/// The provider of the experts for the rows of a pass: `(layer, groups, hidden)` gives each expert any row chose, with the rows that chose it.
type PromptTokens<'a> = &'a mut dyn FnMut(usize, &[TokenGroup], &Tensor) -> Result<Vec<Vec<f32>>>;

/// Payload budgets are separate: resident weights, provider/cache allocations,
/// allocator metadata and optional observer copies are not included.
#[derive(Clone, Copy)]
pub struct GenerationLimits {
    pub max_new_tokens: usize,
    pub eos_token: Option<u32>,
    pub cache_bytes: usize,
    pub stack_workspace_bytes: usize,
    pub embedding_bytes: usize,
    /// Includes a single last-position hidden-row copy plus head workspace.
    pub head_workspace_bytes: usize,
}

#[derive(Debug, PartialEq)]
pub struct GenerationOutput {
    /// Newly predicted IDs, including EOS when encountered.
    pub tokens: Vec<u32>,
    /// Tokens actually committed to K/V; the final prediction is not fed back.
    pub context_tokens: usize,
    pub reached_eos: bool,
}

/// Embedding rows must cover the full contiguous vocabulary in ID order.
/// This does not impose a checkpoint format or require any particular network.
pub struct GreedyModel<'a> {
    embeddings: &'a Tensor,
    stack: &'a DecoderStack,
    head: &'a OutputHead,
}
impl<'a> GreedyModel<'a> {
    /// Complete local generation with the provider's automatic expert policy.
    /// Dense kernels keep the stack/head policy; no hidden retries or fallback.
    pub fn generate_catalog(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        provider: &mut crate::CatalogProvider,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        provider.validate_model(self.stack.layer_count(), self.embeddings.cols())?;
        self.generate(
            prompt,
            limits,
            |layer, ids, x| provider.execute_group(layer, ids, x),
            observe,
        )
    }
    pub fn new(
        embeddings: &'a Tensor,
        stack: &'a DecoderStack,
        head: &'a OutputHead,
    ) -> Result<Self> {
        if embeddings.rows() != head.vocabulary_size()
            || embeddings.cols() != head.hidden_size()
            || u32::try_from(embeddings.rows()).is_err()
        {
            return Err("generation embedding/head shape mismatch".into());
        }
        Ok(Self {
            embeddings,
            stack,
            head,
        })
    }

    /// A fresh isolated session per request. Providers may execute groups locally
    /// or remotely. Observer receives last-position logits before K/V commit;
    /// its failure aborts the append without implicit retry. Provider/observer
    /// external side effects cannot be rolled back. No sampling or text decoding.
    pub fn generate(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        self.generate_with_head(
            prompt,
            limits,
            execute,
            |head, last| Ok(head.forward(last, limits.head_workspace_bytes)?),
            observe,
        )
    }
    /// `generate` with the logits of the last position produced by the caller from the head and the
    /// last hidden row, for example by asking other peers for rows of the vocabulary projection
    /// (`OutputHead::normalize` and `forward_rows`). It must return one row of `vocabulary_size`
    /// logits; a different shape is an error.
    pub fn generate_with_head(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        self.generate_with_parts(prompt, limits, execute, logits_of, None, observe)
    }
    /// `generate_with_head` where, besides the experts and the head, the query, key and value rows of every decode step
    /// (one token, after the prompt) can come from the caller too: `qkv(layer, normalized row)` returns the three rows, for
    /// example from peers that hold quarters of the three matrices (ADR 0075). The prompt always uses the model's own
    /// matrices. Bit-identical to `generate_with_head` whenever `qkv` returns the bits of the local projections; a failure
    /// aborts the step with no fallback.
    pub fn generate_with_parts(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        qkv: Option<&LayerQkv<'_>>,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        self.generate_with_remote(prompt, limits, execute, logits_of, qkv, None, observe)
    }
    /// `generate_with_parts` where the output projection of every decode step's layer can come from the caller too:
    /// `out(layer, attention context row)` returns the output row, for example from peers that hold ranges of the rows of that
    /// matrix (ADR 0086). The prompt always uses the model's own matrices. Bit-identical whenever `out` returns the bits of the
    /// local projection; a failure aborts the step with no fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_remote(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        qkv: Option<&LayerQkv<'_>>,
        out: Option<&LayerOut<'_>>,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        self.generate_with_prompt(prompt, limits, execute, logits_of, qkv, None, out, observe)
    }
    /// `generate_with_remote` where the query, key and value rows of the prompt step (several tokens) can come from the caller too:
    /// `qkv_tokens(layer, normalized rows, tokens)` returns the three matrices' rows for every token of the prompt, for example from
    /// peers that hold ranges of the rows (ADR 0089). Bit-identical whenever it returns the bits of the local projections; a failure
    /// aborts the step with no fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prompt(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        qkv: Option<&LayerQkv<'_>>,
        qkv_tokens: Option<&LayerQkvTokens<'_>>,
        out: Option<&LayerOut<'_>>,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        self.generate_inner(
            prompt, None, limits, execute, logits_of, qkv, qkv_tokens, out, None, None, observe,
        )
    }
    /// Greedy generation that verifies guessed tokens (ADR 0100): after the prompt, each pass sends the last token and up to `k` tokens that `drafter` guessed through the stack
    /// as one chunk, takes the model's prediction after every row, keeps the longest prefix of the guesses that the model confirms and adds the model's own next token. The
    /// tokens are those of `generate_attend` on the same prompt (greedy decoding): a guess that is wrong costs the work done on it and nothing else. The attention is
    /// computed by `attend` (the owners' caches are taken back to the accepted length by the `start` of the next ask). `observe(step, logits, id)` gets, for every token
    /// generated, the logits that gave it. The context holds `k` more positions than plain decoding needs. The experts of the rows of a pass are asked together, once a
    /// layer: `execute_tokens(layer, groups, hidden)` gets each expert any row chose with the rows that chose it. The prompt goes through the stack in chunks of at most
    /// `MAX_SPECULATION_ROWS` rows for the same reason. Returns the tokens and what the passes did.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_speculative(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        k: usize,
        drafter: &mut dyn Drafter,
        mut execute_tokens: impl FnMut(usize, &[TokenGroup], &Tensor) -> Result<Vec<Vec<f32>>>,
        mut logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        attend: &LayerAttend<'_>,
        mut observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<(GenerationOutput, SpeculationStats)> {
        let width = self.head.hidden_size();
        let vocabulary = self.head.vocabulary_size();
        let valid = |id: u32| (id as usize) < self.embeddings.rows();
        if prompt.is_empty()
            || prompt.len() > MAX_CHUNKED_PROMPT_TOKENS
            || !(1..=MAX_ATTEND_NEW_TOKENS).contains(&limits.max_new_tokens)
            || !(1..crate::MAX_SPECULATION_ROWS).contains(&k)
            || !prompt.iter().all(|id| valid(*id))
            || limits.eos_token.is_some_and(|id| !valid(id))
        {
            return Err("invalid greedy generation request".into());
        }
        let rows_most = k + 1;
        let capacity = prompt
            .len()
            .checked_add(limits.max_new_tokens - 1)
            .and_then(|n| n.checked_add(k))
            .ok_or("generation context overflow")?;
        // The prompt is embedded a chunk at a time, so no more than a chunk (or a pass) is allocated at once.
        let embedding_required = prompt
            .len()
            .min(crate::MAX_SPECULATION_ROWS)
            .max(rows_most)
            .checked_mul(self.embeddings.cols())
            .and_then(|n| n.checked_mul(4))
            .ok_or("embedding payload overflow")?;
        if embedding_required > limits.embedding_bytes
            || self
                .head
                .workspace_bytes(rows_most)?
                .checked_add(rows_most * width * 4)
                .is_none_or(|n| n > limits.head_workspace_bytes)
        {
            return Err("generation payload budget exceeded".into());
        }
        let argmax = |logits: &[f32]| -> u32 {
            // Strict comparison keeps the lowest ID on an exact tie.
            let mut best = 0;
            for id in 1..logits.len() {
                if logits[id] > logits[best] {
                    best = id;
                }
            }
            best as u32
        };
        // The attention is computed by the owners of the heads: the session only counts positions and holds no K/V (`limits.cache_bytes` has nothing to admit).
        let mut session = self.stack.attend_session(capacity)?;
        mesh_engine::profile::set_mode(false);
        // The prompt in chunks of at most `MAX_SPECULATION_ROWS` rows (a request to an owner carries no more); only the last chunk's last row gives a token.
        let chunks: Vec<&[u32]> = prompt.chunks(crate::MAX_SPECULATION_ROWS).collect();
        let mut first = None;
        for (index, chunk) in chunks.iter().enumerate() {
            let input = self.embed(chunk)?;
            let last_chunk = index + 1 == chunks.len();
            let id = session.append_tokens_attend(
                &input,
                limits.stack_workspace_bytes,
                &mut execute_tokens,
                attend,
                |hidden| {
                    if !last_chunk {
                        return Ok(None);
                    }
                    let last = Tensor::new(
                        1,
                        width,
                        hidden.data()[hidden.data().len() - width..].to_vec(),
                    )?;
                    let logits = logits_of(self.head, &last)?;
                    if logits.rows() != 1 || logits.cols() != vocabulary {
                        return Err("head logits shape mismatch".into());
                    }
                    let id = argmax(logits.data());
                    observe(0, logits.data(), id)?;
                    Ok(Some(id))
                },
            )?;
            drop(input);
            if last_chunk {
                first = id;
            }
        }
        let first = first.ok_or("the prompt gave no token")?;
        let mut tokens = vec![first];
        tokens.try_reserve_exact(limits.max_new_tokens)?;
        let mut context = prompt.to_vec();
        context.push(first);
        let mut reached_eos = limits.eos_token == Some(first);
        let mut stats = SpeculationStats::default();
        while !reached_eos && tokens.len() < limits.max_new_tokens {
            mesh_engine::profile::set_mode(true);
            // The pass can add at most the tokens still wanted: the guesses it keeps and one of its own.
            let room = limits.max_new_tokens - tokens.len();
            let mut drafts = drafter.propose(&context, k.min(room - 1));
            drafts.truncate(k.min(room - 1));
            if let Some(bad) = drafts.iter().position(|id| !valid(*id)) {
                drafts.truncate(bad);
            }
            let mut ids = Vec::with_capacity(drafts.len() + 1);
            ids.push(*tokens.last().ok_or("no token to continue from")?);
            ids.extend_from_slice(&drafts);
            let input = self.embed(&ids)?;
            let before = session.len();
            let (predicted, logits) = session.append_tokens_attend(
                &input,
                limits.stack_workspace_bytes,
                &mut execute_tokens,
                attend,
                |hidden| {
                    let logits = logits_of(self.head, &hidden)?;
                    if logits.rows() != hidden.rows() || logits.cols() != vocabulary {
                        return Err("head logits shape mismatch".into());
                    }
                    let ids: Vec<u32> =
                        logits.data().chunks_exact(vocabulary).map(argmax).collect();
                    Ok((ids, logits.data().to_vec()))
                },
            )?;
            drop(input);
            let confirmed = accepted(&drafts, &predicted);
            stats.passes += 1;
            stats.drafted += drafts.len();
            stats.accepted += confirmed;
            drafter.observe(drafts.len(), confirmed);
            // The rows of the last token and of the confirmed guesses stay; the others go, here and (by the `start` of the next ask) at the owners.
            session.truncate(before + 1 + confirmed)?;
            for j in 0..=confirmed {
                let id = if j < confirmed {
                    drafts[j]
                } else {
                    predicted[confirmed]
                };
                observe(
                    tokens.len(),
                    &logits[j * vocabulary..(j + 1) * vocabulary],
                    id,
                )?;
                tokens.push(id);
                context.push(id);
                if limits.eos_token == Some(id) {
                    reached_eos = true;
                    break;
                }
                if tokens.len() == limits.max_new_tokens {
                    break;
                }
            }
        }
        // As in plain decoding, the last token is not fed back.
        session.truncate(prompt.len() + tokens.len() - 1)?;
        Ok((
            GenerationOutput {
                tokens,
                context_tokens: session.len(),
                reached_eos,
            },
            stats,
        ))
    }
    /// `generate_with_head` where the attention of every layer, for the prompt and for each step, is computed by `attend(layer, start, normalized rows, tokens)` (ADR 0100): the
    /// owners of the query heads add up their parts into the output rows. The model's own attention matrices and caches are not used. A failure aborts the step with no fallback.
    pub fn generate_attend(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        attend: &LayerAttend<'_>,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        self.generate_inner(
            prompt,
            None,
            limits,
            execute,
            logits_of,
            None,
            None,
            None,
            Some(attend),
            None,
            observe,
        )
    }
    /// `generate_attend`, where the rows of the prompt reach the experts the way the rows of a verification pass do: each expert once a layer with the rows that chose it
    /// (`execute_tokens`), not one ask a row (ADR 0100). The plain run made 16 x 48 = 768 expert round trips for a chunk of 16 rows of the prompt where a pass of guessed tokens made 48, and
    /// the first token of a prompt of 2,071 tokens came after 68.9 s against 42.5 s with guesses (PERF-165). The decode steps (one row) still go through `execute`. The tokens are those of
    /// `generate_attend` (`execute_sparse_tokens_with` is the rows one by one, bit for bit in the layer's tests).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_attend_tokens(
        &self,
        prompt: &[u32],
        limits: GenerationLimits,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        mut execute_tokens: impl FnMut(usize, &[TokenGroup], &Tensor) -> Result<Vec<Vec<f32>>>,
        logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        attend: &LayerAttend<'_>,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        self.generate_inner(
            prompt,
            None,
            limits,
            execute,
            logits_of,
            None,
            None,
            None,
            Some(attend),
            Some(&mut execute_tokens),
            observe,
        )
    }
    /// `generate_with_parts` with the feedback given instead of predicted ("teacher forcing", to score a known text): after the
    /// logits of step `s` are observed the token fed back is `forced[s]`, not the prediction, so step `s + 1` is conditioned on the
    /// text. `forced` must hold at least `limits.max_new_tokens` ids of the vocabulary, EOS is not looked for, and the observer
    /// still receives the argmax of each step. The logits of step `s` equal those of the fresh prefill of `prompt` and
    /// `forced[..s]`, to the tolerance of the cached attention.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_teacher(
        &self,
        prompt: &[u32],
        forced: &[u32],
        limits: GenerationLimits,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        qkv: Option<&LayerQkv<'_>>,
        observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        if forced.len() < limits.max_new_tokens
            || forced
                .iter()
                .any(|id| *id as usize >= self.embeddings.rows())
        {
            return Err("invalid forced tokens".into());
        }
        self.generate_inner(
            prompt,
            Some(forced),
            GenerationLimits {
                eos_token: None,
                ..limits
            },
            execute,
            logits_of,
            qkv,
            None,
            None,
            None,
            None,
            observe,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn generate_inner(
        &self,
        prompt: &[u32],
        forced: Option<&[u32]>,
        limits: GenerationLimits,
        mut execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        mut logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        qkv: Option<&LayerQkv<'_>>,
        qkv_tokens: Option<&LayerQkvTokens<'_>>,
        out: Option<&LayerOut<'_>>,
        attend: Option<&LayerAttend<'_>>,
        mut prompt_tokens: Option<PromptTokens<'_>>,
        mut observe: impl FnMut(usize, &[f32], u32) -> Result<()>,
    ) -> Result<GenerationOutput> {
        // With the attention computed by the owners of the heads a prompt longer than `MAX_PROMPT_TOKENS` goes in chunks (the owners take 16 rows a request anyway); every
        // other run feeds it in one chunk.
        let chunked = attend.is_some() && prompt.len() > MAX_PROMPT_TOKENS;
        let (longest, most_new) = if attend.is_some() {
            (MAX_CHUNKED_PROMPT_TOKENS, MAX_ATTEND_NEW_TOKENS)
        } else {
            (MAX_PROMPT_TOKENS, 64)
        };
        if prompt.is_empty()
            || prompt.len() > longest
            || !(1..=most_new).contains(&limits.max_new_tokens)
            || prompt
                .iter()
                .any(|id| *id as usize >= self.embeddings.rows())
            || limits
                .eos_token
                .is_some_and(|id| id as usize >= self.embeddings.rows())
        {
            return Err("invalid greedy generation request".into());
        }
        let capacity = prompt
            .len()
            .checked_add(limits.max_new_tokens - 1)
            .ok_or("generation context overflow")?;
        // Admit the largest embedding allocation before calling any provider.
        let embedding_required = if chunked {
            crate::MAX_SPECULATION_ROWS
        } else {
            prompt.len()
        }
        .checked_mul(self.embeddings.cols())
        .and_then(|n| n.checked_mul(4))
        .ok_or("embedding payload overflow")?;
        if embedding_required > limits.embedding_bytes
            || self
                .head
                .workspace_bytes(1)?
                .checked_add(self.head.hidden_size() * 4)
                .is_none_or(|n| n > limits.head_workspace_bytes)
        {
            return Err("generation payload budget exceeded".into());
        }
        let mut session = if attend.is_some() {
            // The attention is the owners': this session only counts positions and holds no K/V.
            self.stack.attend_session(capacity)?
        } else {
            self.stack.session(capacity, limits.cache_bytes)?
        };
        mesh_engine::profile::set_mode(false);
        // The first chunks of a long prompt: their rows give no token, so nothing is finished (`attend` is some).
        let mut fed = 0;
        if let (true, Some(attend)) = (chunked, attend) {
            let chunks = prompt.len().div_ceil(crate::MAX_SPECULATION_ROWS);
            for chunk in prompt.chunks(crate::MAX_SPECULATION_ROWS).take(chunks - 1) {
                let rows = {
                    let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Embed);
                    self.embed(chunk)?
                };
                match prompt_tokens.as_deref_mut() {
                    Some(execute_tokens) => session.append_tokens_attend(
                        &rows,
                        limits.stack_workspace_bytes,
                        &mut *execute_tokens,
                        attend,
                        |_| Ok(()),
                    )?,
                    None => session.append_grouped_attend(
                        &rows,
                        limits.stack_workspace_bytes,
                        &mut execute,
                        attend,
                        |_| Ok(()),
                    )?,
                }
                fed += chunk.len();
            }
        }
        let mut input = {
            let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Embed);
            self.embed(&prompt[fed..])?
        };
        let mut tokens = Vec::new();
        tokens.try_reserve_exact(limits.max_new_tokens)?;
        let mut reached_eos = false;
        for step in 0..limits.max_new_tokens {
            mesh_engine::profile::set_mode(step > 0);
            let finish = |hidden: Tensor| -> Result<u32> {
                let width = self.head.hidden_size();
                let last = Tensor::new(
                    1,
                    width,
                    hidden.data()[hidden.data().len() - width..].to_vec(),
                )?;
                let logits = logits_of(self.head, &last)?;
                if logits.rows() != 1 || logits.cols() != self.head.vocabulary_size() {
                    return Err("head logits shape mismatch".into());
                }
                // Strict comparison keeps the lowest ID on an exact tie.
                let argmax_span = mesh_engine::profile::span(mesh_engine::profile::Phase::Argmax);
                let mut best = 0;
                for id in 1..logits.cols() {
                    if logits.data()[id] > logits.data()[best] {
                        best = id;
                    }
                }
                let id = u32::try_from(best)?;
                drop(argmax_span);
                let _observe = mesh_engine::profile::span(mesh_engine::profile::Phase::Observe);
                observe(step, logits.data(), id)?;
                Ok(id)
            };
            let predicted = match attend {
                Some(attend) => match prompt_tokens.as_deref_mut() {
                    // The prompt's last chunk (step 0) is a pass of several rows: its experts are asked once a layer.
                    Some(execute_tokens) if step == 0 => session.append_tokens_attend(
                        &input,
                        limits.stack_workspace_bytes,
                        &mut *execute_tokens,
                        attend,
                        finish,
                    )?,
                    _ => session.append_grouped_attend(
                        &input,
                        limits.stack_workspace_bytes,
                        &mut execute,
                        attend,
                        finish,
                    )?,
                },
                None => session.append_grouped_with_prompt(
                    &input,
                    limits.stack_workspace_bytes,
                    &mut execute,
                    qkv,
                    qkv_tokens,
                    out,
                    finish,
                )?,
            };
            tokens.push(predicted);
            reached_eos = limits.eos_token == Some(predicted);
            if reached_eos || step + 1 == limits.max_new_tokens {
                break;
            }
            // Release prefill rows before allocating the one-token feedback row.
            drop(input);
            // The step that follows is a decode step.
            mesh_engine::profile::set_mode(true);
            input = {
                let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Embed);
                self.embed(&[forced.map_or(predicted, |f| f[step])])?
            };
        }
        Ok(GenerationOutput {
            tokens,
            context_tokens: session.len(),
            reached_eos,
        })
    }
    /// Several independent sessions generated together, one prompt each. Every prompt is processed (prefill) by
    /// itself, as `generate_with_head` does, through `execute_prefill(session, layer, experts, input)`; then the
    /// sessions that are not finished advance one token per step *in lockstep*: the dense projections of each layer
    /// and of the head run once over all of them, and the experts that any of them chose are asked for once per
    /// layer through `execute_tokens(layer, groups, hidden)` with the tokens that chose each (`TokenGroup`).
    /// `logits_of` receives one hidden row per token (one row for a prefill, one per active session for a step)
    /// and must return a row of `vocabulary_size` logits for each. Observers get `(session, step, logits, id)`.
    ///
    /// Each session's tokens and logits are bit-identical to `generate` on its prompt alone whenever the dense
    /// projections and the expert provider give per-token results that do not depend on the other tokens, which the
    /// BF16 words, the reference kernel and the multi-token expert kernel do. A session that reaches EOS or its token
    /// limit leaves the batch; the others go on. The sessions' K/V caches are separate and each is admitted against
    /// `limits.cache_bytes`; an error ends the whole batch.
    pub fn generate_batch(
        &self,
        prompts: &[&[u32]],
        limits: GenerationLimits,
        mut execute_prefill: impl FnMut(usize, usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        mut execute_tokens: impl FnMut(usize, &[TokenGroup], &Tensor) -> Result<Vec<Vec<f32>>>,
        mut logits_of: impl FnMut(&OutputHead, &Tensor) -> Result<Tensor>,
        mut observe: impl FnMut(usize, usize, &[f32], u32) -> Result<()>,
    ) -> Result<Vec<GenerationOutput>> {
        let batch = prompts.len();
        if batch == 0 || batch > MAX_BATCH_SESSIONS {
            return Err("invalid greedy generation batch".into());
        }
        let width = self.head.hidden_size();
        for prompt in prompts {
            if prompt.is_empty()
                || prompt.len() > 128
                || !(1..=64).contains(&limits.max_new_tokens)
                || prompt
                    .iter()
                    .any(|id| *id as usize >= self.embeddings.rows())
                || limits
                    .eos_token
                    .is_some_and(|id| id as usize >= self.embeddings.rows())
            {
                return Err("invalid greedy generation request".into());
            }
            let embedding_required = prompt
                .len()
                .checked_mul(self.embeddings.cols())
                .and_then(|n| n.checked_mul(4))
                .ok_or("embedding payload overflow")?;
            if embedding_required > limits.embedding_bytes {
                return Err("generation payload budget exceeded".into());
            }
        }
        if self
            .head
            .workspace_bytes(batch)?
            .checked_add(batch * width * 4)
            .is_none_or(|n| n > limits.head_workspace_bytes)
        {
            return Err("generation payload budget exceeded".into());
        }
        let mut sessions = Vec::new();
        sessions.try_reserve_exact(batch)?;
        for prompt in prompts {
            let capacity = prompt
                .len()
                .checked_add(limits.max_new_tokens - 1)
                .ok_or("generation context overflow")?;
            sessions.push(self.stack.session(capacity, limits.cache_bytes)?);
        }
        let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); batch];
        let mut done = vec![false; batch];
        let argmax = |logits: &[f32]| -> Result<u32> {
            // Strict comparison keeps the lowest ID on an exact tie.
            let mut best = 0;
            for id in 1..logits.len() {
                if logits[id] > logits[best] {
                    best = id;
                }
            }
            Ok(u32::try_from(best)?)
        };
        // Prefill, one prompt at a time: its first prediction is the session's first token.
        for (i, prompt) in prompts.iter().enumerate() {
            let input = self.embed(prompt)?;
            let predicted = sessions[i].append_grouped_with(
                &input,
                limits.stack_workspace_bytes,
                |layer, ids, x| execute_prefill(i, layer, ids, x),
                |hidden| {
                    let last = Tensor::new(
                        1,
                        width,
                        hidden.data()[hidden.data().len() - width..].to_vec(),
                    )?;
                    let logits = logits_of(self.head, &last)?;
                    if logits.rows() != 1 || logits.cols() != self.head.vocabulary_size() {
                        return Err("head logits shape mismatch".into());
                    }
                    let id = argmax(logits.data())?;
                    observe(i, 0, logits.data(), id)?;
                    Ok(id)
                },
            )?;
            tokens[i].push(predicted);
            done[i] = limits.eos_token == Some(predicted) || limits.max_new_tokens == 1;
        }
        // Lockstep steps for the sessions still running.
        for step in 1..limits.max_new_tokens {
            let active: Vec<usize> = (0..batch).filter(|&i| !done[i]).collect();
            if active.is_empty() {
                break;
            }
            let last: Vec<u32> = active
                .iter()
                .map(|&i| *tokens[i].last().expect("a prediction per session"))
                .collect();
            let input = self.embed(&last)?;
            let hidden = {
                let mut running: Vec<_> = sessions
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| !done[*i])
                    .map(|(_, s)| s)
                    .collect();
                self.stack.append_batch(
                    &mut running,
                    &input,
                    limits.stack_workspace_bytes,
                    &mut execute_tokens,
                )?
            };
            let logits = logits_of(self.head, &hidden)?;
            if logits.rows() != active.len() || logits.cols() != self.head.vocabulary_size() {
                return Err("head logits shape mismatch".into());
            }
            for (row, &i) in active.iter().enumerate() {
                let cols = logits.cols();
                let row_logits = &logits.data()[row * cols..(row + 1) * cols];
                let id = argmax(row_logits)?;
                observe(i, step, row_logits, id)?;
                tokens[i].push(id);
                done[i] = limits.eos_token == Some(id) || step + 1 == limits.max_new_tokens;
            }
        }
        Ok(tokens
            .into_iter()
            .zip(&sessions)
            .map(|(tokens, session)| {
                let reached_eos =
                    tokens.last().is_some() && limits.eos_token == tokens.last().copied();
                GenerationOutput {
                    tokens,
                    context_tokens: session.len(),
                    reached_eos,
                }
            })
            .collect())
    }
    fn embed(&self, ids: &[u32]) -> Result<Tensor> {
        let width = self.embeddings.cols();
        let mut data = Vec::new();
        data.try_reserve_exact(ids.len() * width)?;
        for id in ids {
            let start = *id as usize * width;
            data.extend_from_slice(&self.embeddings.data()[start..start + width]);
        }
        Ok(Tensor::new(ids.len(), width, data)?)
    }
}

#[cfg(test)]
mod batch_tests;
#[cfg(test)]
mod tests;

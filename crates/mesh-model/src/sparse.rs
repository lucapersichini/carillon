//! Sequential sparse dispatch; provider owns expert loading/compute admission.
use crate::Result;
use mesh_engine::{
    Route, Tensor,
    gated::{RoutingNormalization, route, route_with},
};
use std::mem::size_of;

#[derive(Debug)]
pub struct SparseOutput {
    /// Descending routing probability; ties prefer lower IDs.
    pub routes: Vec<Route>,
    pub output: Vec<f32>,
}

/// Bounds our live vector payloads, including one conforming provider result.
/// Excludes input, router weights, provider weights/workspace and allocator/RSS.
pub fn sparse_workspace_bytes(router: &Tensor, top_k: usize) -> Result<usize> {
    if top_k == 0 || top_k > router.rows() {
        return Err("invalid sparse top-k".into());
    }
    let routing = router
        .rows()
        .checked_mul(size_of::<Route>() + size_of::<f32>())
        .ok_or("routing size overflow")?;
    // route() retains full-bank capacity even after truncation to top-k.
    let dispatch = router
        .rows()
        .checked_add(top_k)
        .and_then(|n| n.checked_mul(size_of::<Route>()))
        .and_then(|n| {
            router
                .cols()
                .checked_mul(2 * size_of::<f32>())
                .and_then(|v| n.checked_add(v))
        })
        .ok_or("sparse workspace overflow")?;
    Ok(routing.max(dispatch))
}

/// Route one token, invoke only selected experts, and aggregate in ascending
/// expert ID order. Any failed/invalid expert aborts without returning a partial
/// output; no retries or fallback. Both normalization policies remain explicit.
/// The provider must enforce its own loading/compute/resource bounds. Oversized
/// returned vectors are rejected but their prior allocation cannot be prevented.
pub fn execute_sparse(
    router: &Tensor,
    input: &[f32],
    top_k: usize,
    normalization: RoutingNormalization,
    workspace_limit: usize,
    mut execute: impl FnMut(usize, &[f32]) -> Result<Vec<f32>>,
) -> Result<SparseOutput> {
    if sparse_workspace_bytes(router, top_k)? > workspace_limit {
        return Err("sparse workspace limit exceeded".into());
    }
    let routes = route(router, input, top_k, normalization, workspace_limit)?;
    let mut ordered = Vec::new();
    ordered.try_reserve_exact(top_k)?;
    ordered.extend_from_slice(&routes);
    ordered.sort_unstable_by_key(|r| r.expert);
    let mut output = Vec::new();
    output.try_reserve_exact(router.cols())?;
    output.resize(router.cols(), 0_f32);
    for selected in ordered {
        let result = execute(selected.expert, input)?;
        if result.len() != output.len() {
            return Err("sparse expert output shape mismatch".into());
        }
        for (total, value) in output.iter_mut().zip(result) {
            if !value.is_finite() {
                return Err("nonfinite sparse expert output".into());
            }
            *total += selected.weight * value;
            if !total.is_finite() {
                return Err("nonfinite sparse aggregation".into());
            }
        }
    }
    Ok(SparseOutput { routes, output })
}

/// Additional payload for all selected result vectors and ordered IDs.
/// Excludes provider weights/workspace and allocations made by a nonconforming provider.
pub fn grouped_workspace_extra(width: usize, top_k: usize) -> Result<usize> {
    width
        .checked_mul(size_of::<f32>())
        .and_then(|n| n.checked_add(size_of::<Vec<f32>>() + size_of::<usize>()))
        .and_then(|n| n.checked_mul(top_k))
        .ok_or_else(|| "group workspace overflow".into())
}

/// One provider call receives sorted selected IDs. Returned vectors must retain
/// that order. The provider owns concurrency, joins, error propagation and quotas.
/// Aggregation is identical to the scalar ascending-ID path, regardless of finish order.
pub fn execute_sparse_grouped(
    router: &Tensor,
    input: &[f32],
    top_k: usize,
    normalization: RoutingNormalization,
    workspace_limit: usize,
    execute: impl FnMut(&[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
) -> Result<SparseOutput> {
    execute_sparse_grouped_with(
        router,
        None,
        input,
        top_k,
        normalization,
        workspace_limit,
        execute,
    )
}
/// `execute_sparse_grouped` with the transpose of the router for the side-by-side projection (ADR 0088): the same bits.
#[allow(clippy::too_many_arguments)]
pub fn execute_sparse_grouped_with(
    router: &Tensor,
    transposed: Option<&[f32]>,
    input: &[f32],
    top_k: usize,
    normalization: RoutingNormalization,
    workspace_limit: usize,
    mut execute: impl FnMut(&[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
) -> Result<SparseOutput> {
    let required = sparse_workspace_bytes(router, top_k)?
        .checked_add(grouped_workspace_extra(router.cols(), top_k)?)
        .ok_or("group workspace overflow")?;
    if required > workspace_limit {
        return Err("group sparse workspace limit exceeded".into());
    }
    let routes = {
        let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Route);
        route_with(
            router,
            transposed,
            input,
            top_k,
            normalization,
            workspace_limit,
        )?
    };
    let mut ordered = Vec::new();
    ordered.try_reserve_exact(top_k)?;
    ordered.extend_from_slice(&routes);
    ordered.sort_unstable_by_key(|r| r.expert);
    let mut ids = Vec::new();
    ids.try_reserve_exact(top_k)?;
    ids.extend(ordered.iter().map(|r| r.expert));
    let results = execute(&ids, input)?;
    let _combine = mesh_engine::profile::span(mesh_engine::profile::Phase::Combine);
    if results.len() != top_k {
        return Err("group expert count mismatch".into());
    }
    let mut output = Vec::new();
    output.try_reserve_exact(router.cols())?;
    output.resize(router.cols(), 0_f32);
    if mesh_engine::exact::reference() {
        aggregate_reference(&ordered, &results, &mut output)?;
    } else {
        aggregate_exact(&ordered, &results, &mut output)?;
    }
    Ok(SparseOutput { routes, output })
}

/// The weighted sum of the experts' outputs in ascending expert order, an element at a time with a test on every value and every total.
fn aggregate_reference(ordered: &[Route], results: &[Vec<f32>], output: &mut [f32]) -> Result<()> {
    for (selected, result) in ordered.iter().zip(results) {
        if result.len() != output.len() {
            return Err("group expert output shape mismatch".into());
        }
        for (total, value) in output.iter_mut().zip(result) {
            if !value.is_finite() {
                return Err("nonfinite group expert output".into());
            }
            *total += selected.weight * value;
            if !total.is_finite() {
                return Err("nonfinite group aggregation".into());
            }
        }
    }
    Ok(())
}
/// The same sum without a test inside the loop (ADR 0088): the outputs are checked first, the elements are summed in the same order, and the
/// totals are checked after. A non-finite total never becomes finite again, so the inputs that fail are the same; the sums are the same bits.
fn aggregate_exact(ordered: &[Route], results: &[Vec<f32>], output: &mut [f32]) -> Result<()> {
    for result in results {
        if result.len() != output.len() {
            return Err("group expert output shape mismatch".into());
        }
        if !result.iter().all(|value| value.is_finite()) {
            return Err("nonfinite group expert output".into());
        }
    }
    for (selected, result) in ordered.iter().zip(results) {
        let weight = selected.weight;
        for (total, value) in output.iter_mut().zip(result) {
            *total += weight * value;
        }
    }
    if !output.iter().all(|total| total.is_finite()) {
        return Err("nonfinite group aggregation".into());
    }
    Ok(())
}

/// The tokens of one step that chose `expert`, ascending: the provider runs the expert once for all of them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenGroup {
    pub expert: usize,
    pub tokens: Vec<usize>,
}

/// Route every row of `hidden` (one token each, usually of different sessions), call the provider once with the
/// experts any of them chose and the tokens that chose each, ascending by expert ID, and aggregate each token's
/// experts in ascending ID order exactly as `execute_sparse_grouped` does for it alone: the result of row `t` is
/// bit-identical to a step of that token by itself whenever the provider's value for a token does not depend on
/// the other tokens of its group. The provider returns, for each group in order, the outputs of its tokens in
/// order, one row of `hidden.cols()` values per token, and owns loading, compute, concurrency and quotas.
pub fn execute_sparse_tokens(
    router: &Tensor,
    hidden: &Tensor,
    top_k: usize,
    normalization: RoutingNormalization,
    workspace_limit: usize,
    execute: impl FnMut(&[TokenGroup]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<SparseOutput>> {
    execute_sparse_tokens_with(
        router,
        None,
        hidden,
        top_k,
        normalization,
        workspace_limit,
        execute,
    )
}

/// `execute_sparse_tokens` with the transpose of the router for the side-by-side projection (ADR 0088) and the sums of the single-token path (outputs checked first, totals
/// after, nothing tested inside the loop): the same bits, row by row, as `execute_sparse_tokens` and as `execute_sparse_grouped_with` for each row alone. The second launch of
/// ADR 0100 left a fifth of a pass of five rows to the session peer's own work, and this function's router (88 us a row against 26 with the transpose) and sums were most of it.
#[allow(clippy::too_many_arguments)]
pub fn execute_sparse_tokens_with(
    router: &Tensor,
    transposed: Option<&[f32]>,
    hidden: &Tensor,
    top_k: usize,
    normalization: RoutingNormalization,
    workspace_limit: usize,
    mut execute: impl FnMut(&[TokenGroup]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<SparseOutput>> {
    let width = router.cols();
    if hidden.cols() != width || hidden.rows() == 0 {
        return Err("token group hidden shape mismatch".into());
    }
    let required = sparse_workspace_bytes(router, top_k)?
        .checked_add(
            grouped_workspace_extra(width, top_k)?
                .checked_mul(hidden.rows())
                .ok_or("group workspace overflow")?,
        )
        .ok_or("group workspace overflow")?;
    if required > workspace_limit {
        return Err("token group sparse workspace limit exceeded".into());
    }
    let mut ordered_by_token = Vec::new();
    ordered_by_token.try_reserve_exact(hidden.rows())?;
    let mut groups: Vec<TokenGroup> = Vec::new();
    for (token, row) in hidden.data().chunks_exact(width).enumerate() {
        let routes = {
            let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Route);
            route_with(
                router,
                transposed,
                row,
                top_k,
                normalization,
                workspace_limit,
            )?
        };
        let mut ordered = routes.clone();
        ordered.sort_unstable_by_key(|r| r.expert);
        for selected in &ordered {
            match groups.binary_search_by_key(&selected.expert, |g| g.expert) {
                Ok(at) => groups[at].tokens.push(token),
                Err(at) => groups.insert(
                    at,
                    TokenGroup {
                        expert: selected.expert,
                        tokens: vec![token],
                    },
                ),
            }
        }
        ordered_by_token.push((routes, ordered));
    }
    let results = execute(&groups)?;
    if results.len() != groups.len()
        || results
            .iter()
            .zip(&groups)
            .any(|(r, g)| r.len() != g.tokens.len() * width)
    {
        return Err("token group expert output mismatch".into());
    }
    let _combine = mesh_engine::profile::span(mesh_engine::profile::Phase::Combine);
    let reference = mesh_engine::exact::reference();
    let mut outputs = Vec::new();
    outputs.try_reserve_exact(hidden.rows())?;
    for (token, (routes, ordered)) in ordered_by_token.into_iter().enumerate() {
        let mut output = Vec::new();
        output.try_reserve_exact(width)?;
        output.resize(width, 0_f32);
        for selected in &ordered {
            let at = groups
                .binary_search_by_key(&selected.expert, |g| g.expert)
                .map_err(|_| "token group lost an expert")?;
            let place = groups[at]
                .tokens
                .iter()
                .position(|&t| t == token)
                .ok_or("token group lost a token")?;
            let result = &results[at][place * width..(place + 1) * width];
            if reference {
                for (total, &value) in output.iter_mut().zip(result) {
                    if !value.is_finite() {
                        return Err("nonfinite group expert output".into());
                    }
                    *total += selected.weight * value;
                    if !total.is_finite() {
                        return Err("nonfinite group aggregation".into());
                    }
                }
            } else {
                // The same sums without a test inside the loop (ADR 0088): the values are checked first, the totals after; a non-finite total never becomes finite again.
                if !result.iter().all(|value| value.is_finite()) {
                    return Err("nonfinite group expert output".into());
                }
                let weight = selected.weight;
                for (total, &value) in output.iter_mut().zip(result) {
                    *total += weight * value;
                }
            }
        }
        if !reference && !output.iter().all(|total| total.is_finite()) {
            return Err("nonfinite group aggregation".into());
        }
        outputs.push(SparseOutput { routes, output });
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dispatches_only_selected_ids_and_preserves_full_softmax_mass() {
        let router = Tensor::new(3, 1, vec![0., 2., 1.]).unwrap();
        let mut called = Vec::new();
        let result = execute_sparse(
            &router,
            &[1.],
            2,
            RoutingNormalization::FullSoftmax,
            4096,
            |id, _| {
                called.push(id);
                Ok(vec![(id * 2) as f32])
            },
        )
        .unwrap();
        assert_eq!(called, vec![1, 2]);
        assert_eq!(
            result.routes.iter().map(|r| r.expert).collect::<Vec<_>>(),
            vec![1, 2]
        );
        let denom = 1_f64 + 2_f64.exp() + 1_f64.exp();
        let expected = (2. * 2_f64.exp() + 4. * 1_f64.exp()) / denom;
        assert!((result.output[0] as f64 - expected).abs() < 1e-6);
        assert!(result.routes.iter().map(|r| r.weight).sum::<f32>() < 1.);
    }
    #[test]
    fn invocation_order_is_expert_id_not_router_rank() {
        let router = Tensor::new(3, 1, vec![1., 0., 2.]).unwrap();
        let mut calls = Vec::new();
        let result = execute_sparse(
            &router,
            &[1.],
            2,
            RoutingNormalization::SelectedSoftmax,
            4096,
            |id, _| {
                calls.push(id);
                Ok(vec![3.])
            },
        )
        .unwrap();
        assert_eq!(calls, vec![0, 2]);
        assert_eq!(result.routes[0].expert, 2);
        assert!((result.output[0] - 3.).abs() < 1e-6);
    }
    #[test]
    fn rejection_and_provider_failure_never_return_partial_outputs() {
        let router = Tensor::new(2, 1, vec![0.; 2]).unwrap();
        let limit = sparse_workspace_bytes(&router, 2).unwrap();
        assert!(
            execute_sparse(
                &router,
                &[1.],
                2,
                RoutingNormalization::FullSoftmax,
                limit - 1,
                |_, _| panic!("must preflight")
            )
            .is_err()
        );
        assert!(
            execute_sparse(
                &router,
                &[f32::NAN],
                2,
                RoutingNormalization::FullSoftmax,
                limit,
                |_, _| panic!("must reject input")
            )
            .is_err()
        );
        let mut calls = 0;
        let failed = execute_sparse(
            &router,
            &[1.],
            2,
            RoutingNormalization::FullSoftmax,
            limit,
            |_, _| {
                calls += 1;
                if calls == 2 {
                    Err("provider offline".into())
                } else {
                    Ok(vec![1.])
                }
            },
        );
        assert!(failed.unwrap_err().to_string().contains("provider offline"));
        assert_eq!(calls, 2);
        for bad in [vec![], vec![1.; 2], vec![f32::INFINITY], vec![f32::NAN]] {
            assert!(
                execute_sparse(
                    &router,
                    &[1.],
                    2,
                    RoutingNormalization::FullSoftmax,
                    limit,
                    |_, _| Ok(bad.clone())
                )
                .is_err()
            );
        }
        assert!(
            execute_sparse(
                &router,
                &[1.],
                0,
                RoutingNormalization::FullSoftmax,
                limit,
                |_, _| panic!("invalid k")
            )
            .is_err()
        );
    }
    #[test]
    fn zero_input_all_experts_and_single_selected_normalization() {
        let router = Tensor::new(3, 1, vec![2., -1., 4.]).unwrap();
        let all = execute_sparse(
            &router,
            &[0.],
            3,
            RoutingNormalization::FullSoftmax,
            4096,
            |_, _| Ok(vec![2.]),
        )
        .unwrap();
        assert!((all.output[0] - 2.).abs() < 1e-6);
        assert_eq!(
            all.routes.iter().map(|r| r.expert).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        let one = execute_sparse(
            &router,
            &[0.],
            1,
            RoutingNormalization::FullSoftmax,
            4096,
            |_, _| Ok(vec![2.]),
        )
        .unwrap();
        assert!((one.output[0] - 2. / 3.).abs() < 1e-6);
        let normalized = execute_sparse(
            &router,
            &[0.],
            1,
            RoutingNormalization::SelectedSoftmax,
            4096,
            |_, _| Ok(vec![2.]),
        )
        .unwrap();
        assert_eq!(normalized.output[0], 2.);
    }
}

#[cfg(test)]
mod group_tests {
    use super::*;
    #[test]
    fn grouped_results_match_scalar_bits_and_preserve_routing_order() {
        let router = Tensor::new(3, 2, vec![0., 0., 2., 1., 1., 2.]).unwrap();
        let input = [0.2, 0.4];
        for normalization in [
            RoutingNormalization::FullSoftmax,
            RoutingNormalization::SelectedSoftmax,
        ] {
            let scalar = execute_sparse(&router, &input, 3, normalization, 4096, |i, x| {
                Ok(x.iter().map(|v| v * (i + 1) as f32).collect())
            })
            .unwrap();
            let grouped =
                execute_sparse_grouped(&router, &input, 3, normalization, 4096, |ids, x| {
                    assert_eq!(ids, [0, 1, 2]);
                    Ok(ids
                        .iter()
                        .map(|i| x.iter().map(|v| v * (i + 1) as f32).collect())
                        .collect())
                })
                .unwrap();
            assert_eq!(
                scalar
                    .output
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                grouped
                    .output
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                scalar
                    .routes
                    .iter()
                    .map(|r| (r.expert, r.weight))
                    .collect::<Vec<_>>(),
                grouped
                    .routes
                    .iter()
                    .map(|r| (r.expert, r.weight))
                    .collect::<Vec<_>>()
            );
        }
    }
    #[test]
    fn budget_rejects_before_dispatch_and_invalid_groups_never_aggregate() {
        let router = Tensor::new(2, 1, vec![0., 0.]).unwrap();
        let required =
            sparse_workspace_bytes(&router, 2).unwrap() + grouped_workspace_extra(1, 2).unwrap();
        let run = |budget, outputs: Vec<Vec<f32>>| {
            execute_sparse_grouped(
                &router,
                &[1.],
                2,
                RoutingNormalization::FullSoftmax,
                budget,
                |_, _| Ok(outputs.clone()),
            )
        };
        assert!(
            execute_sparse_grouped(
                &router,
                &[1.],
                2,
                RoutingNormalization::FullSoftmax,
                required - 1,
                |_, _| panic!("must not dispatch")
            )
            .is_err()
        );
        assert!(run(required, vec![vec![1.], vec![2.]]).is_ok());
        for invalid in [
            vec![],
            vec![vec![1.]],
            vec![vec![1., 2.], vec![2.]],
            vec![vec![f32::NAN], vec![2.]],
        ] {
            assert!(run(required, invalid).is_err());
        }
        assert!(grouped_workspace_extra(usize::MAX, 2).is_err());
    }
}

#[cfg(test)]
mod exact_tests {
    use super::*;
    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as u32) as f32 / 8388608. - 1.
            })
            .collect()
    }
    fn routes(top_k: usize) -> Vec<Route> {
        noise(top_k, 77)
            .into_iter()
            .enumerate()
            .map(|(i, w)| Route {
                expert: i * 3,
                weight: (w.abs() + 0.01) / top_k as f32,
            })
            .collect()
    }
    #[test]
    fn the_sum_without_a_test_in_the_loop_equals_the_reference_bit_for_bit_and_fails_on_the_same_inputs()
     {
        for (top_k, width) in [(8, 2048), (8, 7), (1, 5), (3, 1)] {
            let ordered = routes(top_k);
            let results: Vec<Vec<f32>> = (0..top_k).map(|i| noise(width, 100 + i as u64)).collect();
            let (mut want, mut got) = (vec![0_f32; width], vec![0_f32; width]);
            aggregate_reference(&ordered, &results, &mut want).unwrap();
            aggregate_exact(&ordered, &results, &mut got).unwrap();
            assert_eq!(
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{top_k} experts of {width}"
            );
        }
        // A value that is not finite, a total that overflows and a result of another width fail both.
        let ordered = routes(4);
        let good: Vec<Vec<f32>> = (0..4).map(|i| noise(16, i)).collect();
        let mut nan = good.clone();
        nan[2][5] = f32::NAN;
        let mut infinite = good.clone();
        infinite[0][0] = f32::INFINITY;
        let mut short = good.clone();
        short[1].pop();
        for (bad, why) in [(nan, "nan"), (infinite, "infinite"), (short, "short")] {
            let (mut a, mut b) = (vec![0_f32; 16], vec![0_f32; 16]);
            assert!(
                aggregate_reference(&ordered, &bad, &mut a).is_err(),
                "{why}"
            );
            assert!(aggregate_exact(&ordered, &bad, &mut b).is_err(), "{why}");
        }
        // Two finite outputs whose weighted sum overflows fail both: the totals are not finite.
        let heavy = vec![
            Route {
                expert: 0,
                weight: 1.,
            },
            Route {
                expert: 1,
                weight: 1.,
            },
        ];
        let big = vec![vec![3e38_f32; 16], vec![3e38_f32; 16]];
        let (mut a, mut b) = (vec![0_f32; 16], vec![0_f32; 16]);
        assert!(aggregate_reference(&heavy, &big, &mut a).is_err());
        assert!(aggregate_exact(&heavy, &big, &mut b).is_err());
    }
}

#[cfg(test)]
mod tokens_with_tests {
    use super::*;

    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }
    /// What an expert gives a token: a function of the expert and of the token's row alone, as a real expert's output is.
    fn expert_output(expert: usize, row: &[f32]) -> Vec<f32> {
        row.iter()
            .enumerate()
            .map(|(j, x)| x * (expert + 1) as f32 * 0.01 + j as f32 * 1e-3)
            .collect()
    }

    #[test]
    fn the_transposed_router_and_the_sum_without_tests_give_the_same_bits_as_before_and_as_each_row_alone()
     {
        let (experts, width, rows, top_k) = (16, 32, 6, 4);
        let router = Tensor::new(experts, width, noise(experts * width, 7)).unwrap();
        let transposed = mesh_engine::exact::transpose(router.data(), experts, width);
        let hidden = Tensor::new(rows, width, noise(rows * width, 11)).unwrap();
        let provider = |groups: &[TokenGroup]| -> Result<Vec<Vec<f32>>> {
            Ok(groups
                .iter()
                .map(|g| {
                    g.tokens
                        .iter()
                        .flat_map(|&t| {
                            expert_output(g.expert, &hidden.data()[t * width..(t + 1) * width])
                        })
                        .collect()
                })
                .collect())
        };
        for normalization in [
            RoutingNormalization::SelectedSoftmax,
            RoutingNormalization::FullSoftmax,
        ] {
            let before =
                execute_sparse_tokens(&router, &hidden, top_k, normalization, 1 << 20, provider)
                    .unwrap();
            let after = execute_sparse_tokens_with(
                &router,
                Some(&transposed),
                &hidden,
                top_k,
                normalization,
                1 << 20,
                provider,
            )
            .unwrap();
            assert_eq!(before.len(), rows);
            for (token, (a, b)) in before.iter().zip(&after).enumerate() {
                let row = &hidden.data()[token * width..(token + 1) * width];
                let alone = execute_sparse_grouped_with(
                    &router,
                    Some(&transposed),
                    row,
                    top_k,
                    normalization,
                    1 << 20,
                    |ids, x| Ok(ids.iter().map(|&e| expert_output(e, x)).collect()),
                )
                .unwrap();
                for other in [b, &alone] {
                    assert_eq!(
                        a.routes
                            .iter()
                            .map(|r| (r.expert, r.weight.to_bits()))
                            .collect::<Vec<_>>(),
                        other
                            .routes
                            .iter()
                            .map(|r| (r.expert, r.weight.to_bits()))
                            .collect::<Vec<_>>(),
                        "routes of token {token}"
                    );
                    assert_eq!(
                        a.output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        other.output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "output of token {token}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_value_that_is_not_finite_or_a_result_of_another_size_still_fails() {
        let (experts, width) = (8, 16);
        let router = Tensor::new(experts, width, noise(experts * width, 3)).unwrap();
        let transposed = mesh_engine::exact::transpose(router.data(), experts, width);
        let hidden = Tensor::new(3, width, noise(3 * width, 5)).unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let failed = execute_sparse_tokens_with(
                &router,
                Some(&transposed),
                &hidden,
                2,
                RoutingNormalization::SelectedSoftmax,
                1 << 20,
                |groups| {
                    Ok(groups
                        .iter()
                        .map(|g| {
                            let mut out = vec![0.5_f32; g.tokens.len() * width];
                            out[width - 1] = bad;
                            out
                        })
                        .collect())
                },
            );
            assert!(failed.is_err(), "{bad}");
        }
        let short = execute_sparse_tokens_with(
            &router,
            Some(&transposed),
            &hidden,
            2,
            RoutingNormalization::SelectedSoftmax,
            1 << 20,
            |groups| Ok(groups.iter().map(|_| vec![0.5_f32; 1]).collect()),
        );
        assert!(short.is_err());
    }
}

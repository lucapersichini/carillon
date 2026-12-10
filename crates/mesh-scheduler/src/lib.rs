//! Bounded exact assignment to two independent sequential execution lanes.
//! Estimates are caller-supplied; this crate neither measures nor trusts peers.
use std::{error::Error, fmt, time::Duration};
pub const MAX_TASKS: usize = 16;
pub mod online;
pub mod placement;
pub mod refresh;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleError {
    InvalidTasks,
    Unavailable,
    Overflow,
    ZeroBandwidth,
}
impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scheduler: {self:?}")
    }
}
impl Error for ScheduleError {}

/// None excludes a lane (missing weights, insufficient admitted memory, or policy).
/// Eligibility is an explicit caller assertion, not remote resource verification.
#[derive(Debug, Clone, Copy)]
pub struct ExpertCost {
    pub expert: u32,
    pub local: Option<Duration>,
    pub remote: Option<Duration>,
}
#[derive(Default, Debug, Clone, Copy)]
pub struct Queues {
    pub local: Duration,
    pub remote: Duration,
}

/// RTT and transfer are incremental per invocation. Do not add a separately
/// measured total RPC duration to the same components a second time.
pub struct CostComponents {
    pub load: Duration,
    pub compute: Duration,
    pub rtt: Duration,
    pub transfer_bytes: u64,
    pub bytes_per_second: u64,
}
impl CostComponents {
    pub fn estimate(&self) -> Result<Duration, ScheduleError> {
        if self.bytes_per_second == 0 {
            return Err(ScheduleError::ZeroBandwidth);
        }
        let nanos =
            (self.transfer_bytes as u128 * 1_000_000_000).div_ceil(self.bytes_per_second as u128);
        let transfer =
            Duration::from_nanos(u64::try_from(nanos).map_err(|_| ScheduleError::Overflow)?);
        [self.load, self.compute, self.rtt]
            .into_iter()
            .try_fold(transfer, |sum, part| {
                sum.checked_add(part).ok_or(ScheduleError::Overflow)
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    remote: Vec<bool>,
    pub critical_path: Duration,
    pub local_finish: Duration,
    pub remote_finish: Duration,
}
impl Plan {
    pub fn remote(&self) -> &[bool] {
        &self.remote
    }
    pub fn remote_count(&self) -> usize {
        self.remote.iter().filter(|&&value| value).count()
    }
}

fn validate(tasks: &[ExpertCost]) -> Result<(), ScheduleError> {
    if tasks.is_empty()
        || tasks.len() > MAX_TASKS
        || tasks
            .iter()
            .enumerate()
            .any(|(i, t)| tasks[..i].iter().any(|other| other.expert == t.expert))
    {
        return Err(ScheduleError::InvalidTasks);
    }
    if tasks
        .iter()
        .any(|t| t.local.is_none() && t.remote.is_none())
    {
        return Err(ScheduleError::Unavailable);
    }
    Ok(())
}

/// Reprice an existing assignment using current costs and eligibility.
pub fn evaluate(
    tasks: &[ExpertCost],
    queues: Queues,
    remote: &[bool],
) -> Result<Plan, ScheduleError> {
    validate(tasks)?;
    if remote.len() != tasks.len() {
        return Err(ScheduleError::InvalidTasks);
    }
    let mut finish = [Duration::ZERO; 2];
    let mut used = [false; 2];
    for (task, &is_remote) in tasks.iter().zip(remote) {
        let lane = usize::from(is_remote);
        let cost = if is_remote { task.remote } else { task.local };
        let cost = cost.ok_or(ScheduleError::Unavailable)?;
        if !used[lane] {
            finish[lane] = if is_remote {
                queues.remote
            } else {
                queues.local
            };
            used[lane] = true;
        }
        finish[lane] = finish[lane]
            .checked_add(cost)
            .ok_or(ScheduleError::Overflow)?;
    }
    Ok(Plan {
        remote: remote.to_vec(),
        critical_path: finish[0].max(finish[1]),
        local_finish: finish[0],
        remote_finish: finish[1],
    })
}

/// At most 2^16 assignments. Each lane processes its chosen experts in route
/// order; unused lanes have finish zero and pay no queue delay. Ties prefer
/// fewer remote experts, then the lowest route-index bitmask. No global queues,
/// reservations or concurrency guarantees are provided beyond this plan.
pub fn plan(tasks: &[ExpertCost], queues: Queues) -> Result<Plan, ScheduleError> {
    validate(tasks)?;
    let mut best: Option<(Duration, u32, u32, Duration, Duration)> = None;
    for mask in 0..(1_u32 << tasks.len()) {
        let mut finish = [Duration::ZERO; 2];
        let mut used = [false; 2];
        let mut available = true;
        for (index, task) in tasks.iter().enumerate() {
            let lane = usize::from(mask & (1 << index) != 0);
            let Some(cost) = (if lane == 0 { task.local } else { task.remote }) else {
                available = false;
                break;
            };
            if !used[lane] {
                finish[lane] = if lane == 0 {
                    queues.local
                } else {
                    queues.remote
                };
                used[lane] = true;
            }
            let Some(sum) = finish[lane].checked_add(cost) else {
                available = false;
                break;
            };
            finish[lane] = sum;
        }
        if !available {
            continue;
        }
        let key = (
            finish[0].max(finish[1]),
            mask.count_ones(),
            mask,
            finish[0],
            finish[1],
        );
        if best.as_ref().is_none_or(|current| key < *current) {
            best = Some(key);
        }
    }
    let Some((critical_path, _, mask, local_finish, remote_finish)) = best else {
        return Err(ScheduleError::Overflow);
    };
    Ok(Plan {
        remote: (0..tasks.len()).map(|i| mask & (1 << i) != 0).collect(),
        critical_path,
        local_finish,
        remote_finish,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn task(id: u32, local: u64, remote: u64) -> ExpertCost {
        ExpertCost {
            expert: id,
            local: Some(Duration::from_millis(local)),
            remote: Some(Duration::from_millis(remote)),
        }
    }
    #[test]
    fn critical_path_can_prefer_more_total_work_than_individually_cheapest_choices() {
        let result = plan(&[task(0, 8, 10), task(1, 8, 10)], Queues::default()).unwrap();
        assert_eq!(result.remote(), &[true, false]);
        assert_eq!(result.critical_path, Duration::from_millis(10));
        // All-local has less summed work (16 vs 18), but finishes later (16 vs 10).
    }
    #[test]
    fn queues_and_unavailable_lanes_change_assignment() {
        let tasks = [task(0, 1, 4), task(1, 1, 4)];
        let result = plan(
            &tasks,
            Queues {
                local: Duration::from_secs(1),
                remote: Duration::ZERO,
            },
        )
        .unwrap();
        assert_eq!(result.remote(), &[true, true]);
        assert_eq!(result.local_finish, Duration::ZERO);
        let unavailable = ExpertCost {
            expert: 0,
            local: None,
            remote: Some(Duration::from_secs(2)),
        };
        assert_eq!(
            plan(&[unavailable], Queues::default()).unwrap().remote(),
            &[true]
        );
        assert_eq!(
            plan(
                &[ExpertCost {
                    remote: None,
                    ..unavailable
                }],
                Queues::default()
            )
            .unwrap_err(),
            ScheduleError::Unavailable
        );
    }
    #[test]
    fn invalid_tasks_and_overflow_are_bounded_errors() {
        assert_eq!(
            plan(&[], Queues::default()).unwrap_err(),
            ScheduleError::InvalidTasks
        );
        assert_eq!(
            plan(&[task(0, 1, 1); 17], Queues::default()).unwrap_err(),
            ScheduleError::InvalidTasks
        );
        assert_eq!(
            plan(&[task(0, 1, 1); 2], Queues::default()).unwrap_err(),
            ScheduleError::InvalidTasks
        );
        assert_eq!(
            plan(
                &[task(0, 1, 1)],
                Queues {
                    local: Duration::MAX,
                    remote: Duration::MAX
                }
            )
            .unwrap_err(),
            ScheduleError::Overflow
        );
        assert_eq!(
            plan(&[task(0, 0, 0)], Queues::default())
                .unwrap()
                .remote_count(),
            0
        );
    }
    #[test]
    fn transfer_rounding_and_checked_components() {
        let mut parts = CostComponents {
            load: Duration::from_millis(2),
            compute: Duration::from_millis(3),
            rtt: Duration::from_millis(4),
            transfer_bytes: 1,
            bytes_per_second: 3,
        };
        assert_eq!(parts.estimate().unwrap(), Duration::from_nanos(342_333_334));
        parts.bytes_per_second = 0;
        assert_eq!(parts.estimate().unwrap_err(), ScheduleError::ZeroBandwidth);
        parts.bytes_per_second = 1;
        parts.compute = Duration::MAX;
        assert_eq!(parts.estimate().unwrap_err(), ScheduleError::Overflow);
    }
}

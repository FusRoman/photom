use crate::{
    constants::ARCSEC_TO_RAD,
    observation_dataset::{ObsDataset, index::ObsMapIndex, observation::Observation},
    observer::{
        dataset::ObserverId,
        error_model::{ObsErrorModel, get_bias_rms},
    },
};

impl ObsDataset {
    /// Set the astrometric error model used for MPC observatory initialisation.
    /// This method allows changing the error model after the dataset has been constructed,
    /// which will affect the accuracies assigned to MPC-coded observers when the MPC table is loaded.
    ///
    /// Note that if the MPC table has already been initialised,
    /// changing the error model will not retroactively update the observer accuracies;
    /// the new error model will only take effect on the first call to `mpc_observers()`
    /// if the MPC table has not yet been loaded.
    ///
    /// # Arguments
    ///
    /// - `error_model` — the new [`ObsErrorModel`] to use for MPC observatory initialisation.
    pub fn set_error_model(&mut self, error_model: ObsErrorModel) {
        self.observer_dataset.mpc_error_model = Some(error_model);
    }

    /// Consume `self`, attach an astrometric error model, and return the updated dataset.
    ///
    /// This is the chainable counterpart of [`ObsDataset::set_error_model`]:
    /// it allows the error model to be set in a builder-style pipeline without
    /// requiring a separate `let mut` binding.
    ///
    /// # Arguments
    ///
    /// - `error_model` — the [`ObsErrorModel`] variant to store in the dataset.
    ///
    /// # Returns
    ///
    /// The same dataset with the error model set.
    pub fn with_error_model(mut self, error_model: ObsErrorModel) -> Self {
        self.observer_dataset.mpc_error_model = Some(error_model);
        self
    }

    /// Get a reference to the currently attached astrometric error model, if any.
    ///
    /// # Returns
    ///
    /// - `Some(&ObsErrorModel)` if an error model is attached to the dataset,
    /// - `None` if no error model is attached.
    pub fn get_error_model(&self) -> Option<&ObsErrorModel> {
        self.observer_dataset.mpc_error_model.as_ref()
    }
}

pub trait ModelCorrection {
    /// Apply the stored astrometric error model to each observation's uncertainties.
    ///
    /// For every observation whose observer is identified by an MPC code, the
    /// method looks up the RMS values `(rms_ra, rms_dec)` from the model data
    /// and replaces the stored uncertainties with the element-wise maximum of
    /// the existing value and the model-derived value:
    ///
    /// $$
    /// \sigma_\alpha = \max\!\left(\sigma_{\alpha,\text{fmt}},\;
    ///     \frac{\sigma_{\alpha,\text{model}}}{\cos\delta}\right), \qquad
    /// \sigma_\delta = \max\!\left(\sigma_{\delta,\text{fmt}},\;
    ///     \sigma_{\delta,\text{model}}\right)
    /// $$
    ///
    /// where $\sigma_{\alpha,\text{model}}$ and $\sigma_{\delta,\text{model}}$
    /// are the model RMS values converted to radians, and $\delta$ is the
    /// declination of the observation.
    ///
    /// Observations with no MPC observer, or whose code is not found in the
    /// model, are left unchanged.
    ///
    /// If no error model is stored in the dataset, or the model file cannot be
    /// read, `self` is returned unmodified.
    ///
    /// # Note
    ///
    /// The catalog code used for the model lookup is always `"c"`.  Per-site
    /// catalog-code handling is not yet implemented.
    ///
    /// # Returns
    ///
    /// The updated dataset with corrected observation uncertainties.
    fn apply_model_errors(self) -> Self;

    /// Apply a batch RMS correction to the astrometric uncertainties of each observation.
    ///
    /// Astrometric errors of several observations of the **same object** taken in
    /// quick succession from the **same site** are strongly correlated: they
    /// share the same field, the same astrometric plate solution and the same
    /// reference stars. Treating such observations as statistically independent
    /// overstates the amount of information they carry. This method compensates
    /// for that by inflating the reported `ra_error` and `dec_error` of every
    /// observation in a batch by a factor derived from the batch size.
    ///
    /// ### Grouping
    ///
    /// Batches are formed **within a single trajectory** — never across
    /// trajectories. Two observations belong to the same batch if and only if
    /// all of the following hold:
    ///
    /// - they belong to the **same trajectory** (same key in the trajectory
    ///   index), **and**
    /// - they share the same `observer` identity, **and**
    /// - once the trajectory's observations are ordered by epoch, the time gap
    ///   between the two consecutive observations is not greater than `gap_max`.
    ///
    /// The batch size `n` used in the correction factor is therefore the number
    /// of observations *of that one object*, from one site, within one
    /// `gap_max` window. It does **not** depend on how many unrelated
    /// trajectories happen to be loaded in the same dataset, nor on how many
    /// other observations the site recorded in the same night.
    ///
    /// An observation that is listed under more than one trajectory (for example
    /// when trajectories are competing linkage hypotheses) is assigned to a
    /// single batch and corrected exactly once.
    ///
    /// ### Duplicate detections
    ///
    /// Upstream linkage pipelines sometimes materialize the *same* physical
    /// detection as several distinct rows — for example one row per competing
    /// trajectory hypothesis, instead of one row referenced by several
    /// trajectories. Such rows are bit-identical on `observer`, `mjd_tt`, and
    /// the reported RA/Dec and errors. The batch size `n` counts these as a
    /// **single** detection, so the correction factor reflects the number of
    /// genuinely independent measurements rather than how many times the same
    /// detection happens to appear in the input. Every row of a duplicated
    /// detection is still corrected — all of them receive the same factor.
    ///
    /// ### Fallback when no trajectory index is present
    ///
    /// The correction requires the trajectory index (`traj_id`) to know which
    /// observations belong to the same object. When the dataset was built
    /// without it, that information is unavailable and there is no safe way to
    /// form batches: every observation is treated as its own batch of size 1,
    /// which makes the correction a **no-op** (factor `sqrt(1) = 1`). Attach a
    /// trajectory index at ingestion time to enable the correction.
    ///
    /// ### Correction factor
    ///
    /// For a batch of size $n$:
    ///
    /// | Model    | Condition | Factor                   |
    /// |----------|-----------|--------------------------|
    /// | `FCCT14` | any $n$   | $\sqrt{n}$               |
    /// | `VFCC17` | $n \geq 5$| $\sqrt{n \times 0.25}$   |
    /// | `VFCC17` | $n < 5$   | $\sqrt{n}$               |
    ///
    /// The `VFCC17` branch encodes the fact that the correlation saturates:
    /// beyond a handful of observations, adding more does not keep reducing the
    /// effective information proportionally.
    ///
    /// Both `ra_error` and `dec_error` are multiplied by the same factor:
    ///
    /// $$\sigma' = \sigma \times \text{factor}(n)$$
    ///
    /// A batch of size 1 always yields factor 1 and leaves its observation
    /// untouched.
    ///
    /// # Arguments
    ///
    /// - `gap_max` – Maximum time gap (days) between two consecutive observations
    ///   of the same object and observer for them to be considered part of the
    ///   same batch. A typical value is $8/24 \approx 0.333$ days (8 hours).
    ///
    /// # Returns
    ///
    /// The dataset with corrected uncertainties. Consumed by value and returned
    /// by value (builder pattern).
    ///
    /// If no error model is attached to the dataset, `self` is returned unmodified.
    /// Attach an error model first via `with_error_model` or `set_error_model`.
    ///
    /// # Notes
    ///
    /// - The internal observation order is **not** modified. Grouping is performed
    ///   on a sorted index without mutating the observation vector.
    /// - Time comparisons are based on Modified Julian Date in Terrestrial Time
    ///   (`MJD TT`). Uncertainties are expressed in **radians**.
    fn apply_batch_rms_correction(self, gap_max: f64) -> ObsDataset;
}

/// Bit-exact identity key for detecting duplicate observation rows that
/// represent the same physical detection (e.g. the same alert re-ingested
/// once per competing trajectory hypothesis), as opposed to genuinely
/// distinct observations that happen to share an epoch.
///
/// # Arguments
///
/// - `obs` — the observation to derive a key for.
///
/// # Returns
///
/// A hashable, orderable key equal for two observations if and only if
/// their `observer`, `mjd_tt`, RA, Dec, and RA/Dec errors are identical
/// bit-for-bit.
fn detection_identity(obs: &Observation) -> (Option<ObserverId>, u64, u64, u64, u64, u64) {
    (
        obs.observer,
        obs.mjd_tt.to_bits(),
        obs.equ_coord.ra.to_bits(),
        obs.equ_coord.dec.to_bits(),
        obs.equ_coord.ra_error.to_bits(),
        obs.equ_coord.dec_error.to_bits(),
    )
}

/// Correction factor of a batch of `n` distinct detections under `error_model`.
///
/// See [`ModelCorrection::apply_batch_rms_correction`] for the table of
/// factors: $\sqrt{n}$, or $\sqrt{n / 4}$ under `VFCC17` for $n \geq 5$.
/// A batch of one detection (or none) has factor 1.
///
/// # Arguments
///
/// - `error_model` — the astrometric error model.
/// - `n` — number of distinct detections in the batch.
///
/// # Returns
///
/// The factor applied to both `ra_error` and `dec_error`.
pub fn batch_rms_factor(error_model: ObsErrorModel, n: usize) -> f64 {
    match error_model {
        ObsErrorModel::VFCC17 if n >= 5 => (n as f64 * 0.25).sqrt(),
        _ => (n.max(1) as f64).sqrt(),
    }
}

/// Batch RMS correction factors of the observations of **one object**.
///
/// The slice-level form of [`ModelCorrection::apply_batch_rms_correction`],
/// for observations that do not sit in one dataset with a trajectory index
/// (for instance the detections of one object spread over the per-night
/// datasets of a survey stream). All of `observations` are taken as one
/// object: batches are formed by observer and by `gap_max`, and duplicate
/// rows of one detection count once, exactly as in the dataset method.
///
/// # Arguments
///
/// - `observations` — the observations of one object, in any order.
/// - `error_model` — the astrometric error model giving the factor.
/// - `gap_max` — maximum time gap (days) between two consecutive observations
///   of one batch.
///
/// # Returns
///
/// The factor of each observation, in the order of `observations`. Multiply
/// both `ra_error` and `dec_error` by it, or use [`batch_rms_corrected`].
pub fn batch_rms_factors(
    observations: &[&Observation],
    error_model: ObsErrorModel,
    gap_max: f64,
) -> Vec<f64> {
    let mut order: Vec<usize> = (0..observations.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let (oa, ob) = (observations[a], observations[b]);
        oa.observer
            .cmp(&ob.observer)
            .then_with(|| oa.mjd_tt.total_cmp(&ob.mjd_tt))
    });

    let mut factors = vec![1.0; observations.len()];
    let mut batch_start = 0usize;
    for j in 1..=order.len() {
        let boundary = j == order.len() || {
            let prev = observations[order[j - 1]];
            let curr = observations[order[j]];
            prev.observer != curr.observer || (curr.mjd_tt - prev.mjd_tt) > gap_max
        };
        if !boundary {
            continue;
        }
        let batch = &order[batch_start..j];
        batch_start = j;

        // Count distinct physical detections, not raw rows (see "Duplicate
        // detections" in `apply_batch_rms_correction`).
        let mut keys: Vec<_> = batch
            .iter()
            .map(|&k| detection_identity(observations[k]))
            .collect();
        keys.sort_unstable();
        keys.dedup();

        let factor = batch_rms_factor(error_model, keys.len());
        for &k in batch {
            factors[k] = factor;
        }
    }
    factors
}

/// Copies of the observations of **one object** with batch-corrected
/// uncertainties.
///
/// [`batch_rms_factors`] applied to copies: each copy has its `ra_error` and
/// `dec_error` multiplied by its factor; everything else is unchanged. The
/// originals are left untouched, so the same detection can be fitted in
/// several hypotheses with different batch contexts.
///
/// # Arguments
///
/// See [`batch_rms_factors`].
///
/// # Returns
///
/// The corrected copies, in the order of `observations`.
pub fn batch_rms_corrected(
    observations: &[&Observation],
    error_model: ObsErrorModel,
    gap_max: f64,
) -> Vec<Observation> {
    observations
        .iter()
        .zip(batch_rms_factors(observations, error_model, gap_max))
        .map(|(&obs, factor)| {
            let mut corrected = obs.clone();
            corrected.equ_coord.ra_error *= factor;
            corrected.equ_coord.dec_error *= factor;
            corrected
        })
        .collect()
}

impl ModelCorrection for ObsDataset {
    fn apply_model_errors(mut self) -> Self {
        let model_data = match &self.observer_dataset.mpc_error_model {
            Some(em) => match em.read_error_model_file() {
                Ok(data) => data,
                Err(_) => return self,
            },
            None => return self,
        };

        for obs in &mut self.observations {
            let mpc_code = match obs.observer {
                Some(ObserverId::MpcCode(code)) => code,
                _ => continue,
            };

            if let Some((rms_ra, rms_dec)) = get_bias_rms(&model_data, mpc_code, "c") {
                let cos_dec = obs.equ_coord.dec.cos();

                let model_ra_rad = rms_ra as f64 * ARCSEC_TO_RAD / cos_dec;
                let model_dec_rad = rms_dec as f64 * ARCSEC_TO_RAD;

                obs.equ_coord.ra_error = obs.equ_coord.ra_error.max(model_ra_rad);
                obs.equ_coord.dec_error = obs.equ_coord.dec_error.max(model_dec_rad);
            }
        }

        self
    }

    fn apply_batch_rms_correction(mut self, gap_max: f64) -> Self {
        let error_model = match self.observer_dataset.mpc_error_model {
            Some(em) => em,
            None => return self,
        };

        let n_obs = self.observations.len();
        if n_obs == 0 {
            return self;
        }

        // The correction needs to know which observations belong to the same
        // object. Without a trajectory index that information is missing, so
        // batching cannot be done safely and the method degrades to a no-op.
        let Some(traj_map) = self.index.obs_index_by_trajectory.as_ref() else {
            return self;
        };

        // ── Assign every observation to a correlation group ──────────────────
        //
        // A "group" is the set of observations that are *allowed* to share a
        // batch, i.e. the observations of one trajectory. Batches are then
        // formed strictly inside a group by the (observer, gap_max) rule; they
        // never straddle a group boundary.
        //
        // Group ids in `[0, n_obs)` are singleton groups (one per observation);
        // an observation keeps its singleton id unless the trajectory index
        // places it in a shared group. Shared group ids start at `n_obs` so
        // they can never collide with a singleton id. An observation listed
        // under several trajectories keeps the last shared id written and is
        // consequently corrected exactly once.
        let mut group_of: Vec<usize> = (0..n_obs).collect();
        for (traj_rank, entry) in traj_map.values().enumerate() {
            let group_id = n_obs + traj_rank;
            match entry {
                ObsMapIndex::Contiguous { start, end } => {
                    for slot in &mut group_of[*start..*end] {
                        *slot = group_id;
                    }
                }
                ObsMapIndex::Split(indices) => {
                    for &idx in indices {
                        group_of[idx] = group_id;
                    }
                }
            }
        }

        // Every group (one trajectory, or one singleton) is a contiguous run of
        // `sorted_indices`; each run is corrected by `batch_rms_factors`, the
        // same pure function as the slice-level API, so both paths agree by
        // construction.
        let mut sorted_indices: Vec<usize> = (0..n_obs).collect();
        sorted_indices.sort_unstable_by_key(|&idx| group_of[idx]);

        let mut group_start = 0usize;
        for j in 1..=n_obs {
            let boundary =
                j == n_obs || group_of[sorted_indices[j - 1]] != group_of[sorted_indices[j]];
            if !boundary {
                continue;
            }
            let run = &sorted_indices[group_start..j];
            group_start = j;
            if run.len() < 2 {
                continue;
            }
            let group: Vec<&Observation> = run.iter().map(|&idx| &self.observations[idx]).collect();
            let factors = batch_rms_factors(&group, error_model, gap_max);
            for (&idx, factor) in run.iter().zip(factors) {
                // Size-1 batches (factor 1) are the overwhelming majority once
                // grouping is per-object: skip their write-back.
                if factor != 1.0 {
                    self.observations[idx].equ_coord.ra_error *= factor;
                    self.observations[idx].equ_coord.dec_error *= factor;
                }
            }
        }

        self
    }
}

#[cfg(test)]
mod test_batch_rms_correction {
    use approx::assert_ulps_eq;
    use proptest::prelude::*;

    use super::*;
    use crate::{
        TrajId,
        coordinates::equatorial::EquCoord,
        observation_dataset::{
            ObsDataset,
            index::{ObsMapIndex, TrajIndexMap},
            observation::ObservationInput,
        },
        observer::{dataset::ObserverId, error_model::ObsErrorModel},
        photometry::{Filter, Photometry},
    };

    fn make_photometry() -> Photometry {
        Photometry {
            magnitude: 15.0,
            error: 0.1,
            filter: Filter::String("V".into()),
        }
    }

    /// Build a minimal `ObservationInput` with the given `id`, observer, and MJD.
    ///
    /// `id` must be unique across observations in the same dataset.
    fn obs(id: u64, observer: Option<ObserverId>, time: f64) -> ObservationInput {
        ObservationInput {
            id,
            equ_coord: EquCoord::new(1.0, 1e-6, 0.5, 2e-6),
            photometry: make_photometry(),
            mjd_tt: time,
            observer,
        }
    }

    /// Wrap a `Vec<ObservationInput>` into an owned `ObsDataset` in which **all**
    /// observations belong to a single trajectory.
    ///
    /// `apply_batch_rms_correction` only forms batches inside a trajectory, so a
    /// trajectory index is required for it to do anything. Placing every
    /// observation in one trajectory isolates the observer/`gap_max` batching
    /// logic, which is what most tests in this module exercise.
    fn dataset(observations: Vec<ObservationInput>) -> ObsDataset {
        let all_indices: Vec<usize> = (0..observations.len()).collect();
        let mut traj_map = TrajIndexMap::new();
        traj_map.insert(TrajId::Int(0), ObsMapIndex::Split(all_indices));
        ObsDataset::new(observations, vec![], None, None, Some(traj_map))
    }

    /// Wrap a `Vec<ObservationInput>` into an `ObsDataset` **without** a
    /// trajectory index, used to exercise the documented no-op fallback.
    fn dataset_no_traj_index(observations: Vec<ObservationInput>) -> ObsDataset {
        ObsDataset::new(observations, vec![], None, None, None)
    }

    /// Wrap a `Vec<ObservationInput>` into an `ObsDataset` whose trajectory index
    /// is built from an explicit `(TrajId, observation positions)` mapping.
    ///
    /// Positions are zero-based indices into `observations`.
    fn dataset_with_trajectories(
        observations: Vec<ObservationInput>,
        trajectories: &[(u32, &[usize])],
    ) -> ObsDataset {
        let mut traj_map = TrajIndexMap::new();
        for (traj_id, indices) in trajectories {
            traj_map.insert(TrajId::Int(*traj_id), ObsMapIndex::Split(indices.to_vec()));
        }
        ObsDataset::new(observations, vec![], None, None, Some(traj_map))
    }

    #[test]
    fn test_single_batch_vfcc17_large() {
        let base_time = 59000.0;
        let observer = Some(ObserverId::MpcCode(*b"A01"));
        let ds = dataset(vec![
            obs(0, observer, base_time),
            obs(1, observer, base_time + 0.01),
            obs(2, observer, base_time + 0.02),
            obs(3, observer, base_time + 0.03),
            obs(4, observer, base_time + 0.04), // n = 5
        ]);

        let corrected = ds
            .with_error_model(ObsErrorModel::VFCC17)
            .apply_batch_rms_correction(8.0 / 24.0);

        let factor = (5.0_f64 * 0.25_f64).sqrt();
        for ob in corrected.iter_observations() {
            assert_ulps_eq!(ob.equ_coord().ra_error, 1e-6 * factor, max_ulps = 2);
            assert_ulps_eq!(ob.equ_coord().dec_error, 2e-6 * factor, max_ulps = 2);
        }
    }

    #[test]
    fn test_single_batch_small_n() {
        let base_time = 59000.0;
        let observer = Some(ObserverId::MpcCode(*b"B01"));
        let ds = dataset(vec![
            obs(0, observer, base_time),
            obs(1, observer, base_time + 0.01), // n = 2
        ]);

        let corrected = ds
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        let factor = (2.0f64).sqrt();
        for ob in corrected.iter_observations() {
            assert_ulps_eq!(ob.equ_coord().ra_error, 1e-6 * factor, max_ulps = 2);
            assert_ulps_eq!(ob.equ_coord().dec_error, 2e-6 * factor, max_ulps = 2);
        }
    }

    #[test]
    fn test_multiple_batches_same_observer() {
        let base_time = 59000.0;
        let observer = Some(ObserverId::MpcCode(*b"C01"));
        let ds = dataset(vec![
            obs(0, observer, base_time),
            obs(1, observer, base_time + 0.01), // batch 1 (n = 2)
            obs(2, observer, base_time + 1.0),  // isolated, batch 2 (n = 1)
        ]);

        let corrected = ds
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        let factor1 = (2.0f64).sqrt();
        let factor2 = 1.0;
        let obs: Vec<_> = corrected.iter_observations().collect();

        assert_ulps_eq!(obs[0].equ_coord().ra_error, 1e-6 * factor1, max_ulps = 2);
        assert_ulps_eq!(obs[1].equ_coord().ra_error, 1e-6 * factor1, max_ulps = 2);
        assert_ulps_eq!(obs[2].equ_coord().ra_error, 1e-6 * factor2, max_ulps = 2);
    }

    #[test]
    fn test_different_observers_are_not_grouped() {
        let base_time = 59000.0;
        let ds = dataset(vec![
            obs(0, Some(ObserverId::MpcCode(*b"D01")), base_time),
            obs(1, Some(ObserverId::MpcCode(*b"D02")), base_time + 0.01),
            obs(2, Some(ObserverId::MpcCode(*b"D03")), base_time + 0.02),
        ]);

        let corrected = ds
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        for ob in corrected.iter_observations() {
            assert_ulps_eq!(ob.equ_coord().ra_error, 1e-6, max_ulps = 2);
            assert_ulps_eq!(ob.equ_coord().dec_error, 2e-6, max_ulps = 2);
        }
    }

    #[test]
    fn test_batch_gaps_exceed_gapmax() {
        let observer = Some(ObserverId::MpcCode(*b"E01"));
        let ds = dataset(vec![
            obs(0, observer, 59000.0),
            obs(1, observer, 59001.0), // > 8h => separate
        ]);

        let corrected = ds
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        for ob in corrected.iter_observations() {
            assert_ulps_eq!(ob.equ_coord().ra_error, 1e-6, max_ulps = 2);
            assert_ulps_eq!(ob.equ_coord().dec_error, 2e-6, max_ulps = 2);
        }
    }

    // ── per-object grouping (regression tests for the batch-size bug) ─────────

    /// Return the `ra_error` of every observation, keyed by observation id.
    fn ra_errors_by_id(ds: &ObsDataset) -> std::collections::HashMap<u64, f64> {
        ds.iter_observations()
            .map(|ob| (*ob.id(), ob.equ_coord().ra_error))
            .collect()
    }

    /// The inflation factor applied to a trajectory must depend only on that
    /// trajectory's own observations, never on how many unrelated trajectories
    /// share the dataset.
    ///
    /// The same object is corrected first on its own, then buried among 200
    /// other trajectories all observed by the same site on the same night. Its
    /// corrected errors must come out identical in both runs.
    #[test]
    fn batch_inflation_does_not_depend_on_dataset_size() {
        let observer = Some(ObserverId::MpcCode(*b"Z01"));
        let base = 59000.0;

        // Target object: 3 observations, one night, one site.
        let target = || {
            vec![
                obs(0, observer, base),
                obs(1, observer, base + 0.01),
                obs(2, observer, base + 0.02),
            ]
        };

        // Run 1: the object alone.
        let small = dataset_with_trajectories(target(), &[(0, &[0, 1, 2])])
            .with_error_model(ObsErrorModel::VFCC17)
            .apply_batch_rms_correction(8.0 / 24.0);

        // Run 2: the same object plus 200 other trajectories, 4 observations
        // each, interleaved in time and all from the same site and night.
        let n_other = 200;
        let mut all = target();
        let mut trajectories: Vec<(u32, Vec<usize>)> = vec![(0, vec![0, 1, 2])];
        let mut next_id = 3u64;
        for t in 0..n_other {
            let mut idx = Vec::new();
            for k in 0..4 {
                idx.push(all.len());
                all.push(obs(
                    next_id,
                    observer,
                    base + 0.001 * (t as f64) + 0.0001 * (k as f64),
                ));
                next_id += 1;
            }
            trajectories.push((t as u32 + 1, idx));
        }
        let traj_refs: Vec<(u32, &[usize])> = trajectories
            .iter()
            .map(|(id, v)| (*id, v.as_slice()))
            .collect();
        let large = dataset_with_trajectories(all, &traj_refs)
            .with_error_model(ObsErrorModel::VFCC17)
            .apply_batch_rms_correction(8.0 / 24.0);

        let small_err = ra_errors_by_id(&small);
        let large_err = ra_errors_by_id(&large);

        // n = 3 < 5 → factor sqrt(3) in both runs.
        let expected = 1e-6 * (3.0_f64).sqrt();
        for id in [0, 1, 2] {
            assert_ulps_eq!(small_err[&id], expected, max_ulps = 2);
            assert_ulps_eq!(large_err[&id], expected, max_ulps = 2);
            assert_ulps_eq!(small_err[&id], large_err[&id], max_ulps = 2);
        }
    }

    /// For an object observed `n` times from one site within one night, the
    /// factor must be exactly `sqrt(n)` (n < 5) or `sqrt(n / 4)` (n >= 5, under
    /// VFCC17), independent of the rest of the dataset.
    #[test]
    fn factor_equals_sqrt_of_same_object_count() {
        let observer = Some(ObserverId::MpcCode(*b"Z02"));
        let base = 59000.0;

        for n in 1usize..=8 {
            // The object under test.
            let mut observations: Vec<ObservationInput> = (0..n)
                .map(|k| obs(k as u64, observer, base + 0.005 * k as f64))
                .collect();
            let target_idx: Vec<usize> = (0..n).collect();

            // A second, unrelated object with many observations the same night.
            let other_start = observations.len();
            for k in 0..20 {
                observations.push(obs(1000 + k as u64, observer, base + 0.005 * k as f64));
            }
            let other_idx: Vec<usize> = (other_start..observations.len()).collect();

            let corrected =
                dataset_with_trajectories(observations, &[(0, &target_idx), (1, &other_idx)])
                    .with_error_model(ObsErrorModel::VFCC17)
                    .apply_batch_rms_correction(8.0 / 24.0);

            let expected_factor = if n >= 5 {
                (n as f64 * 0.25).sqrt()
            } else {
                (n as f64).sqrt()
            };
            let err = ra_errors_by_id(&corrected);
            for k in 0..n as u64 {
                assert_ulps_eq!(err[&k], 1e-6 * expected_factor, max_ulps = 2);
            }
        }
    }

    /// Two observations of the *same* object from the same site, but far apart
    /// in time, must not share a batch: the `gap_max` split still applies inside
    /// a trajectory.
    #[test]
    fn gap_split_applies_within_a_trajectory() {
        let observer = Some(ObserverId::MpcCode(*b"Z03"));
        let ds = dataset_with_trajectories(
            vec![
                obs(0, observer, 59000.0),
                obs(1, observer, 59000.1), // same night → batch with id 0
                obs(2, observer, 59002.0), // > gap_max later → its own batch
            ],
            &[(0, &[0, 1, 2])],
        );

        let corrected = ds
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        let err = ra_errors_by_id(&corrected);
        assert_ulps_eq!(err[&0], 1e-6 * (2.0_f64).sqrt(), max_ulps = 2);
        assert_ulps_eq!(err[&1], 1e-6 * (2.0_f64).sqrt(), max_ulps = 2);
        assert_ulps_eq!(err[&2], 1e-6, max_ulps = 2);
    }

    /// Observations of one object taken from two different sites in the same
    /// night are batched per site, not merged.
    #[test]
    fn distinct_observers_within_a_trajectory_are_not_merged() {
        let obs_a = Some(ObserverId::MpcCode(*b"Z04"));
        let obs_b = Some(ObserverId::MpcCode(*b"Z05"));
        let ds = dataset_with_trajectories(
            vec![
                obs(0, obs_a, 59000.00),
                obs(1, obs_a, 59000.01),
                obs(2, obs_a, 59000.02), // site A: batch of 3
                obs(3, obs_b, 59000.03),
                obs(4, obs_b, 59000.04), // site B: batch of 2
            ],
            &[(0, &[0, 1, 2, 3, 4])],
        );

        let corrected = ds
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        let err = ra_errors_by_id(&corrected);
        for id in [0, 1, 2] {
            assert_ulps_eq!(err[&id], 1e-6 * (3.0_f64).sqrt(), max_ulps = 2);
        }
        for id in [3, 4] {
            assert_ulps_eq!(err[&id], 1e-6 * (2.0_f64).sqrt(), max_ulps = 2);
        }
    }

    /// An observation listed under two trajectories is corrected exactly once
    /// (single multiplication by the factor of one batch, not both).
    #[test]
    fn observation_in_two_trajectories_is_corrected_once() {
        let observer = Some(ObserverId::MpcCode(*b"Z06"));
        // Observation 2 is shared between trajectory 0 and trajectory 1.
        let ds = dataset_with_trajectories(
            vec![
                obs(0, observer, 59000.00),
                obs(1, observer, 59000.01),
                obs(2, observer, 59000.02), // shared
                obs(3, observer, 59000.03),
            ],
            &[(0, &[0, 1, 2]), (1, &[2, 3])],
        );

        let corrected = ds
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        let err = ra_errors_by_id(&corrected);
        // Whichever single group obs 2 lands in, its error is 1e-6 times the
        // sqrt of that group's size (2 or 3): never the product of both.
        let f2 = (2.0_f64).sqrt();
        let f3 = (3.0_f64).sqrt();
        assert!(
            (err[&2] - 1e-6 * f2).abs() < 1e-14 || (err[&2] - 1e-6 * f3).abs() < 1e-14,
            "obs 2 corrected more than once: {}",
            err[&2]
        );
    }

    /// Without a trajectory index the correction cannot identify same-object
    /// batches and must degrade to a no-op, even for many same-site
    /// observations packed into one night.
    #[test]
    fn no_trajectory_index_is_a_noop() {
        let observer = Some(ObserverId::MpcCode(*b"Z07"));
        let observations: Vec<ObservationInput> = (0..50)
            .map(|k| obs(k, observer, 59000.0 + 0.001 * k as f64))
            .collect();

        let corrected = dataset_no_traj_index(observations)
            .with_error_model(ObsErrorModel::VFCC17)
            .apply_batch_rms_correction(8.0 / 24.0);

        for ob in corrected.iter_observations() {
            assert_ulps_eq!(ob.equ_coord().ra_error, 1e-6, max_ulps = 2);
            assert_ulps_eq!(ob.equ_coord().dec_error, 2e-6, max_ulps = 2);
        }
    }

    // ── duplicate-detection deduplication (regression tests) ──────────────────

    /// A batch containing duplicate rows of the same detection must be sized
    /// by distinct detections, not raw rows: observation 0 duplicated 5 times
    /// (bit-identical, distinct ids) plus 2 genuinely distinct observations is
    /// 3 detections (0 and its 5 copies count as one), not 8 rows.
    ///
    /// Every row derived from the duplicated detection — the original and all
    /// 5 copies — must still receive the exact same corrected error, since
    /// each one feeds its own downstream trajectory hypothesis.
    #[test]
    fn duplicate_rows_are_counted_once_in_batch_size() {
        let observer = Some(ObserverId::MpcCode(*b"K01"));
        let base = 59000.0;

        // Observation 0, duplicated 5 times with distinct ids (ids 10..=14),
        // bit-identical to observation 0 otherwise.
        let mut observations = vec![
            obs(0, observer, base),
            obs(1, observer, base + 0.01),
            obs(2, observer, base + 0.02),
        ];
        let duplicate_ids: Vec<u64> = (10..15).collect();
        for &id in &duplicate_ids {
            observations.push(obs(id, observer, base));
        }

        let corrected = dataset(observations)
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        // 3 distinct detections: {0, 10..=14} counted once, plus 1, plus 2.
        let expected = 1e-6 * (3.0_f64).sqrt();
        let err = ra_errors_by_id(&corrected);
        for id in [0u64, 1, 2] {
            assert_ulps_eq!(err[&id], expected, max_ulps = 2);
        }
        for &id in &duplicate_ids {
            assert_ulps_eq!(err[&id], expected, max_ulps = 2);
            assert_ulps_eq!(err[&id], err[&0], max_ulps = 2);
        }
    }

    /// Two observations sharing the exact same `mjd_tt` (e.g. two distinct
    /// sources detected in the same visit) but different RA/Dec must NOT be
    /// treated as duplicates of one detection: `mjd_tt` equality alone is not
    /// sufficient grounds for deduplication.
    #[test]
    fn same_epoch_different_position_is_not_a_duplicate() {
        let observer = Some(ObserverId::MpcCode(*b"K02"));
        let time = 59000.0;

        let observations = vec![
            obs_with_errors(0, observer, time, 0.5, 1e-6, 0.3, 2e-6),
            obs_with_errors(1, observer, time, 0.6, 1e-6, 0.3, 2e-6), // same time, different ra
        ];

        let corrected = dataset(observations)
            .with_error_model(ObsErrorModel::FCCT14)
            .apply_batch_rms_correction(8.0 / 24.0);

        // n = 2 distinct detections sharing an epoch, factor sqrt(2).
        let expected = 1e-6 * (2.0_f64).sqrt();
        let err = ra_errors_by_id(&corrected);
        assert_ulps_eq!(err[&0], expected, max_ulps = 2);
        assert_ulps_eq!(err[&1], expected, max_ulps = 2);
    }

    /// `detection_identity` is the pure function backing the deduplication:
    /// identical content (ignoring `id`) must produce the same key, and a
    /// difference on any single field (observer, time, ra, dec, or either
    /// error) must change it.
    #[test]
    fn detection_identity_ignores_id_but_distinguishes_content() {
        let observer_a = Some(ObserverId::MpcCode(*b"K03"));
        let observer_b = Some(ObserverId::MpcCode(*b"K04"));
        let base = obs_with_errors(0, observer_a, 59000.0, 0.5, 1e-6, 0.3, 2e-6);
        let same_content_other_id = obs_with_errors(99, observer_a, 59000.0, 0.5, 1e-6, 0.3, 2e-6);

        let ds = dataset(vec![base.clone(), same_content_other_id.clone()]);
        let mut iter = ds.iter_observations();
        let obs_a = iter.next().unwrap();
        let obs_b = iter.next().unwrap();

        let key_a = detection_identity(obs_a);
        let key_b = detection_identity(obs_b);
        assert_eq!(
            key_a, key_b,
            "identical content with different id must share a key"
        );

        let variants: Vec<ObservationInput> = vec![
            obs_with_errors(1, observer_b, 59000.0, 0.5, 1e-6, 0.3, 2e-6), // observer differs
            obs_with_errors(2, observer_a, 59000.1, 0.5, 1e-6, 0.3, 2e-6), // time differs
            obs_with_errors(3, observer_a, 59000.0, 0.51, 1e-6, 0.3, 2e-6), // ra differs
            obs_with_errors(4, observer_a, 59000.0, 0.5, 1e-6, 0.31, 2e-6), // dec differs
            obs_with_errors(5, observer_a, 59000.0, 0.5, 1.1e-6, 0.3, 2e-6), // ra_error differs
            obs_with_errors(6, observer_a, 59000.0, 0.5, 1e-6, 0.3, 2.1e-6), // dec_error differs
        ];
        for variant in variants {
            let ds = dataset(vec![base.clone(), variant]);
            let mut iter = ds.iter_observations();
            let a = detection_identity(iter.next().unwrap());
            let b = detection_identity(iter.next().unwrap());
            assert_ne!(
                a, b,
                "a single differing field must change the identity key"
            );
        }
    }

    // ── proptest helpers ─────────────────────────────────────────────────────

    /// Build an `Observation` with explicit coordinate errors from proptest inputs.
    fn obs_with_errors(
        id: u64,
        observer: Option<ObserverId>,
        time: f64,
        ra: f64,
        ra_error: f64,
        dec: f64,
        dec_error: f64,
    ) -> ObservationInput {
        ObservationInput {
            id,
            equ_coord: EquCoord::new(ra, ra_error, dec, dec_error),
            photometry: make_photometry(),
            mjd_tt: time,
            observer,
        }
    }

    // ── proptest: errors never decrease after batch correction ────────────────

    proptest! {
        /// For any batch of observations from the same observer within gap_max,
        /// every `ra_error` and `dec_error` after correction must be ≥ the original.
        /// The batch correction factor is always `sqrt(n) >= 1` (or `sqrt(n*0.25)` for
        /// VFCC17 with n≥5, which is ≥ 1 when n≥4; but n≥5 guarantees factor≥√1.25>1).
        #[test]
        fn prop_errors_never_decrease(
            ra_errors in prop::collection::vec(1e-9..1e-3f64, 1..=20usize),
            dec_errors in prop::collection::vec(1e-9..1e-3f64, 1..=20usize),
            base_time in 59000.0..60000.0f64,
        ) {
            // Use the shorter of the two vecs so they zip cleanly
            let n = ra_errors.len().min(dec_errors.len());
            let observer = Some(ObserverId::MpcCode(*b"F01"));
            // Space observations 0.01 days apart — well within the 8h gap_max
            let observations: Vec<ObservationInput> = (0..n)
                .map(|i| obs_with_errors(
                    i as u64,
                    observer,
                    base_time + i as f64 * 0.01,
                    0.5,
                    ra_errors[i],
                    0.3,
                    dec_errors[i],
                ))
                .collect();

            let original_ra: Vec<f64> = observations.iter()
                .map(|o| o.equ_coord.ra_error)
                .collect();
            let original_dec: Vec<f64> = observations.iter()
                .map(|o| o.equ_coord.dec_error)
                .collect();

            let corrected = dataset(observations)
                .with_error_model(ObsErrorModel::FCCT14)
                .apply_batch_rms_correction(8.0 / 24.0);

            let corrected_obs: Vec<_> = corrected.iter_observations().collect();
            prop_assert_eq!(corrected_obs.len(), n);
            for (ob, (&orig_ra, &orig_dec)) in
                corrected_obs.iter().zip(original_ra.iter().zip(original_dec.iter()))
            {
                prop_assert!(
                    ob.equ_coord().ra_error >= orig_ra - f64::EPSILON,
                    "ra_error decreased: {} < {}",
                    ob.equ_coord().ra_error,
                    orig_ra
                );
                prop_assert!(
                    ob.equ_coord().dec_error >= orig_dec - f64::EPSILON,
                    "dec_error decreased: {} < {}",
                    ob.equ_coord().dec_error,
                    orig_dec
                );
            }
        }
    }

    // ── proptest: single observation → factor 1, errors unchanged ────────────

    proptest! {
        /// A dataset with exactly one observation must have its errors unchanged after
        /// correction, because the batch has size 1 and sqrt(1) = 1.
        #[test]
        fn prop_single_observation_errors_unchanged(
            ra in -1.5..1.5f64,
            dec in -1.5..1.5f64,
            ra_error in 1e-9..1e-3f64,
            dec_error in 1e-9..1e-3f64,
            time in 59000.0..60000.0f64,
        ) {
            let observer = Some(ObserverId::MpcCode(*b"G01"));
            let observation = obs_with_errors(0, observer, time, ra, ra_error, dec, dec_error);
            let ds = dataset(vec![observation]);

            let corrected = ds.with_error_model(ObsErrorModel::FCCT14).apply_batch_rms_correction(8.0 / 24.0);

            let obs: Vec<_> = corrected.iter_observations().collect();
            prop_assert_eq!(obs.len(), 1);
            // Factor must be sqrt(1) = 1, so errors are unchanged.
            prop_assert!(
                (obs[0].equ_coord().ra_error - ra_error).abs() < f64::EPSILON * ra_error,
                "ra_error changed for single-obs batch: {} vs {}",
                obs[0].equ_coord().ra_error,
                ra_error
            );
            prop_assert!(
                (obs[0].equ_coord().dec_error - dec_error).abs() < f64::EPSILON * dec_error,
                "dec_error changed for single-obs batch: {} vs {}",
                obs[0].equ_coord().dec_error,
                dec_error
            );
        }
    }

    // ── proptest: all different observers → every batch size 1 → unchanged ───

    proptest! {
        /// When every observation comes from a distinct observer, each forms its own
        /// batch of size 1 and errors must be unchanged (factor = sqrt(1) = 1).
        #[test]
        fn prop_all_different_observers_errors_unchanged(
            ra_errors in prop::collection::vec(1e-9..1e-3f64, 1..=10usize),
            dec_errors in prop::collection::vec(1e-9..1e-3f64, 1..=10usize),
            base_time in 59000.0..60000.0f64,
        ) {
            let n = ra_errors.len().min(dec_errors.len());
            // Give every observation a unique MPC code derived from its index.
            let observations: Vec<ObservationInput> = (0..n)
                .map(|i| {
                    // Build a 3-byte code that encodes the index uniquely.
                    let b0 = b'A' + (i / 26) as u8;
                    let b1 = b'A' + (i % 26) as u8;
                    let observer = Some(ObserverId::MpcCode([b0, b1, b'0']));
                    obs_with_errors(
                        i as u64,
                        observer,
                        base_time + i as f64 * 0.01,
                        0.5,
                        ra_errors[i],
                        0.3,
                        dec_errors[i],
                    )
                })
                .collect();

            let original_ra: Vec<f64> = observations.iter()
                .map(|o| o.equ_coord.ra_error)
                .collect();
            let original_dec: Vec<f64> = observations.iter()
                .map(|o| o.equ_coord.dec_error)
                .collect();

            let corrected = dataset(observations)
                .with_error_model(ObsErrorModel::FCCT14)
                .apply_batch_rms_correction(8.0 / 24.0);

            let corrected_obs: Vec<_> = corrected.iter_observations().collect();
            prop_assert_eq!(corrected_obs.len(), n);
            for (ob, (&orig_ra, &orig_dec)) in
                corrected_obs.iter().zip(original_ra.iter().zip(original_dec.iter()))
            {
                prop_assert!(
                    (ob.equ_coord().ra_error - orig_ra).abs() < f64::EPSILON * orig_ra,
                    "ra_error changed for distinct-observer batch: {} vs {}",
                    ob.equ_coord().ra_error,
                    orig_ra
                );
                prop_assert!(
                    (ob.equ_coord().dec_error - orig_dec).abs() < f64::EPSILON * orig_dec,
                    "dec_error changed for distinct-observer batch: {} vs {}",
                    ob.equ_coord().dec_error,
                    orig_dec
                );
            }
        }
    }

    // ── proptest: VFCC17 with n < 5 uses sqrt(n), same as FCCT14 ─────────────

    proptest! {
        /// For a batch of size 1..=4, VFCC17 must produce the exact same factor as
        /// FCCT14 (both use `sqrt(n)`), so the resulting errors are identical.
        #[test]
        fn prop_vfcc17_small_batch_same_as_fcct14(
            ra_error in 1e-9..1e-3f64,
            dec_error in 1e-9..1e-3f64,
            base_time in 59000.0..60000.0f64,
            // batch size in [1, 4]: VFCC17 special branch requires n >= 5
            extra in 0usize..4usize,
        ) {
            let observer = Some(ObserverId::MpcCode(*b"H01"));
            let n = extra + 1; // 1..=4
            let make_obs = || {
                (0..n)
                    .map(|i| obs_with_errors(
                        i as u64,
                        observer,
                        base_time + i as f64 * 0.01,
                        0.5,
                        ra_error,
                        0.3,
                        dec_error,
                    ))
                    .collect::<Vec<_>>()
            };

            let corrected_vfcc17 = dataset(make_obs())
                .with_error_model(ObsErrorModel::VFCC17)
                .apply_batch_rms_correction(8.0 / 24.0);
            let corrected_fcct14 = dataset(make_obs())
                .with_error_model(ObsErrorModel::FCCT14)
                .apply_batch_rms_correction(8.0 / 24.0);

            let vfcc17_obs: Vec<_> = corrected_vfcc17.iter_observations().collect();
            let fcct14_obs: Vec<_> = corrected_fcct14.iter_observations().collect();

            prop_assert_eq!(vfcc17_obs.len(), fcct14_obs.len());
            for (v, f) in vfcc17_obs.iter().zip(fcct14_obs.iter()) {
                prop_assert!(
                    (v.equ_coord().ra_error - f.equ_coord().ra_error).abs()
                        < f64::EPSILON * f.equ_coord().ra_error,
                    "VFCC17 and FCCT14 ra_error differ for n={}: {} vs {}",
                    n,
                    v.equ_coord().ra_error,
                    f.equ_coord().ra_error
                );
                prop_assert!(
                    (v.equ_coord().dec_error - f.equ_coord().dec_error).abs()
                        < f64::EPSILON * f.equ_coord().dec_error,
                    "VFCC17 and FCCT14 dec_error differ for n={}: {} vs {}",
                    n,
                    v.equ_coord().dec_error,
                    f.equ_coord().dec_error
                );
            }
        }
    }

    // ── proptest: duplicating a detection does not inflate the batch size ────

    proptest! {
        /// Padding a batch with exact duplicates of one of its detections (same
        /// content, fresh ids) must not change the correction factor applied to
        /// the batch's genuinely distinct detections: `n` counts detections, not
        /// rows, so it must be invariant under this kind of duplication.
        #[test]
        fn prop_duplicating_a_detection_does_not_change_the_factor(
            ra_error in 1e-9..1e-3f64,
            dec_error in 1e-9..1e-3f64,
            base_time in 59000.0..60000.0f64,
            n_distinct in 1usize..=6usize,
            n_duplicates in 0usize..=10usize,
        ) {
            let observer = Some(ObserverId::MpcCode(*b"L01"));
            let make_distinct = || -> Vec<ObservationInput> {
                (0..n_distinct)
                    .map(|i| obs_with_errors(
                        i as u64,
                        observer,
                        base_time + i as f64 * 0.01,
                        0.5 + i as f64, // distinct ra per observation
                        ra_error,
                        0.3,
                        dec_error,
                    ))
                    .collect()
            };

            let baseline = dataset(make_distinct())
                .with_error_model(ObsErrorModel::FCCT14)
                .apply_batch_rms_correction(8.0 / 24.0);

            // Duplicate observation 0 (bit-identical content, fresh ids).
            let mut padded = make_distinct();
            for k in 0..n_duplicates {
                let mut dup = padded[0].clone();
                dup.id = 1000 + k as u64;
                padded.push(dup);
            }
            let padded_corrected = dataset(padded)
                .with_error_model(ObsErrorModel::FCCT14)
                .apply_batch_rms_correction(8.0 / 24.0);

            let baseline_err = ra_errors_by_id(&baseline);
            let padded_err = ra_errors_by_id(&padded_corrected);

            for id in 0..n_distinct as u64 {
                prop_assert!(
                    (baseline_err[&id] - padded_err[&id]).abs() < f64::EPSILON * baseline_err[&id].max(1e-300),
                    "factor changed after padding with duplicates: {} vs {} (id={})",
                    baseline_err[&id],
                    padded_err[&id],
                    id
                );
            }
            // Every duplicate row must match observation 0's corrected error.
            for k in 0..n_duplicates as u64 {
                prop_assert!(
                    (padded_err[&(1000 + k)] - padded_err[&0]).abs()
                        < f64::EPSILON * padded_err[&0].max(1e-300),
                    "duplicate row corrected differently from its original"
                );
            }
        }
    }

    // ── proptest: no error model → apply_model_errors is a no-op ─────────────

    proptest! {
        /// When no error model is attached to the dataset, `apply_model_errors` must
        /// return the dataset with every `ra_error` and `dec_error` unchanged.
        #[test]
        fn prop_no_error_model_apply_model_errors_is_noop(
            ra in -1.5..1.5f64,
            dec in -1.5..1.5f64,
            ra_error in 1e-9..1e-3f64,
            dec_error in 1e-9..1e-3f64,
            time in 59000.0..60000.0f64,
        ) {
            let observer = Some(ObserverId::MpcCode(*b"I01"));
            let observation = obs_with_errors(0, observer, time, ra, ra_error, dec, dec_error);
            // Build dataset with NO error model (None for the model argument).
            let ds = ObsDataset::new(vec![observation], vec![], None, None, None);

            let result = ds.apply_model_errors();

            let obs: Vec<_> = result.iter_observations().collect();
            prop_assert_eq!(obs.len(), 1);
            prop_assert!(
                (obs[0].equ_coord().ra_error - ra_error).abs() < f64::EPSILON * ra_error,
                "ra_error changed without error model: {} vs {}",
                obs[0].equ_coord().ra_error,
                ra_error
            );
            prop_assert!(
                (obs[0].equ_coord().dec_error - dec_error).abs() < f64::EPSILON * dec_error,
                "dec_error changed without error model: {} vs {}",
                obs[0].equ_coord().dec_error,
                dec_error
            );
        }
    }

    mod multiple_observer_case {
        use super::*;

        // ── interleaved observers ─────────────────────────────────────────────────

        /// Two observers whose observations are interleaved in time.
        ///
        /// Timeline (days):
        /// ```text
        /// t=0.00  obs A (obs_A1)
        /// t=0.01  obs B (obs_B1)
        /// t=0.02  obs A (obs_A2)
        /// t=0.03  obs B (obs_B2)
        /// t=0.04  obs A (obs_A3)
        /// t=0.05  obs B (obs_B3)
        /// ```
        ///
        /// Each observer forms a single batch of 3 observations.
        /// Expected factor: `sqrt(3)` for both (FCCT14).
        #[test]
        fn test_two_observers_interleaved_single_batch_each() {
            let obs_a = Some(ObserverId::MpcCode(*b"J01"));
            let obs_b = Some(ObserverId::MpcCode(*b"J02"));

            let ds = dataset(vec![
                obs(0, obs_a, 59000.00),
                obs(1, obs_b, 59000.01),
                obs(2, obs_a, 59000.02),
                obs(3, obs_b, 59000.03),
                obs(4, obs_a, 59000.04),
                obs(5, obs_b, 59000.05),
            ]);

            let corrected = ds
                .with_error_model(ObsErrorModel::FCCT14)
                .apply_batch_rms_correction(8.0 / 24.0);

            let factor = (3.0f64).sqrt();
            for ob in corrected.iter_observations() {
                assert_ulps_eq!(ob.equ_coord().ra_error, 1e-6 * factor, max_ulps = 2);
                assert_ulps_eq!(ob.equ_coord().dec_error, 2e-6 * factor, max_ulps = 2);
            }
        }

        /// Two observers interleaved in time, but observer B has a gap that splits
        /// its observations into two batches. Observer A's last observation also
        /// falls after the gap.
        ///
        /// Timeline (days):
        /// ```text
        /// t=0.00  obs A (id=0)  ─┐ batch A1 (n=3)
        /// t=0.01  obs B (id=1)   │ batch B1 (n=2)
        /// t=0.02  obs A (id=2)   │
        /// t=0.03  obs B (id=3)  ─┘
        /// t=0.04  obs A (id=4)  ─┘
        /// t=1.00  obs B (id=5)  ── batch B2 (n=1), gap > 8h from B batch 1
        /// t=1.01  obs A (id=6)  ── batch A2 (n=1), gap > 8h from A batch 1
        /// ```
        ///
        /// Observer A batch 1 (ids 0,2,4): factor `sqrt(3)`.
        /// Observer A batch 2 (id 6):      factor 1.
        /// Observer B batch 1 (ids 1,3):   factor `sqrt(2)`.
        /// Observer B batch 2 (id 5):      factor 1.
        #[test]
        fn test_two_observers_interleaved_one_has_gap() {
            let obs_a = Some(ObserverId::MpcCode(*b"K01"));
            let obs_b = Some(ObserverId::MpcCode(*b"K02"));

            let ds = dataset(vec![
                obs(0, obs_a, 59000.00),
                obs(1, obs_b, 59000.01),
                obs(2, obs_a, 59000.02),
                obs(3, obs_b, 59000.03),
                obs(4, obs_a, 59000.04),
                obs(5, obs_b, 59001.00), // gap > 8h from obs B batch 1
                obs(6, obs_a, 59001.01), // gap > 8h from obs A batch 1
            ]);

            let corrected = ds
                .with_error_model(ObsErrorModel::FCCT14)
                .apply_batch_rms_correction(8.0 / 24.0);

            let mut by_id: std::collections::HashMap<u64, f64> = std::collections::HashMap::new();
            for ob in corrected.iter_observations() {
                by_id.insert(*ob.id(), ob.equ_coord().ra_error);
            }

            let factor_a1 = (3.0f64).sqrt(); // ids 0, 2, 4
            let factor_a2 = 1.0f64; // id 6
            let factor_b1 = (2.0f64).sqrt(); // ids 1, 3
            let factor_b2 = 1.0f64; // id 5

            assert_ulps_eq!(by_id[&0], 1e-6 * factor_a1, max_ulps = 2);
            assert_ulps_eq!(by_id[&2], 1e-6 * factor_a1, max_ulps = 2);
            assert_ulps_eq!(by_id[&4], 1e-6 * factor_a1, max_ulps = 2);
            assert_ulps_eq!(by_id[&6], 1e-6 * factor_a2, max_ulps = 2);

            assert_ulps_eq!(by_id[&1], 1e-6 * factor_b1, max_ulps = 2);
            assert_ulps_eq!(by_id[&3], 1e-6 * factor_b1, max_ulps = 2);
            assert_ulps_eq!(by_id[&5], 1e-6 * factor_b2, max_ulps = 2);
        }

        /// Three observers interleaved, each forming multiple batches, with VFCC17
        /// triggered for the large batch.
        ///
        /// Timeline (days):
        /// ```text
        /// t=0.00  obs A (obs_A1)  ─┐
        /// t=0.01  obs B (obs_B1)   │
        /// t=0.02  obs C (obs_C1)   │ all within 8h
        /// t=0.03  obs A (obs_A2)   │
        /// t=0.04  obs B (obs_B2)   │
        /// t=0.05  obs C (obs_C2)   │
        /// t=0.06  obs A (obs_A3)   │
        /// t=0.07  obs B (obs_B3)   │
        /// t=0.08  obs C (obs_C3)   │
        /// t=0.09  obs A (obs_A4)   │
        /// t=0.10  obs B (obs_B4)   │
        /// t=0.11  obs A (obs_A5)  ─┘  A: n=5, B: n=4, C: n=3
        ///
        /// t=2.00  obs C (obs_C4)  ── batch C2: n=1 (isolated)
        /// ```
        ///
        /// Under VFCC17:
        /// - Observer A (n=5): factor = `sqrt(5 * 0.25)` = `sqrt(1.25)`
        /// - Observer B (n=4): factor = `sqrt(4)` = 2  (n < 5, fallback to sqrt(n))
        /// - Observer C batch 1 (n=3): factor = `sqrt(3)`
        /// - Observer C batch 2 (n=1): factor = 1
        #[test]
        fn test_three_observers_interleaved_vfcc17() {
            let obs_a = Some(ObserverId::MpcCode(*b"L01"));
            let obs_b = Some(ObserverId::MpcCode(*b"L02"));
            let obs_c = Some(ObserverId::MpcCode(*b"L03"));

            let ds = dataset(vec![
                obs(0, obs_a, 59000.00),
                obs(1, obs_b, 59000.01),
                obs(2, obs_c, 59000.02),
                obs(3, obs_a, 59000.03),
                obs(4, obs_b, 59000.04),
                obs(5, obs_c, 59000.05),
                obs(6, obs_a, 59000.06),
                obs(7, obs_b, 59000.07),
                obs(8, obs_c, 59000.08),
                obs(9, obs_a, 59000.09),
                obs(10, obs_b, 59000.10),
                obs(11, obs_a, 59000.11),
                obs(12, obs_c, 59002.00), // isolated batch for C
            ]);

            let corrected = ds
                .with_error_model(ObsErrorModel::VFCC17)
                .apply_batch_rms_correction(8.0 / 24.0);

            let mut by_id: std::collections::HashMap<u64, f64> = std::collections::HashMap::new();
            for ob in corrected.iter_observations() {
                by_id.insert(*ob.id(), ob.equ_coord().ra_error);
            }

            let factor_a = (5.0_f64 * 0.25).sqrt(); // n=5, VFCC17 branch
            let factor_b = (4.0_f64).sqrt(); // n=4, fallback
            let factor_c1 = (3.0_f64).sqrt(); // n=3, fallback
            let factor_c2 = 1.0_f64; // n=1

            for id in [0, 3, 6, 9, 11] {
                assert_ulps_eq!(by_id[&id], 1e-6 * factor_a, max_ulps = 2);
            }
            for id in [1, 4, 7, 10] {
                assert_ulps_eq!(by_id[&id], 1e-6 * factor_b, max_ulps = 2);
            }
            for id in [2, 5, 8] {
                assert_ulps_eq!(by_id[&id], 1e-6 * factor_c1, max_ulps = 2);
            }
            assert_ulps_eq!(by_id[&12], 1e-6 * factor_c2, max_ulps = 2);
        }

        // ── proptest: interleaved observers never contaminate each other ──────────

        proptest! {
            /// For any two observers whose observations are strictly interleaved in time,
            /// each observer's batch factor must match what would be computed if the
            /// observations of that observer were alone in the dataset.
            ///
            /// This verifies that temporal interleaving between observers does not cause
            /// cross-contamination of batch membership.
            #[test]
            fn prop_interleaved_observers_independent_factors(
                n_a in 1usize..=10usize,
                n_b in 1usize..=10usize,
                base_time in 59000.0..60000.0f64,
            ) {
                let obs_a = Some(ObserverId::MpcCode(*b"M01"));
                let obs_b = Some(ObserverId::MpcCode(*b"M02"));

                // Interleave: A at even slots, B at odd slots, 0.01-day spacing.
                let total = n_a + n_b;
                let mut observations = Vec::with_capacity(total);
                let mut id_a = vec![];
                let mut id_b = vec![];
                let mut ia = 0usize;
                let mut ib = 0usize;
                let mut slot = 0usize;
                let mut id = 0u64;

                while ia < n_a || ib < n_b {
                    let time = base_time + slot as f64 * 0.01;
                    if ia < n_a && (slot.is_multiple_of(2) || ib >= n_b) {
                        observations.push(obs(id, obs_a, time));
                        id_a.push(id);
                        ia += 1;
                    } else {
                        observations.push(obs(id, obs_b, time));
                        id_b.push(id);
                        ib += 1;
                    }
                    id += 1;
                    slot += 1;
                }

                // Expected factors from isolated runs.
                let expected_a = (n_a as f64).sqrt();
                let expected_b = (n_b as f64).sqrt();

                let corrected = dataset(observations)
                    .with_error_model(ObsErrorModel::FCCT14)
                    .apply_batch_rms_correction(8.0 / 24.0);

                let mut by_id: std::collections::HashMap<u64, f64> = std::collections::HashMap::new();
                for ob in corrected.iter_observations() {
                    by_id.insert(*ob.id(), ob.equ_coord().ra_error);
                }

                for aid in &id_a {
                    prop_assert!(
                        (by_id[aid] - 1e-6 * expected_a).abs() < 1e-12,
                        "observer A contaminated: got {}, expected {}",
                        by_id[aid], 1e-6 * expected_a
                    );
                }
                for bid in &id_b {
                    prop_assert!(
                        (by_id[bid] - 1e-6 * expected_b).abs() < 1e-12,
                        "observer B contaminated: got {}, expected {}",
                        by_id[bid], 1e-6 * expected_b
                    );
                }
            }
        }
    }

    // ── Slice-level API: batch_rms_factor / batch_rms_factors / batch_rms_corrected ──

    #[test]
    fn batch_rms_factor_follows_the_model_table() {
        for n in 0..=4 {
            let expected = (n.max(1) as f64).sqrt();
            assert_eq!(batch_rms_factor(ObsErrorModel::FCCT14, n), expected);
            assert_eq!(batch_rms_factor(ObsErrorModel::VFCC17, n), expected);
        }
        for n in [5usize, 8, 40] {
            assert_eq!(
                batch_rms_factor(ObsErrorModel::FCCT14, n),
                (n as f64).sqrt()
            );
            assert_eq!(
                batch_rms_factor(ObsErrorModel::VFCC17, n),
                (n as f64 * 0.25).sqrt()
            );
        }
    }

    /// The placed observations of `inputs`, through a dataset without index.
    fn placed(inputs: Vec<ObservationInput>) -> ObsDataset {
        dataset_no_traj_index(inputs)
    }

    #[test]
    fn slice_factors_batch_by_night_and_observer() {
        let site_a = Some(ObserverId::MpcCode(*b"A01"));
        let site_b = Some(ObserverId::MpcCode(*b"B01"));
        let ds = placed(vec![
            // night 1, site A: 3 detections
            obs(0, site_a, 59000.00),
            obs(1, site_a, 59000.01),
            obs(2, site_a, 59000.02),
            // night 1, site B: 1 detection
            obs(3, site_b, 59000.015),
            // night 2, site A: 2 detections
            obs(4, site_a, 59001.00),
            obs(5, site_a, 59001.01),
        ]);
        let observations: Vec<&Observation> = ds.iter_observations().collect();
        let factors = batch_rms_factors(&observations, ObsErrorModel::FCCT14, 8.0 / 24.0);
        let s3 = 3.0_f64.sqrt();
        let s2 = 2.0_f64.sqrt();
        assert_eq!(factors, vec![s3, s3, s3, 1.0, s2, s2]);
    }

    #[test]
    fn slice_factors_of_nothing_is_nothing() {
        assert!(batch_rms_factors(&[], ObsErrorModel::FCCT14, 8.0 / 24.0).is_empty());
        assert!(batch_rms_corrected(&[], ObsErrorModel::FCCT14, 8.0 / 24.0).is_empty());
    }

    #[test]
    fn corrected_copies_change_only_the_uncertainties() {
        let site = Some(ObserverId::MpcCode(*b"A01"));
        let ds = placed(vec![obs(0, site, 59000.0), obs(1, site, 59000.01)]);
        let observations: Vec<&Observation> = ds.iter_observations().collect();

        let corrected = batch_rms_corrected(&observations, ObsErrorModel::FCCT14, 8.0 / 24.0);

        let s2 = 2.0_f64.sqrt();
        for (copy, original) in corrected.iter().zip(&observations) {
            assert_eq!(copy.id(), original.id());
            assert_eq!(copy.mjd_tt(), original.mjd_tt());
            assert_eq!(copy.observer_id(), original.observer_id());
            assert_eq!(copy.equ_coord().ra, original.equ_coord().ra);
            assert_eq!(copy.equ_coord().dec, original.equ_coord().dec);
            assert_eq!(
                copy.equ_coord().ra_error,
                original.equ_coord().ra_error * s2
            );
            assert_eq!(
                copy.equ_coord().dec_error,
                original.equ_coord().dec_error * s2
            );
        }
        // The originals are untouched.
        assert_eq!(observations[0].equ_coord().ra_error, 1e-6);
    }

    /// Observations of one object: up to 3 sites, epochs over a few nights.
    fn one_object_inputs() -> impl Strategy<Value = Vec<ObservationInput>> {
        prop::collection::vec((0u8..3, 0.0..5.0f64, 1e-7..1e-5f64), 1..=24).prop_map(|rows| {
            rows.into_iter()
                .enumerate()
                .map(|(i, (site, t, err))| {
                    let observer = Some(ObserverId::MpcCode([b'S', b'0', b'0' + site]));
                    obs_with_errors(i as u64, observer, 59000.0 + t, 0.5, err, 0.3, err)
                })
                .collect()
        })
    }

    fn any_error_model() -> impl Strategy<Value = ObsErrorModel> {
        prop_oneof![Just(ObsErrorModel::FCCT14), Just(ObsErrorModel::VFCC17)]
    }

    proptest! {
        /// On the observations of one trajectory, the slice-level correction
        /// gives exactly the errors of the dataset method.
        #[test]
        fn prop_slice_correction_matches_the_dataset_method(
            inputs in one_object_inputs(),
            model in any_error_model(),
            gap_max in 0.05..1.0f64,
        ) {
            let by_dataset = dataset(inputs.clone())
                .with_error_model(model)
                .apply_batch_rms_correction(gap_max);

            let ds = placed(inputs);
            let observations: Vec<&Observation> = ds.iter_observations().collect();
            let corrected = batch_rms_corrected(&observations, model, gap_max);

            for copy in &corrected {
                let reference = by_dataset.get_observation(*copy.id()).unwrap();
                prop_assert_eq!(copy.equ_coord().ra_error, reference.equ_coord().ra_error);
                prop_assert_eq!(copy.equ_coord().dec_error, reference.equ_coord().dec_error);
            }
        }

        /// The factors follow the observations: permuting the input permutes
        /// the output.
        #[test]
        fn prop_slice_factors_do_not_depend_on_the_input_order(
            inputs in one_object_inputs(),
            model in any_error_model(),
            seed in any::<u64>(),
        ) {
            let ds = placed(inputs);
            let observations: Vec<&Observation> = ds.iter_observations().collect();
            let factors = batch_rms_factors(&observations, model, 8.0 / 24.0);

            // A deterministic shuffle from `seed`.
            let mut order: Vec<usize> = (0..observations.len()).collect();
            let mut state = seed | 1;
            for i in (1..order.len()).rev() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                order.swap(i, (state % (i as u64 + 1)) as usize);
            }
            let shuffled: Vec<&Observation> = order.iter().map(|&k| observations[k]).collect();
            let shuffled_factors = batch_rms_factors(&shuffled, model, 8.0 / 24.0);

            for (position, &k) in order.iter().enumerate() {
                prop_assert_eq!(shuffled_factors[position], factors[k]);
            }
        }

        /// A factor is never below 1, and is 1 for an observation alone in its
        /// batch.
        #[test]
        fn prop_slice_factors_are_at_least_one(
            inputs in one_object_inputs(),
            model in any_error_model(),
        ) {
            let ds = placed(inputs);
            let observations: Vec<&Observation> = ds.iter_observations().collect();
            for factor in batch_rms_factors(&observations, model, 8.0 / 24.0) {
                prop_assert!(factor >= 1.0);
            }
        }
    }
}

//! Ordinary GGUF placement. C2's verified source bundle is a separate loader.
use super::*;
use mlx_native::GgufFile;
use std::path::Path;

impl<'a> Target<'a> {
    /// The slots, context and memory `serve` would choose now. Nothing is
    /// loaded and nothing stays reserved.
    pub(crate) fn plan_public(
        d: &MlxDevice,
        path: &Path,
        preflight: admission::PublicPreflight<'_>,
        has_glp: bool,
        projector: Option<&GgufFile>,
        automatic_projector: bool,
    ) -> Result<admission::PublicGeometry> {
        let reading = wide::available(&mut KernelRegistry::new(), d)?;
        let plan = admission::reserve_public(
            d,
            path,
            preflight,
            "info",
            has_glp,
            projector,
            automatic_projector,
            reading,
        )?;
        Ok(plan.1)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_public_serving(
        worker: &'a Worker<'_>,
        path: &Path,
        preflight: admission::PublicPreflight<'_>,
        glp: Option<crate::inference::glp::envelope::Envelope>,
        projector: Option<&GgufFile>,
        automatic_projector: bool,
        weight_identity: &str,
        tokenizer_identity: &str,
    ) -> Result<(Vec<Self>, Option<Tower>, admission::PublicGeometry)> {
        let file = preflight.file;
        let d = worker.device;
        let glp = glp.map(steering::Plan::new).transpose()?;
        let reading = wide::available(&mut worker.registry.borrow_mut(), d)?;
        let (lease, mut geometry) = admission::reserve_public(
            d,
            path,
            preflight,
            weight_identity,
            glp.is_some(),
            projector,
            automatic_projector,
            reading,
        )?;
        let capacity = geometry.capacity;
        let lanes = geometry.slots;
        let projector = projector.filter(|_| geometry.projector);
        let queue = admission::Queue::new(d, Some(&lease));
        let pool = cache::Pool::new(Some(lease), lanes);
        let (targets, tower) = mlx_native::metal::objc::rc::autoreleasepool(|| -> Result<_> {
            let (shared, layers, mut rounded) = load::public::place(d, file)?;
            let tower = match projector
                .map(|file| Tower::from_public(file, &load::public::identity(file)?))
                .transpose()
            {
                Ok(tower) => tower,
                Err(error) if automatic_projector => {
                    tracing::warn!("Inkling projector unavailable; serving text-only: {error:#}");
                    geometry.projector = false;
                    geometry.projector_dropped = true;
                    None
                }
                Err(error) => return Err(error),
            };
            if let Some(tower) = &tower {
                ensure!(
                    tower.device().registry_id() == d.registry_id(),
                    "Inkling projector device mismatch"
                );
                rounded += tower.rounded_tensors();
            }
            if rounded != 0 {
                tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET, "Inkling: rounded {rounded} small state/controller tensors to BF16.");
            }
            let graph = graph::Graph::new(
                d,
                &mut worker.registry.borrow_mut(),
                graph::ROWS,
                &shared,
                glp.as_ref(),
            )?;
            let bank = Rc::new(Bank {
                identity: weight_identity.to_owned(),
                tokenizer_identity: Some(tokenizer_identity.to_owned()),
                glp,
                shared,
                layers,
                depth: Some(state::ordered::gate::Controller::new(d)?),
                graph: RefCell::new(graph),
                draft: RefCell::new(None),
                _queue: queue,
            });
            let targets = (0..lanes)
                .map(|_| Self::new(worker, Rc::clone(&bank), Rc::clone(&pool), capacity, VOCAB))
                .collect::<Result<Vec<_>>>()?;
            Ok((targets, tower))
        })?;
        targets[0].observe()?;
        Ok((targets, tower, geometry))
    }
}

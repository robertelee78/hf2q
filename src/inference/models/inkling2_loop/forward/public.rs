//! Ordinary GGUF placement. C2's verified source bundle is a separate loader.
use super::*;
use mlx_native::GgufFile;
use std::path::Path;

impl<'a> Target<'a> {
    pub(crate) fn public_weight_identity(file: &GgufFile) -> Result<String> {
        load::public::validate(file)?;
        load::public::identity(file)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_public_serving(
        worker: &'a Worker<'_>,
        path: &Path,
        file: &GgufFile,
        capacity: usize,
        lanes: usize,
        queue: usize,
        glp: Option<crate::inference::glp::envelope::Envelope>,
        projector: Option<&GgufFile>,
        automatic_projector: bool,
        kv_ceiling: Option<u64>,
        weight_identity: &str,
        tokenizer_identity: &str,
    ) -> Result<(Vec<Self>, Option<Tower>)> {
        load::public::validate(file)?;
        ensure!((1..=1 << 20).contains(&capacity), "invalid target context");
        ensure!((1..=8).contains(&lanes), "invalid Inkling slot count");
        ensure!(queue > 0, "Inkling queue capacity must be positive");
        let d = worker.device;
        let glp = glp.map(steering::Plan::new).transpose()?;
        let lease = admission::reserve_public(
            d,
            path,
            file,
            weight_identity,
            capacity,
            lanes,
            queue,
            glp.is_some(),
            projector,
            kv_ceiling,
        )?;
        let queue = admission::Queue::new(d, Some(&lease));
        let pool = cache::Pool::new(Some(lease), lanes);
        let (targets, tower) = mlx_native::metal::objc::rc::autoreleasepool(|| -> Result<_> {
            let (shared, layers, mut rounded) = load::public::place(d, file)?;
            let tower = match projector
                .map(|file| Tower::from_public(file, weight_identity))
                .transpose()
            {
                Ok(tower) => tower,
                Err(error) if automatic_projector => {
                    eprintln!("Inkling projector unavailable; serving text-only: {error:#}");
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
                eprintln!("Inkling: rounded {rounded} small state/controller tensors to BF16.");
            }
            let bank = Rc::new(Bank {
                identity: weight_identity.to_owned(),
                tokenizer_identity: Some(tokenizer_identity.to_owned()),
                glp,
                shared,
                layers,
                depth: Some(state::ordered::gate::Controller::new(d)?),
                draft: None,
                joint: RefCell::default(),
                _queue: queue,
            });
            let targets = (0..lanes)
                .map(|_| Self::new(worker, Rc::clone(&bank), Rc::clone(&pool), capacity, VOCAB))
                .collect::<Result<Vec<_>>>()?;
            Ok((targets, tower))
        })?;
        targets[0].observe()?;
        Ok((targets, tower))
    }
}

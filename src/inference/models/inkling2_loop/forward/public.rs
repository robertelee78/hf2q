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
        projector: Option<&Path>,
        drafter: Option<&Path>,
        kv_ceiling: Option<u64>,
        weight_identity: &str,
        tokenizer_identity: &str,
    ) -> Result<(Vec<Self>, Option<Tower>)> {
        load::public::validate(file)?;
        ensure!((1..=1 << 20).contains(&capacity), "invalid target context");
        ensure!((1..=4).contains(&lanes), "invalid Inkling slot count");
        ensure!(queue > 0, "Inkling queue capacity must be positive");
        let d = worker.device;
        let projector_file = projector.map(GgufFile::open).transpose()?;
        let drafter_file = drafter.map(GgufFile::open).transpose()?;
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
            projector_file.as_ref(),
            drafter_file.as_ref(),
            kv_ceiling,
        )?;
        let queue = admission::Queue::new(d, Some(&lease));
        let pool = cache::Pool::new(Some(lease), lanes);
        let (targets, tower) = mlx_native::metal::objc::rc::autoreleasepool(|| -> Result<_> {
            let (shared, layers, mut rounded) = load::public::place(d, file)?;
            let tower = projector_file
                .as_ref()
                .map(|file| Tower::from_public(file, weight_identity))
                .transpose()?;
            if let Some(tower) = &tower {
                ensure!(
                    tower.device().registry_id() == d.registry_id(),
                    "Inkling projector device mismatch"
                );
                rounded += tower.rounded_tensors();
            }
            let public_draft = drafter_file
                .as_ref()
                .map(|file| draft::Public::load(d, file, weight_identity, tokenizer_identity))
                .transpose()?;
            if let Some(draft) = &public_draft {
                rounded += draft.rounded_tensors();
            }
            if rounded != 0 {
                eprintln!("Inkling: rounded {rounded} small state/controller tensors to BF16.");
            }
            let bank = Rc::new(Bank {
                identity: weight_identity.to_owned(),
                tokenizer_identity: Some(tokenizer_identity.to_owned()),
                _public_draft: public_draft,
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

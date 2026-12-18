//! Projection shares the Metal owner with decode. Keep at most one tower
//! activation live, even when all four clients submit multiple images.
use super::*;
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct Queue {
    waiting: VecDeque<Job>,
    progress: Option<vision::Progress>,
}

impl Queue {
    pub(super) fn len(&self) -> usize {
        self.waiting.len()
    }

    // The front owns progress and gets an explicit cancellation receipt
    // in step(). All other jobs must give slots back before the next admit,
    // without waiting for that image to finish its remaining layers.
    pub(super) fn reap_waiters(&mut self, stopping: bool) {
        for i in (1..self.waiting.len()).rev() {
            let delivery = &self.waiting[i].delivery;
            if stopping || delivery.cancelled() {
                delivery.cancel();
                self.waiting.remove(i);
            }
        }
    }

    pub(super) fn enqueue(&mut self, job: Job) -> Result<()> {
        // HTTP admission already validated pixels, spans and context. Bind
        // those exact decoded extents to the tower grant before first use.
        let images = job.req.images.iter().map(|m| m.view()).collect::<Vec<_>>();
        let limit = MAX_IMAGE_TOKENS.min(job.req.prompt.len());
        vision::Batch::admit(&images, limit, vision::serving_bytes(limit))?;
        self.waiting.push_back(job);
        Ok(())
    }

    pub(super) fn step(
        &mut self,
        tower: &mut vision::Tower,
        owner: &mut Owner<'_, '_, '_, '_>,
    ) -> Result<()> {
        let start = Instant::now();
        let job = self
            .waiting
            .front_mut()
            .context("empty Inkling vision queue")?;
        let index = job.projected.len();
        let media = &job.req.images[index];
        let mut reused = false;
        let mut stages = 0;
        if !job.delivery.cancelled() && !owner.stopping.load(Relaxed) {
            mlx_native::metal::objc::rc::autoreleasepool(|| -> Result<()> {
                if let Some(progress) = &mut self.progress {
                    stages = 1;
                    if let Poll::Ready(output) = tower.advance(progress)? {
                        let rows = output.as_slice::<f32>()?;
                        let [_, h, w] = media.view().grid;
                        ensure!(
                            rows.len() == h * w * 2304,
                            "Inkling projection extent mismatch"
                        );
                        job.projected.push(ProjectedSpan {
                            start: media.start,
                            rows: Arc::from(rows),
                            digest: media.digest,
                            identity: tower.identity().to_owned(),
                        });
                        self.progress = None;
                    }
                } else {
                    // Projection is position-independent. Reusing KV is a
                    // separate decision over positions and the entire prefix.
                    let retained = owner
                        .lanes
                        .iter()
                        .filter_map(|l| l.retained.as_ref())
                        .filter(|(key, _)| job.session.as_ref() == Some(key))
                        .flat_map(|(_, spans)| spans);
                    if let Some(span) = job
                        .projected
                        .iter()
                        .chain(retained)
                        .find(|s| s.digest == media.digest && s.identity == tower.identity())
                    {
                        job.projected.push(ProjectedSpan {
                            start: media.start,
                            ..span.clone()
                        });
                        reused = true;
                    } else {
                        self.progress = Some(tower.begin(media.view())?);
                        stages = 1;
                    }
                }
                Ok(())
            })?;
        }
        let cancelled = job.delivery.cancelled() || owner.stopping.load(Relaxed);
        let ready = job.projected.len() == job.req.images.len();
        owner.round += 1;
        if let Some(file) = owner.schedule.as_mut() {
            writeln!(
                file,
                "{}",
                json!({"phase":"vision","round":owner.round,"id":job.id,
                "index":index,"stages":stages,"cap":1,"reused":reused,"cancelled":cancelled,
                "finished":cancelled,"pending":!ready && !cancelled,
                "elapsed_ns":start.elapsed().as_nanos(),"job_ns":job.delivery.start.elapsed().as_nanos()})
            )?;
        }
        if cancelled {
            job.delivery.cancel();
            self.progress = None;
            self.waiting.pop_front();
        } else if ready {
            let mut job = self.waiting.pop_front().unwrap();
            job.req.images.clear();
            owner.admit(job)?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires authenticated H tokenizer assets, no Metal"]
fn cancelled_image_waiters_release_slots_before_front_finishes() -> Result<()> {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use image::{codecs::png::PngEncoder, ExtendedColorType, ImageEncoder};
    let source = std::path::PathBuf::from(env::var("HF2Q_INKLING_SOURCE")?);
    let vocab = Vocabulary::new(InklingTokenizer::load(&source)?)?;
    let mut png = Vec::new();
    PngEncoder::new(&mut png).write_image(&[9, 7, 6], 1, 1, ExtendedColorType::Rgb8)?;
    let body = serde_json::to_vec(&json!({"model":ALIAS,"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}", STANDARD.encode(png))}}
    ]}]}))?;
    let outstanding = Arc::new(AtomicUsize::new(0));
    let mut q = Queue::default();
    let mut add = |id: &str, timeout| -> Result<_> {
        let req = request::prepare(
            &body,
            128,
            &Defaults::default(),
            &vocab,
            &Default::default(),
        )
        .unwrap();
        let (delivery, rx) = Delivery::new(
            Instant::now() - Duration::from_secs(2),
            timeout,
            outstanding.clone(),
        );
        q.enqueue(Job {
            id: id.into(),
            req,
            delivery,
            session: None,
            projected: Vec::new(),
        })?;
        Ok(rx)
    };
    let _front = add("in-flight", 0)?;
    drop(add("disconnected", 0)?);
    let _next = add("live", 0)?;
    let mut expired = add("expired", 1)?;
    q.reap_waiters(false);
    assert_eq!(outstanding.load(Relaxed), 2);
    assert_eq!(q.waiting[0].id, "in-flight");
    assert_eq!(q.waiting[1].id, "live");
    assert!(
        matches!(expired.try_recv(), Ok(GenerationEvent::Error(reason)) if reason.contains("timed out"))
    );
    Ok(())
}

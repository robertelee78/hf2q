//! The vision tower works for one picture at a time, when the prompt of its
//! conversation is read up to there. A picture inside a reused prefix is never
//! computed. Beside others it takes turns with them, a layer at a time.
use super::*;
use mlx_native::MlxBuffer;
use request::{Picture, Pixels};

pub(super) struct Pictures {
    pub tower: vision::Tower,
    work: Option<(SlotHandle, Work)>,
}

enum Work {
    Decode(std::sync::mpsc::Receiver<Result<Pixels, String>>),
    Layers(vision::Progress),
}

pub(super) enum Step {
    /// Another conversation has the tower, or the file is being decoded.
    Wait,
    Layer,
    Rows(MlxBuffer),
    Failed(String),
}

impl Pictures {
    pub fn new(tower: vision::Tower) -> Self {
        Self { tower, work: None }
    }

    pub fn spans(&self, pictures: &[Picture]) -> Vec<ImageSpan> {
        pictures
            .iter()
            .map(|picture| ImageSpan {
                start: picture.start,
                tokens: picture.tokens(),
                digest: self.tower.key(picture.digest),
            })
            .collect()
    }

    pub fn cancel(&mut self, handle: SlotHandle) {
        self.work.take_if(|(owner, _)| *owner == handle);
    }

    /// A failed picture ends its own request only: no row of it was read yet.
    pub fn step(&mut self, handle: SlotHandle, picture: &Picture) -> Step {
        self.advance(handle, picture).unwrap_or_else(|error| {
            tracing::warn!("Inkling could not read this picture: {error:#}");
            Step::Failed(format!(
                "Inkling could not read this picture: {error:#}. Please send the request again. If it fails again, the projector file may be damaged."
            ))
        })
    }

    fn advance(&mut self, handle: SlotHandle, picture: &Picture) -> Result<Step> {
        if self
            .work
            .as_ref()
            .is_some_and(|(owner, _)| *owner != handle)
        {
            return Ok(Step::Wait);
        }
        mlx_native::metal::objc::rc::autoreleasepool(|| match self.work.take() {
            None => match picture.decode() {
                Ok(pixels) => {
                    self.work = Some((handle, Work::Decode(pixels)));
                    Ok(Step::Wait)
                }
                Err(error) => Ok(Step::Failed(format!(
                    "the picture could not be decoded: {error}"
                ))),
            },
            Some((_, Work::Decode(pixels))) => match pixels.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.work = Some((handle, Work::Decode(pixels)));
                    Ok(Step::Wait)
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Ok(Step::Failed("the picture could not be decoded".into()))
                }
                Ok(Err(reason)) => Ok(Step::Failed(reason)),
                Ok(Ok(pixels)) => {
                    let image = [pixels.view()];
                    let tokens = picture.tokens();
                    vision::Batch::admit(&image, tokens, vision::serving_bytes(tokens))?;
                    let progress = self.tower.begin(image[0])?;
                    self.work = Some((handle, Work::Layers(progress)));
                    Ok(Step::Layer)
                }
            },
            Some((_, Work::Layers(mut progress))) => match self.tower.advance(&mut progress)? {
                Poll::Ready(rows) => Ok(Step::Rows(rows)),
                Poll::Pending => {
                    self.work = Some((handle, Work::Layers(progress)));
                    Ok(Step::Layer)
                }
            },
        })
    }
}

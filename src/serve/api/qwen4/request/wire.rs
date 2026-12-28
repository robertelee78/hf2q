//! Take images and videos out of the chat before it is rendered. Leave the original text, arguments, numeric spellings and field order intact.
use super::{invalid, ApiError};
use crate::inference::vision::{unreadable, UNREADABLE_PICTURE};
use serde::Deserialize;
use serde_json::value::RawValue;
use std::{borrow::Cow, io::Write};

#[derive(Deserialize)]
struct Envelope<'a> {
    #[serde(borrow)]
    messages: Vec<Message<'a>>,
}
#[derive(Deserialize)]
struct Message<'a> {
    #[serde(borrow)]
    role: Cow<'a, str>,
    #[serde(borrow)]
    content: Option<&'a RawValue>,
}
#[derive(Deserialize)]
struct Tag<'a> {
    #[serde(borrow, rename = "type")]
    kind: Cow<'a, str>,
}
#[derive(Deserialize)]
struct Item<'a> {
    #[serde(borrow, alias = "video_url")]
    image_url: Url<'a>,
}
#[derive(Deserialize)]
struct Url<'a> {
    #[serde(borrow)]
    url: Cow<'a, str>,
}

pub(super) struct Part<'a> {
    pub param: String,
    pub data: Cow<'a, str>,
    pub video: bool,
}
pub(super) struct Wire<'a> {
    pub body: Cow<'a, [u8]>,
    pub parts: Vec<Part<'a>>,
}

pub(super) fn scan(body: &[u8]) -> Result<Wire<'_>, ApiError> {
    let envelope: Envelope =
        serde_json::from_slice(body).map_err(|_| invalid("messages", "invalid chat messages"))?;
    let last = envelope.messages.iter().rposition(|message| message.role == "user");
    let mut parts = Vec::new();
    let mut output = Vec::new();
    let mut cursor = 0;
    let mut forgotten = false;

    for (i, message) in envelope.messages.into_iter().enumerate() {
        let Some(content) = message.content.filter(|v| v.get().starts_with('[')) else {
            continue;
        };
        let items: Vec<&RawValue> = serde_json::from_str(content.get())
            .map_err(|_| invalid("messages", "invalid content"))?;
        for (j, item) in items.into_iter().enumerate() {
            let raw = item.get();
            let path = || format!("messages[{i}].content[{j}]");
            let param = path();
            let tag: Tag = serde_json::from_str(raw)
                .map_err(|_| invalid(&param, "a content part needs a type"))?;
            let video = match tag.kind.as_ref() {
                "text" => continue,
                "image_url" => false,
                "video_url" => true,
                other => {
                    return Err(ApiError::unsupported_input(
                        &param,
                        format!("Qwen4 reads text, image_url and video_url parts, not {other}"),
                    ))
                }
            };
            if !matches!(message.role.as_ref(), "user" | "tool") {
                return Err(invalid(
                    &param,
                    "images and videos belong in user messages and tool results",
                ));
            }
            let item: Item = serde_json::from_str(raw)
                .map_err(|_| invalid(&param, format!("{0} needs {0}.url", tag.kind)))?;
            let data = item.image_url.url;
            // &RawValue borrows precisely this span of body, including for escaped keys.
            let start = raw.as_ptr() as usize - body.as_ptr() as usize;
            output.extend_from_slice(&body[cursor..start]);
            cursor = start + raw.len();
            if !video && last.is_some_and(|last| i < last) && unreadable(&data) {
                write!(output, r#"{{"type":"text","text":"{UNREADABLE_PICTURE}"}}"#)
                    .expect("write to Vec");
                forgotten = true;
                continue;
            }
            write!(
                output,
                r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#,
                parts.len()
            )
            .expect("write to Vec");
            parts.push(Part { param, data, video });
        }
    }
    let body = if parts.is_empty() && !forgotten {
        Cow::Borrowed(body)
    } else {
        output.extend_from_slice(&body[cursor..]);
        Cow::Owned(output)
    };
    Ok(Wire { body, parts })
}

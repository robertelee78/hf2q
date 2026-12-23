//! Scan the public extension *before* serde_json::Value can collapse keys.
//! Leave the original text, arguments, numeric spellings and field order intact.
use super::{invalid, ApiError};
use crate::inference::vision::qwen4::video::Refusal;
use axum::http::StatusCode;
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
#[serde(deny_unknown_fields)]
struct Video<'a> {
    #[serde(rename = "type")]
    _kind: serde::de::IgnoredAny,
    #[serde(borrow)]
    media_type: Cow<'a, str>,
    #[serde(borrow)]
    data: Cow<'a, str>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Image<'a> {
    #[serde(rename = "type")]
    _kind: serde::de::IgnoredAny,
    #[serde(borrow)]
    image_url: Url<'a>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Url<'a> {
    #[serde(borrow)]
    url: Cow<'a, str>,
    #[serde(rename = "detail")]
    _detail: Option<String>,
}

pub(super) fn refused(param: &str, reason: Refusal) -> ApiError {
    let (status, code, message) = match reason {
        Refusal::Invalid => (
            StatusCode::BAD_REQUEST,
            "invalid_video",
            "Invalid Qwen4 MP4 video",
        ),
        Refusal::Unsupported => (
            StatusCode::BAD_REQUEST,
            "unsupported_video",
            "Qwen4 video input or route is unsupported",
        ),
        Refusal::Timing => (
            StatusCode::BAD_REQUEST,
            "video_timing",
            "Video needs exact constant source timing",
        ),
        Refusal::Limit => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "video_limit",
            "Qwen4 video limit exceeded",
        ),
        Refusal::Capacity => (
            StatusCode::SERVICE_UNAVAILABLE,
            "video_capacity",
            "Insufficient video capacity",
        ),
        Refusal::Cancelled => return ApiError::internal_error(),
    };
    let mut error = invalid(param, message);
    error.status = status;
    error.error.code = Some(code.into());
    error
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
    let mut parts = Vec::new();
    let mut output = Vec::new();
    let mut cursor = 0;

    for (i, message) in envelope.messages.into_iter().enumerate() {
        let Some(content) = message.content.filter(|v| v.get().starts_with('[')) else {
            continue;
        };
        let items: Vec<&RawValue> = serde_json::from_str(content.get())
            .map_err(|_| invalid("messages", "invalid content"))?;
        for (j, item) in items.into_iter().enumerate() {
            let raw = item.get();
            let path = || format!("messages[{i}].content[{j}]");
            let tag: Tag =
                serde_json::from_str(raw).map_err(|_| refused(&path(), Refusal::Invalid))?;
            if tag.kind == "text" {
                continue;
            }
            let param = path();
            let allowed = matches!(message.role.as_ref(), "user" | "tool");
            let (data, video) = match tag.kind.as_ref() {
                "hf2q_video_v1" => {
                    let v: Video =
                        serde_json::from_str(raw).map_err(|_| refused(&param, Refusal::Invalid))?;
                    if !allowed || v.media_type != "video/mp4" {
                        return Err(refused(&param, Refusal::Unsupported));
                    }

                    (v.data, true)
                }
                "image_url" if allowed => {
                    let v: Image = serde_json::from_str(raw)
                        .map_err(|_| invalid(&param, "invalid inline image"))?;
                    (v.image_url.url, false)
                }
                other
                    if other == "video"
                        || other == "video_url"
                        || other == "input_video"
                        || other.starts_with("hf2q_video") =>
                {
                    return Err(refused(&param, Refusal::Unsupported))
                }
                _ => {
                    return Err(ApiError::unsupported_input(
                        &param,
                        "unsupported Qwen4 content part",
                    ))
                }
            };
            // &RawValue borrows precisely this span of body, including for escaped keys.
            let start = raw.as_ptr() as usize - body.as_ptr() as usize;
            output.extend_from_slice(&body[cursor..start]);
            write!(
                output,
                r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#,
                parts.len()
            )
            .expect("write to Vec");
            cursor = start + raw.len();
            parts.push(Part { param, data, video });
        }
    }
    let body = if parts.is_empty() {
        Cow::Borrowed(body)
    } else {
        output.extend_from_slice(&body[cursor..]);
        Cow::Owned(output)
    };
    Ok(Wire { body, parts })
}

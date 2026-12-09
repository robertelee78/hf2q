use super::types::text_block;
use super::{invalid, EncodingError, Message, OrderedValue, IMAGE_PLACEHOLDER};

/// Merge adjacent user/tool messages without mutating the caller's history.
pub fn merge_tool_messages(messages: &[Message]) -> Vec<Message> {
    let mut merged: Vec<Message> = Vec::with_capacity(messages.len());
    for message in messages {
        let mut message = message.clone();
        match message.role.as_str() {
            "tool" => {
                let content = if message
                    .content
                    .as_ref()
                    .and_then(OrderedValue::text)
                    .is_none()
                    && message
                        .content_blocks
                        .as_ref()
                        .is_some_and(|b| !b.is_empty())
                {
                    OrderedValue::Array(message.content_blocks.take().expect("content blocks"))
                } else {
                    message
                        .content
                        .take()
                        .unwrap_or_else(|| OrderedValue::String(String::new()))
                };
                let block = OrderedValue::Object(vec![
                    ("type".into(), OrderedValue::String("tool_result".into())),
                    (
                        "tool_use_id".into(),
                        OrderedValue::String(message.tool_call_id.take().unwrap_or_default()),
                    ),
                    ("content".into(), content),
                ]);
                if let Some(previous) = merged
                    .last_mut()
                    .filter(|m| m.role == "user" && m.content_blocks.is_some())
                {
                    previous
                        .content_blocks
                        .as_mut()
                        .expect("content blocks")
                        .push(block);
                } else {
                    let mut user = Message::new("user", "");
                    user.content = None;
                    user.content_blocks = Some(vec![block]);
                    merged.push(user);
                }
            }
            "user" => {
                let blocks = message.content_blocks.take().unwrap_or_else(|| {
                    match message.content.as_ref() {
                        Some(OrderedValue::Array(blocks)) => blocks.clone(),
                        content => vec![text_block(
                            content.and_then(OrderedValue::text).unwrap_or("").into(),
                        )],
                    }
                });
                if let Some(previous) = merged
                    .last_mut()
                    .filter(|m| m.role == "user" && m.content_blocks.is_some() && m.task.is_none())
                {
                    previous
                        .content_blocks
                        .as_mut()
                        .expect("content blocks")
                        .extend(blocks);
                } else {
                    message.content_blocks = Some(blocks);
                    merged.push(message);
                }
            }
            _ => merged.push(message),
        }
    }
    merged
}

pub(super) fn sort_tool_results(messages: &mut [Message]) {
    // IDs cannot borrow the slice while we subsequently mutate it.
    let mut owned_order: Vec<(String, usize)> = Vec::new();
    for message in messages {
        if message.role == "assistant" && !message.tool_calls.is_empty() {
            owned_order.clear();
            for (index, call) in message.tool_calls.iter().enumerate() {
                if let Some(id) = call
                    .id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or(call.function.id.as_deref())
                    .filter(|s| !s.is_empty())
                {
                    if let Some((_, value)) = owned_order.iter_mut().find(|(key, _)| key == id) {
                        *value = index;
                    } else {
                        owned_order.push((id.into(), index));
                    }
                }
            }
        } else if message.role == "user" {
            let Some(blocks) = message.content_blocks.as_mut() else {
                continue;
            };
            if owned_order.is_empty()
                || blocks
                    .iter()
                    .filter(|b| b.field("type") == "tool_result")
                    .count()
                    < 2
            {
                continue;
            }
            let positions: Vec<_> = blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| (b.field("type") == "tool_result").then_some(i))
                .collect();
            let mut results: Vec<_> = positions
                .iter()
                .map(|&i| std::mem::take(&mut blocks[i]))
                .collect();
            results.sort_by_key(|b| {
                owned_order
                    .iter()
                    .find(|(id, _)| id == b.field("tool_use_id"))
                    .map_or(0, |(_, i)| *i)
            });
            for (position, result) in positions.into_iter().zip(results) {
                blocks[position] = result;
            }
        }
    }
}

pub(super) fn validate_text(message: &Message) -> Result<(), EncodingError> {
    for text in [
        message.content.as_ref().and_then(OrderedValue::text),
        message.reasoning_content.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        if text.contains(IMAGE_PLACEHOLDER) {
            return Err(invalid(
                "literal image control token in text; use image content blocks",
            ));
        }
    }
    Ok(())
}

pub(super) fn process_images(
    messages: &mut [Message],
    collect: bool,
) -> Result<Vec<OrderedValue>, EncodingError> {
    let mut images = Vec::new();
    for message in messages {
        validate_text(message)?;
        if message.content_blocks.is_none()
            && matches!(message.content, Some(OrderedValue::Array(_)))
        {
            if let Some(OrderedValue::Array(blocks)) = message.content.take() {
                message.content_blocks = Some(blocks);
            }
        }
        if let Some(blocks) = message.content_blocks.as_mut().filter(|b| !b.is_empty()) {
            process_blocks(blocks, &mut images, collect)?;
            if message
                .content
                .as_ref()
                .and_then(OrderedValue::text)
                .is_none()
            {
                let texts: Vec<_> = blocks
                    .iter()
                    .filter(|b| b.field("type") == "text")
                    .map(|b| b.field("text"))
                    .collect();
                message.content = Some(OrderedValue::String(texts.join("\n\n")));
            }
        }
    }
    Ok(images)
}

fn process_blocks(
    blocks: &mut [OrderedValue],
    images: &mut Vec<OrderedValue>,
    collect: bool,
) -> Result<(), EncodingError> {
    for block in blocks {
        match block.field("type") {
            "image" | "image_url" => {
                let image_url = block.get("image_url");
                let url = image_url
                    .and_then(OrderedValue::text)
                    .or_else(|| image_url.map(|v| v.field("url")))
                    .unwrap_or("");
                let is_url = block.field("type") == "image_url";
                let valid_source = if is_url {
                    !url.is_empty()
                } else {
                    ["source", "url", "data"]
                        .iter()
                        .any(|key| block.get(key).is_some_and(OrderedValue::truthy))
                };
                if !valid_source {
                    return Err(invalid("image block does not contain a valid source"));
                }
                if collect {
                    let mut record = OrderedValue::Object(vec![(
                        "type".into(),
                        OrderedValue::String("image".into()),
                    )]);
                    if is_url {
                        record.set("url", OrderedValue::String(url.into()));
                    } else {
                        for key in ["source", "url", "data"] {
                            if let Some(value) = block.get(key) {
                                record.set(key, value.clone());
                            }
                        }
                    }
                    images.push(record);
                }
                *block = text_block(IMAGE_PLACEHOLDER.into());
            }
            "tool_result" => {
                if block.field("content").contains(IMAGE_PLACEHOLDER) {
                    return Err(invalid("literal image control token in tool result text"));
                }
                if let Some(OrderedValue::Array(nested)) = block.get_mut("content") {
                    process_blocks(nested, images, collect)?;
                }
            }
            "text" if block.field("text").contains(IMAGE_PLACEHOLDER) => {
                return Err(invalid("literal image control token in text block"))
            }
            _ => {}
        }
    }
    Ok(())
}

/// Convert explicit `<image>path</image>` input to ordered content blocks. No files are opened.
pub fn parse_tagged_text(text: &str) -> Result<OrderedValue, EncodingError> {
    let mut rest = text;
    let mut blocks = Vec::new();
    while let Some(start) = rest.find("<image>") {
        let before = &rest[..start];
        if before.contains("</image>") {
            return Err(invalid("malformed <image>path</image> tag"));
        }
        if !before.is_empty() {
            blocks.push(text_block(before.into()));
        }
        let after = &rest[start + "<image>".len()..];
        let end = after
            .find("</image>")
            .ok_or_else(|| invalid("malformed <image>path</image> tag"))?;
        let path = &after[..end];
        if path.is_empty() {
            return Err(invalid("image path must not be empty"));
        }
        blocks.push(OrderedValue::Object(vec![
            ("type".into(), OrderedValue::String("image_url".into())),
            (
                "image_url".into(),
                OrderedValue::Object(vec![("url".into(), OrderedValue::String(path.into()))]),
            ),
        ]));
        rest = &after[end + "</image>".len()..];
    }
    if rest.contains("</image>") {
        return Err(invalid("malformed <image>path</image> tag"));
    }
    if blocks.is_empty() {
        return Ok(OrderedValue::String(text.into()));
    }
    if !rest.is_empty() {
        blocks.push(text_block(rest.into()));
    }
    Ok(OrderedValue::Array(blocks))
}

//! Declarations sort every object. Call arguments sort only their outer keys.
//! Validate before losing duplicate keys, integer precision or nested insertion order.
use crate::core::deepseek_v41_encoding::OrderedValue;
use anyhow::{ensure, Context, Result};
use indexmap::IndexMap;
use serde::{
    de::{MapAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::value::RawValue;
use std::fmt;

pub(crate) struct Fields<'a>(pub IndexMap<String, &'a RawValue>);
impl<'de> Deserialize<'de> for Fields<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Object;
        impl<'de> Visitor<'de> for Object {
            type Value = Fields<'de>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut fields = IndexMap::new();
                while let Some((key, value)) = map.next_entry::<String, &'de RawValue>()? {
                    if fields.insert(key, value).is_some() {
                        return Err(serde::de::Error::custom("duplicate Inkling JSON key"));
                    }
                }
                Ok(Fields(fields))
            }
        }
        d.deserialize_map(Object)
    }
}

pub(super) fn real(x: f64) -> Result<String> {
    Ok(
        OrderedValue::Number(serde_json::Number::from_f64(x).context("non-finite number")?)
            .python_json(),
    )
}

pub(super) fn object(raw: &RawValue, recursive: bool) -> Result<String> {
    styled(
        raw,
        if recursive {
            Style::Sorted
        } else {
            Style::Outer
        },
    )
}

/// Equal for two objects exactly when their JSON values are equal.
pub(super) fn meaning(raw: &RawValue) -> Result<String> {
    styled(raw, Style::Meaning)
}

#[derive(Clone, Copy, PartialEq)]
enum Style {
    /// Sorts the outer keys only.
    Outer,
    Sorted,
    /// Sorted, and a whole number has one spelling.
    Meaning,
}

fn styled(raw: &RawValue, style: Style) -> Result<String> {
    let mut out = String::new();
    ensure!(
        raw.get().starts_with('{'),
        "expected Inkling argument object"
    );
    write(raw, 0, style, &mut out)?;
    Ok(out)
}
fn write(raw: &RawValue, depth: usize, style: Style, out: &mut String) -> Result<()> {
    ensure!(depth < 128, "Inkling JSON nesting limit");
    let s = raw.get();
    match s.as_bytes()[0] {
        b'{' => {
            let Fields(mut fields) = serde_json::from_str(s)?;
            if depth == 0 || style != Style::Outer {
                fields.sort_keys();
            }
            out.push('{');
            for (i, (k, v)) in fields.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k)?);
                out.push(':');
                write(v, depth + 1, style, out)?;
            }
            out.push('}');
        }
        b'[' => {
            out.push('[');
            for (i, v) in serde_json::from_str::<Vec<&RawValue>>(s)?
                .iter()
                .enumerate()
            {
                if i != 0 {
                    out.push(',');
                }
                write(v, depth + 1, style, out)?;
            }
            out.push(']');
        }
        b'"' => out.push_str(&serde_json::to_string(&serde_json::from_str::<String>(s)?)?),
        b'n' | b'f' | b't' => out.push_str(s),
        _ if s.contains(['.', 'e', 'E']) && style == Style::Meaning => {
            let x: f64 = s.parse()?;
            // Beyond this, a double no longer tells whole numbers apart.
            if x.fract() == 0. && x.abs() < 9_007_199_254_740_992. {
                out.push_str(&(x as i64).to_string());
            } else {
                out.push_str(&real(x)?);
            }
        }
        _ if s.contains(['.', 'e', 'E']) => out.push_str(&real(s.parse()?)?),
        _ => out.push_str(if s == "-0" { "0" } else { s }),
    }
    Ok(())
}

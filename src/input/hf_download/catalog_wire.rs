//! Catalog wire projection keeps complete ordered sets explicit while the
//! internal member inventory remains available to single-file consumers.

use super::HubGgufCatalog;
use serde::ser::SerializeStruct;

impl serde::Serialize for HubGgufCatalog {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let choices = super::gguf_set::catalog_choices(self).map_err(serde::ser::Error::custom)?;
        let sets: Vec<_> = choices
            .iter()
            .filter(|choice| choice.unavailable_reason.is_none())
            .map(|choice| choice.set())
            .collect();
        let unavailable_sets: Vec<_> = choices
            .iter()
            .filter(|choice| choice.unavailable_reason.is_some())
            .collect();
        let mut output = serializer.serialize_struct("HubGgufCatalog", 9)?;
        output.serialize_field("schema_version", &self.schema_version)?;
        output.serialize_field("repository", &self.repository)?;
        output.serialize_field("revision", &self.revision)?;
        output.serialize_field("requires_projector", &self.requires_projector)?;
        output.serialize_field("source_weight_bytes", &self.source_weight_bytes)?;
        output.serialize_field(
            "source_uncached_weight_bytes",
            &self.source_uncached_weight_bytes,
        )?;
        output.serialize_field("artifacts", &self.artifacts)?;
        output.serialize_field("sets", &sets)?;
        output.serialize_field("unavailable_sets", &unavailable_sets)?;
        output.end()
    }
}

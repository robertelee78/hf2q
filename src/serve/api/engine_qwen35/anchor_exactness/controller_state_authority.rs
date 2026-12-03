//! Closed pre-model controller authority; no model acquisition or Native work.
use super::*;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnerDecision {
    schema:String, approved:bool, work_key:String, purpose:String,
    authorization_reference:acquisition::FileBinding, prospective_plan:acquisition::FileBinding,
    identity:Identity, registration:acquisition::FileBinding, inputs:acquisition::FileBinding,
    creation_cell:[usize;2], restore_cell:[usize;2], max_model_starts:u32, retries:u32,
    roles:[String;2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Role {
    ordinal:u64, role:String, id:String, output:PathBuf, prepared_path:PathBuf,
    claim_path:PathBuf, native_driver:acquisition::FileBinding, lease_name:String,
    claim_controller:acquisition::FileBinding, native_outer:acquisition::FileBinding,
    outer_manifest_path:PathBuf, outer_receipt_path:PathBuf,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Preservation { scope:String, receipt:acquisition::FileBinding }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProspectivePlan {
    schema:String, source_commit:String, identity:Identity, test_binary:acquisition::FileBinding,
    production_binary:acquisition::FileBinding, source_manifest:acquisition::FileBinding,
    registration:acquisition::FileBinding, inputs:acquisition::FileBinding,
    creation_cell:[usize;2], restore_cell:[usize;2], checkpoint_prefix:acquisition::FileBinding,
    limits:Limits, roles:[Role;2], max_model_starts:u32, retries:u32,
    preserved_spent_budgets:[Preservation;4],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StartClaim {
    schema:String, plan:acquisition::FileBinding, owner_decision:acquisition::FileBinding,
    role:String, ordinal:u64, id:String, output:PathBuf, prepared:acquisition::FileBinding,
    native_driver:acquisition::FileBinding, argv:Vec<String>, claimed_utc:String, nonce:String,
}
fn checked_stream_binding(binding:&acquisition::FileBinding)->Result<()> {
    ensure!(binding.path.is_absolute() && binding.sha256.len()==64
        && binding.sha256.bytes().all(|c|c.is_ascii_digit() || (b'a'..=b'f').contains(&c)), "invalid immutable file binding");
    let meta=fs::symlink_metadata(&binding.path)?;
    ensure!(meta.is_file() && !meta.file_type().is_symlink() && meta.len()>0, "immutable bound file absent/nonregular/empty");
    ensure!(crate::core::sha256::sha256_file(&binding.path)?==binding.sha256, "immutable bound file digest differs");
    Ok(())
}
fn prospective_path(path:&Path)->Result<()> {
    ensure!(path.is_absolute() && path.components().all(|c|matches!(c,std::path::Component::RootDir|std::path::Component::Normal(_))), "prospective path must be absolute and normalized");
    let mut ancestor=path;
    loop {
        match fs::symlink_metadata(ancestor) {
            Ok(meta)=>{
                ensure!(!meta.file_type().is_symlink() && ancestor.canonicalize()?==ancestor, "prospective path aliases existing storage");
                ensure!(!ancestor.ancestors().any(|p|p.join(".git").exists()), "prospective output is under source repository");
                break
            }
            Err(error) if error.kind()==std::io::ErrorKind::NotFound=>ancestor=ancestor.parent().context("prospective canonical ancestor missing")?,
            Err(error)=>return Err(error.into()),
        }
    }
    Ok(())
}
fn utc_timestamp(value:&str)->bool {
    if !value.is_ascii() || value.len()<20 {return false}
    let bytes=value.as_bytes();
    if bytes[4]!=b'-'||bytes[7]!=b'-'||bytes[10]!=b'T'||bytes[13]!=b':'||bytes[16]!=b':' {return false}
    let number=|start,end|value[start..end].parse::<u32>().ok();
    let (Some(year),Some(month),Some(day),Some(hour),Some(minute),Some(second))=
        (number(0,4),number(5,7),number(8,10),number(11,13),number(14,16),number(17,19)) else{return false};
    if year==0 || !(1..=12).contains(&month) || hour>23 || minute>59 || second>59 {return false}
    let leap=year%4==0 && (year%100!=0||year%400==0);
    let days=match month {2=>if leap{29}else{28},4|6|9|11=>30,_=>31};
    if day==0 || day>days{return false}
    let suffix=if let Some(rest)=value[19..].strip_suffix('Z'){rest}
        else if let Some(rest)=value[19..].strip_suffix("+00:00"){rest}else{return false};
    suffix.is_empty() || suffix.strip_prefix('.').is_some_and(|fraction|!fraction.is_empty() && fraction.bytes().all(|b|b.is_ascii_digit()))
}
fn validate_plan(packet:&Packet,config:&Config,authority:&OwnerDecision)->Result<()> {
    let plan:ProspectivePlan=serde_json::from_slice(&acquisition::checked_file(&authority.prospective_plan,16*1024*1024)?)?;
    ensure!(plan.schema=="hf2q.c2.controller-state-one-case-plan.v1" && plan.source_commit==config.identity.source_commit
        && plan.identity==config.identity && plan.max_model_starts==2 && plan.retries==0, "prospective current-source plan differs");
    ensure!(same_binding(&plan.registration,&config.registration) && same_binding(&plan.inputs,&packet.inputs)
        && same_binding(&plan.checkpoint_prefix,&config.checkpoint_prefix) && plan.creation_cell==config.creation_cell
        && plan.restore_cell==config.restore_cell && plan.limits==config.limits, "prospective immutable input/cell/grant differs");
    ensure!(plan.test_binary.sha256==config.identity.binary_sha256, "prospective actual test image differs");
    for file in [&plan.test_binary,&plan.production_binary,&plan.source_manifest] {checked_stream_binding(file)?;}
    const SCOPES:[&str;4]=["original-c23-seven-total","original3449-append20","current332-first-append-invalid10","original148-roster"];
    for scope in SCOPES {
        ensure!(plan.preserved_spent_budgets.iter().filter(|p|p.scope==scope).count()==1, "preserved original spent budget missing/duplicate");
    }
    for preserved in &plan.preserved_spent_budgets {checked_stream_binding(&preserved.receipt)?;}
    let mut paths:[Option<&Path>;10]=[None;10]; let mut path_count=0;
    for (ordinal,role) in plan.roles.iter().enumerate() {
        ensure!(role.ordinal==ordinal as u64 && role.role==authority.roles[ordinal]
            && !role.id.is_empty() && role.id.len()<=96 && role.id.bytes().all(|b|b.is_ascii_alphanumeric() || b"_.-".contains(&b))
            && role.lease_name==role.id, "finite role identity/lease differs");
        ensure!(plan.roles.iter().filter(|other|other.id==role.id).count()==1, "reused runtime role id");
        for path in [&role.output,&role.prepared_path,&role.claim_path,&role.outer_manifest_path,&role.outer_receipt_path] {
            prospective_path(path)?;
            ensure!(!paths[..path_count].iter().flatten().any(|old|*old==path.as_path()), "aliased prospective output/prepared/claim path");
            paths[path_count]=Some(path.as_path()); path_count+=1;
        }
        ensure!(!role.output.starts_with(&packet.model) && !role.output.starts_with(env!("CARGO_MANIFEST_DIR"))
            && !role.output.starts_with("/opt/hf2q-worktrees"), "role output overlaps protected model/source");
        if let Some(models)=packet.model.parent() {ensure!(!role.output.starts_with(models), "role output overlaps model directory");}
        checked_stream_binding(&role.native_driver)?;
        checked_stream_binding(&role.claim_controller)?;
        checked_stream_binding(&role.native_outer)?;
        ensure!(role.claim_controller.path!=role.native_driver.path && role.claim_controller.path!=role.native_outer.path
            && role.native_driver.path!=role.native_outer.path, "distinct reviewed launcher source roles required");
    }
    let own=plan.roles.iter().find(|role|role.output.join("output")==packet.output).context("actual subject output has no immutable role reservation")?;
    let claim_meta=fs::symlink_metadata(&own.claim_path)?;
    ensure!(claim_meta.is_file() && !claim_meta.file_type().is_symlink() && claim_meta.len()<=4*1024*1024, "actual start claim extent/type differs");
    let claim_raw=fs::read(&own.claim_path)?;
    ensure!(claim_raw.len()<=4*1024*1024, "actual start claim extent exceeded");
    let claim:StartClaim=serde_json::from_slice(&claim_raw)?;
    ensure!(claim.schema=="hf2q.c2.controller-state-start-claim.v1" && same_binding(&claim.plan,&authority.prospective_plan)
        && same_binding(&claim.owner_decision,&packet.owner_decision) && claim.role==own.role
        && claim.ordinal==own.ordinal && claim.id==own.id && claim.output==own.output
        && claim.prepared.path==own.prepared_path && same_binding(&claim.native_driver,&own.native_driver),
        "actual start claim differs from reserved current authority");
    ensure!(!claim.argv.is_empty() && claim.argv.iter().all(|arg|!arg.is_empty())
        && utc_timestamp(&claim.claimed_utc) && claim.nonce.len()==64
        && claim.nonce.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "actual claim argv/time/nonce absent or malformed");
    checked_stream_binding(&claim.prepared)?;
    // claim.argv is the OUTER claim-controller invocation, not libtest argv.
    // Its independent Native9 manifest/receipt join and exclusive O_EXCL/fsync
    // provenance remain obligations of the source-reviewed outer controller.
    Ok(())
}
pub(super) fn validate(packet:&Packet,config:&Config,owner:Value)->Result<()> {
    let authority:OwnerDecision=serde_json::from_value(owner)?;
    ensure!(authority.schema=="hf2q.c2.controller-state-owner-decision.v1" && authority.approved
        && authority.work_key=="robertelee78/hf2q:ADR-063:C2" && authority.purpose=="production-mixed-state-composition"
        && authority.max_model_starts==2 && authority.retries==0
        && authority.roles==["footprint-calibration","matched-cap"], "current controller-state authority schema/purpose/finite roles differ");
    ensure!(authority.identity==config.identity && same_binding(&authority.registration,&config.registration)
        && same_binding(&authority.inputs,&packet.inputs) && authority.creation_cell==config.creation_cell
        && authority.restore_cell==config.restore_cell, "current controller-state authority scope differs");
    let instruction=acquisition::checked_file(&authority.authorization_reference,4*1024*1024)?;
    ensure!(instruction.iter().any(|byte|!byte.is_ascii_whitespace()), "actual operator instruction missing/empty");
    validate_plan(packet,config,&authority)
}

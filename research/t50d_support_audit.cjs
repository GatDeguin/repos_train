// Run with Node 20+: node research/t50d_support_audit.cjs PLAN.json job.log
// Inputs: frozen producer plan, raw GitHub Actions job log. Outputs: aggregate metadata only.
const fs=require('node:fs');
function audit(plan,log){
  const lines=log.split(/\r?\n/);
  const get=tag=>lines.filter(x=>x.includes(tag+" {")).map(x=>JSON.parse(x.slice(x.indexOf(tag+" {")+tag.length+1)));
  const rows=get("T50D_RECEIPT"), summaries=get("T50D_SUMMARY"), hashes=get("T50D_HASHES");
  let checks=0;const req=(ok,msg)=>{checks++;if(!ok)throw Error(msg)};
  req(summaries.length===1&&hashes.length===1,"single terminal summary and hashes");
  const s=summaries[0];req(rows.length===plan.expected_count&&rows.length===plan.rows.length,"denominator");
  req(new Set(rows.map(r=>r.id)).size===rows.length,"unique IDs");
  req(new Set(plan.rows.map(r=>r.id)).size===rows.length,"unique plan");
  req(new Set(rows.map(r=>r.source_sha256)).size===rows.length,"unique source hashes");
  const init=()=>({clips:0,frames:0,source_bytes:0,hand_any:0,both_hands:0,left_only:0,right_only:0,neither_hand:0,zero_hand_clips:0,under_half_hand_clips:0,under_90pct_hand_clips:0,body_valid:0,body_total:0,face_valid:0,face_total:0});
  const total=init(),by={};const hex=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
  for(let i=0;i<rows.length;i++){
    const r=rows[i],p=plan.rows[i],d=r.decoded_diagnostics,m=d.mask_statistics;
    req(r.id===p.id&&r.recording===p.video_ref&&r.split===p.split&&p.split==="train","row identity");
    req(!plan.historical_calibration_recordings.includes(r.recording),"CAL exclusion");
    req(r.source_revision===plan.dataset_revision&&hex(r.source_sha256),"revision and digest");
    req(r.status==="decoded_validated"&&r.decoded&&r.binary_validated&&r.source_bytes_received&&r.attempts===1,"source success");
    req(r.source_data_persisted===false&&d.quality_filter_applied===false,"no persistence/filter");
    const n=r.observed_frames;req(n===Number(p.n_frames)&&n===r.annotation_frames&&n===d.frames&&r.frame_count_matches,"clock count");
    req(r.fps_matches&&Math.abs(r.observed_fps-Number(p.fps))<=.05&&r.observed_fps===d.fps,"fps");
    req(JSON.stringify(d.shape_xy)===JSON.stringify([n,75,2])&&JSON.stringify(d.shape_face_xy)===JSON.stringify([n,468,2]),"shape");
    req(d.finite_and_masked_zero_contract&&Object.keys(d.array_sha256).length===11&&Object.values(d.array_sha256).every(hex),"array digests");
    for(const [k,c] of Object.entries({body:33,left_hand:21,right_hand:21,face:468})){const v=m[k];req(v.total_points===n*c&&v.valid_points>=0&&v.valid_points<=v.total_points&&v.frames_all_points<=v.frames_any_point&&v.frames_any_point<=n&&v.valid_points>=v.frames_any_point&&v.valid_points>=c*v.frames_all_points&&v.valid_points<=c*v.frames_any_point,"mask count "+k);}
    const a=m.left_hand.frames_any_point,b=m.right_hand.frames_any_point,u=d.frames_any_hand,both=a+b-u;
    req(u<=n&&both>=0&&both<=Math.min(a,b)&&u>=Math.max(a,b),"inclusion exclusion");
    req(d.no_hand_observed===(u===0),"zero hand flag");
    const v={clips:1,frames:n,source_bytes:r.source_bytes,hand_any:u,both_hands:both,left_only:u-b,right_only:u-a,neither_hand:n-u,zero_hand_clips:Number(u===0),under_half_hand_clips:Number(2*u<n),under_90pct_hand_clips:Number(10*u<9*n),body_valid:m.body.valid_points,body_total:m.body.total_points,face_valid:m.face.valid_points,face_total:m.face.total_points};
    by[r.recording]??=init();for(const k in v){total[k]+=v[k];by[r.recording][k]+=v[k]}
  }
  req(total.frames===s.frames_decoded&&total.source_bytes===s.source_bytes_total&&total.zero_hand_clips===s.no_hand_observed_among_decoded,"aggregate");
  req(total.clips===s.decoded_and_annotation_validated&&s.not_fully_validated===0,"summary denominator");
  req(total.both_hands+total.left_only+total.right_only+total.neither_hand===total.frames,"partition");
  for(const [k,v] of Object.entries(by))req(v.clips===s.by_recording[k].planned&&v.clips===s.by_recording[k].decoded_validated,"recording totals");
  req(!s.source_data_persisted&&!s.corpus_cache_completed&&!s.model_training_performed&&!s.model_inference_performed&&!s.DEV_or_TEST_pose_or_text_requested,"scope");
  // Only aggregate diagnostics, no per-clip IDs, captions, geometry or recording names in output.
  return {schema:"T50D independent receipt support audit v1",source:{run:47031100934,job:143995877262,producer:"d9f11979c95280b668dda36ff0a34568ab46a8a7",reported_receipt_sha256:hashes[0]["receipts.json"]},checks_passed:checks,total,by_recording:Object.values(by).sort((a,b)=>a.clips-b.clips),interpretation:"Derived from producer metadata; no array/source digest recomputation, no new inference, no quality exclusion. Hand support means any visible landmark in a slot, not verified hand identity or semantic adequacy. No source/array retention."};
}
if(require.main===module){const [p,l]=process.argv.slice(2);console.log(JSON.stringify(audit(JSON.parse(fs.readFileSync(p,'utf8')),fs.readFileSync(l,'utf8')),null,2));}
module.exports={audit};

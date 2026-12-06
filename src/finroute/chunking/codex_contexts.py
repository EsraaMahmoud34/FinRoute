"""API-free import, checkpoint, validation and handover of Codex-authored contexts."""
import argparse,copy,hashlib,json,sqlite3,statistics,shutil
from contextlib import closing
from pathlib import Path
from finroute.chunking.chunking import language
from finroute.chunking.contextualize import atomic_json,atomic_jsonl
from finroute.core.config import PROJECT_ROOT as ROOT

def sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def load_manifest(out):
 """Rebase saved batch paths without rewriting frozen experiment manifests."""
 manifest=json.loads((out/'codex_batches/manifest.json').read_text(encoding='utf-8'))
 for item in manifest:
  for key in ('file','result'):
   saved=Path(item[key].replace('\\','/'))
   if saved.parent.name=='codex_batches':
    item[key]=str((out/'codex_batches'/saved.name).resolve())
 return manifest

def prepare_batches(out, batch_size=15):
 manifest_path=out/'codex_batches/manifest.json'
 if manifest_path.exists():return load_manifest(out)
 rows=[json.loads(s) for s in (out/'baseline.jsonl').read_text(encoding='utf-8').splitlines()]
 scopes=json.loads((out/'scopes.json').read_text(encoding='utf-8'));groups={};folder=out/'codex_batches';folder.mkdir(exist_ok=True)
 for row in rows:groups.setdefault(sha(scopes[row['chunk_id']]['prefix']),[]).append(row)
 manifest=[];loads=[0]*4
 for scope_id,group in groups.items():
  for start in range(0,len(group),batch_size):
   selected=group[start:start+batch_size];worker=min(range(4),key=lambda i:loads[i]);loads[worker]+=len(selected);number=len(manifest)
   file=folder/f'batch_{number:03d}.json';result=folder/f'batch_{number:03d}.contexts.json'
   atomic_json(file,{'scope':scopes[selected[0]['chunk_id']]['prefix'],'scope_id':scope_id,'chunks':[{'chunk_id':r['chunk_id'],'language':r['language'],'text':r['original_text'],'hierarchy':r['metadata'].get('section_hierarchy',[])} for r in selected]})
   manifest.append({'file':str(file.resolve()),'worker':worker,'chunks':len(selected),'result':str(result.resolve())})
 atomic_json(manifest_path,manifest);return manifest

def assemble(out):
 rows=[json.loads(s)for s in (out/'baseline.jsonl').read_text(encoding='utf-8').splitlines()]
 manifest=load_manifest(out)
 baseline={row['chunk_id']:row for row in rows}
 context_map={};scope_map={};issues=[];completed_batches=0
 with closing(sqlite3.connect(out/'codex_checkpoint.sqlite3')) as db:
  db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
  db.execute('CREATE TABLE IF NOT EXISTS contexts(chunk_id TEXT PRIMARY KEY,request_hash TEXT NOT NULL,scope_id TEXT NOT NULL,context TEXT NOT NULL,status TEXT NOT NULL,provenance TEXT NOT NULL)')
  template=(ROOT/'configs/prompts/contextual_codex_v1.txt').read_text(encoding='utf-8');prompt_hash=sha(template)
  fingerprint={'baseline_sha256':hashlib.sha256((out/'baseline.jsonl').read_bytes()).hexdigest(),'scopes_sha256':hashlib.sha256((out/'scopes.json').read_bytes()).hexdigest() if (out/'scopes.json').exists() else None,'prompt_sha256':prompt_hash}
  experiment_path=out/'codex_batches/experiment.json'
  if experiment_path.exists() and json.loads(experiment_path.read_text(encoding='utf-8'))!=fingerprint:
   raise ValueError('Baseline, scopes or prompt changed; existing semantic results are incompatible. Start a separate experiment directory.')
  if not experiment_path.exists():atomic_json(experiment_path,fingerprint)
  import sentencepiece as spm
  tokenizer=spm.SentencePieceProcessor(model_file=r'C:\external\bge-m3-tokenizer\sentencepiece.bpe.model')
  scopes=json.loads((out/'scopes.json').read_text(encoding='utf-8')) if (out/'scopes.json').exists() else {}
  for item in manifest:
   batch=json.loads(Path(item['file']).read_text(encoding='utf-8'));expected={r['chunk_id']:r for r in batch['chunks']};result=Path(item['result'])
   for key,chunk in expected.items():
    if key not in baseline or chunk['text']!=baseline[key]['original_text']:
     raise ValueError('Prepared batches no longer match frozen baseline; use a new experiment directory')
   if not result.exists():continue
   try:
    data=json.loads(result.read_text(encoding='utf-8-sig'))
    if set(data)!=set(expected):raise ValueError('Result IDs differ from batch IDs')
    for key,context in data.items():
     if not isinstance(context,str)or not context.strip():raise ValueError('Empty context')
     if language(context)!=expected[key]['language']:raise ValueError('Context language differs from chunk')
     if key in context_map:raise ValueError('Duplicate chunk context')
     request_hash=sha(json.dumps([expected[key],batch['scope'],prompt_hash,'Codex in-session inference'],ensure_ascii=False,sort_keys=True))
     with db:db.execute('INSERT OR REPLACE INTO contexts VALUES(?,?,?,?,?,?)',(key,request_hash,batch['scope_id'],context,'completed','Codex agent inference; no external API'))
     context_map[key]=context;scope_map[key]=(batch,request_hash)
    completed_batches+=1
   except Exception as exc:issues.append({'batch':str(result),'error':str(exc)})
 generated=[]
 for original in rows:
  key=original['chunk_id']
  if key not in context_map:continue
  row=copy.deepcopy(original);batch,request_hash=scope_map[key];row['generated_context']=context_map[key];row['contextualized_text']=context_map[key]+'\n\n'+original['original_text'];row['contextualization']={'method':'anthropic_contextual_retrieval_adapted','execution':'Codex in-session inference','external_api_used':False,'model':'current Codex session model; precise identifier not exposed','prompt_version':'codex-v1','prompt_sha256':prompt_hash,'scope_id':batch['scope_id'],'request_hash':request_hash,'context_chars':len(context_map[key])};generated.append(row)
  assert all(row[k]==v for k,v in original.items())
  assert row['contextualized_text']==row['generated_context']+'\n\n'+row['original_text']
 report={'documents':len({r['document_id']for r in rows}),'baseline_chunks':len(rows),'contextualized_chunks':len(generated),'pending_chunks':len(rows)-len(generated),'completed_batches':completed_batches,'total_batches':len(manifest),'issues':issues,'complete':len(generated)==len(rows)and not issues,'original_fields_preserved':True,'external_api_calls_for_codex_stage':0,'tokenizer':'local BGE-M3 SentencePiece without special tokens','prompt_sha256':prompt_hash,'semantic_accuracy':'Deterministic integrity checks do not establish factual entailment; source-review samples are provided.'}
 atomic_jsonl(out/'contextualized.codex.partial.jsonl',generated)
 if report['complete']:
  atomic_jsonl(out/'contextualized.codex.jsonl',generated)
  final=ROOT/'contextual retrieval/chunked';final.mkdir(parents=True,exist_ok=True)
  shutil.copy2(out/'baseline.jsonl',final/'dataset_a.baseline.jsonl');shutil.copy2(out/'contextualized.codex.jsonl',final/'dataset_b.contextualized.jsonl')
 report['context_token_measurement']='BGE-M3 local tokenizer; actual Codex session token usage is not exposed'
 for row in generated:
  row['contextualization']['context_tokens_bge']=len(tokenizer.encode(row['generated_context'],add_bos=False,add_eos=False))
  row['contextualization']['scope']={k:v for k,v in scopes.get(row['chunk_id'],{}).items() if k in ('type','char_start','char_end')}
 report['context_token_distribution_bge']={'min':min((r['contextualization']['context_tokens_bge'] for r in generated),default=0),'max':max((r['contextualization']['context_tokens_bge'] for r in generated),default=0),'mean':statistics.mean(r['contextualization']['context_tokens_bge'] for r in generated) if generated else 0}
 atomic_jsonl(out/'contextualized.codex.partial.jsonl',generated)
 if report['complete']:
  atomic_jsonl(out/'contextualized.codex.jsonl',generated)
  shutil.copy2(out/'contextualized.codex.jsonl',ROOT/'contextual retrieval/chunked/dataset_b.contextualized.jsonl')
  final_report=ROOT/'contextual retrieval/reports/report.json'
  final_report.parent.mkdir(parents=True,exist_ok=True)
  previous=json.loads(final_report.read_text(encoding='utf-8')) if final_report.exists() else {}
  current_hash=hashlib.sha256((out/'baseline.jsonl').read_bytes()).hexdigest()
  if previous.get('baseline_sha256')==current_hash:
   previous.update(report)
   atomic_json(final_report,previous)
  else:atomic_json(final_report,report)
 atomic_json(out/'codex_report.json',report)
 from finroute.chunking.export_chunk_files import export_chunks
 if report['complete']:export_chunks(ROOT/'contextual retrieval')
 return report

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','status','assemble','validate']);p.add_argument('--output',type=Path,default=ROOT/'runs/legacy/master_bge_v2');args=p.parse_args()
 if args.stage=='prepare':
  print(json.dumps({'batches':len(prepare_batches(args.output))}));return
 print(json.dumps(assemble(args.output),ensure_ascii=True,indent=2))
if __name__=='__main__':main()

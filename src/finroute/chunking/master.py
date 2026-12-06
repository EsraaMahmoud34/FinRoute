"""Deterministic token baseline and bounded-scope master experiment stages."""
import argparse,copy,json,os,re,time,statistics
from functools import lru_cache
from pathlib import Path
import sentencepiece as spm
import asyncio
import threading
from finroute.core.registry import register
from finroute.chunking.chunking import load_document,digest,language,resolve_source_path
from finroute.chunking.contextualize import load_config,atomic_json,atomic_jsonl,Enricher,source_prefix
from finroute.chunking.context_checkpoint import Checkpoint,process_lock

from finroute.core.config import PROJECT_ROOT as ROOT
MARK=re.compile(r'^\s*(?:[\(（]?\s*)?(الباب|الفصل|القسم|المادة|مادة|البند|Chapter|Section|Article|Clause)\s*[:.\-\(（]?\s*([^\n:：]{0,65})',re.I)
LEVEL={'الباب':0,'الفصل':1,'Chapter':0,'القسم':2,'Section':2,'المادة':3,'مادة':3,'Article':3,'البند':4,'Clause':4}
ENC=None

@lru_cache(maxsize=256)
def count(text):return len(ENC.encode(text,disallowed_special=()))

def units(doc):
 result=[];parents=[]
 for span in doc.spans:
  text=doc.content[span['start']:span['end']];match=MARK.match(text)
  if match and len(text.splitlines()[0])<180:
   marker=match[1];level=next((v for k,v in LEVEL.items()if k.lower()==marker.lower()),2)
   parents=[p for p in parents if p['level']<level]
   parents.append({'level':level,'title':text.splitlines()[0],'start':span['start'],'kind':marker})
  elif span['block'].get('section_path'):
   parents=[{'level':i,'title':v,'start':span['start'],'kind':'section'}for i,v in enumerate(span['block']['section_path'])]
  result.append({**span,'hierarchy':copy.deepcopy(parents),'structure_method':'marker_or_metadata'if parents else 'paragraph_fallback'})
 return result

def cut(doc,start,stop,size):
 end=min(stop,start+max(1,size*5))
 if count(doc.content[start:end])<size:end=stop
 lo,hi=start+1,end
 while lo<hi:
  mid=(lo+hi+1)//2
  if count(doc.content[start:mid])<=size:lo=mid
  else:hi=mid-1
 end=lo
 if count(doc.content[start:end])>size:raise ValueError('Tokenizer cannot fit a single source character')
 if end<stop:
  candidates=[start+m.end()for m in re.finditer(r'\n\n|\n|(?<=[.!?؟؛])\s+|\s+',doc.content[start:end])]
  candidates=[p for p in candidates if count(doc.content[start:p])>=size//2]
  if candidates:end=candidates[-1]
 return end

@register("chunker", "structure_aware")
def chunk(doc,size,overlap):
 spans=units(doc);boundaries={0,len(doc.content)}
 # Never mix independently identified articles/sections; short units stay intact.
 boundaries.update(s['start']for s in spans if MARK.match(doc.content[s['start']:s['end']]))
 bounds=sorted(boundaries);rows=[]
 for a,b in zip(bounds,bounds[1:]):
  start=a
  while start<b:
   end=b if count(doc.content[start:b])<=size else cut(doc,start,b,size)
   text=doc.content[start:end]
   touched=[s for s in spans if s['start']<end and s['end']>start]
   if text.strip():
    meta=copy.deepcopy(doc.metadata);hierarchy=touched[0]['hierarchy']if touched else []
    meta.update(char_start=start,char_end=end,page_numbers=sorted({s['page_no']for s in touched}),section_hierarchy=hierarchy,article_numbers=[p['title']for p in hierarchy if p['level']==3],ingestion_blocks=copy.deepcopy(touched),token_count=count(text),chunking={'method':'structure_aware_recursive','target_chunk_size':size,'target_overlap':overlap,'tokenizer':ENC.name})
    rows.append({'document_id':doc.document_id,'chunk_id':f'{doc.document_id}:{start:08d}-{end:08d}:{digest(text)[:12]}','language':language(text),'original_text':text,'metadata':meta})
   if end==b:break
   next_start=end
   while next_start>start and count(doc.content[next_start-1:end])<=overlap:next_start-=1
   # Keep source character offsets exact; prefer a following whitespace boundary.
   match=re.search(r'\s+',doc.content[next_start:end])
   if match:next_start+=match.end()
   start=max(start+1,next_start)
 return rows

def scope(doc,row,budget):
 start,end=row['metadata']['char_start'],row['metadata']['char_end'];spans=units(doc)
 hierarchy=row['metadata']['section_hierarchy']
 candidates=[(0,len(doc.content),'full_document')]
 for parent in hierarchy:
  following=[s['start']for s in spans if s['start']>parent['start'] and any(p['start']==s['start']and p['level']<=parent['level']for p in s['hierarchy'])]
  candidates.append((parent['start'],min(following,default=len(doc.content)),{0:'chapter',1:'chapter',2:'section',3:'article',4:'subsection'}.get(parent['level'],'section')))
 for a,b,kind in candidates:
  if a<=start and end<=b and len(doc.content[a:b].encode('utf-8'))+2000<=budget:
   return {'prefix':prefix(doc,a,b,[] if kind=='full_document' else [p for p in hierarchy if p['start']<=a]),'type':kind,'char_start':a,'char_end':b,'scope_id':digest(doc.document_id+f':{a}:{b}'),'scope_tokens':count(doc.content[a:b])}
 a,b=start,end
 for s in sorted(spans,key=lambda s:min(abs(s['start']-start),abs(s['end']-end))):
  x,y=min(a,s['start']),max(b,s['end'])
  if len(doc.content[x:y].encode('utf-8'))+2000<=budget:a,b=x,y
 return {'prefix':prefix(doc,a,b,[p for p in hierarchy if p['start']<=a]),'type':'window_fallback','char_start':a,'char_end':b,'scope_id':digest(doc.document_id+f':{a}:{b}'),'scope_tokens':count(doc.content[a:b])}

def prefix(doc,a,b,hierarchy):
 # Only identifying metadata is shared with the API; complete metadata stays in exports.
 return '<document>\n<document_metadata>'+json.dumps(doc.metadata['document'],ensure_ascii=False,sort_keys=True)+'</document_metadata>\n<section_hierarchy>'+json.dumps([p['title']for p in hierarchy],ensure_ascii=False)+'</section_hierarchy>\n<document_context>'+doc.content[a:b]+'</document_context>\n</document>'

def prepare(cfg,out,size,overlap,budget):
 root=Path(cfg['input_dir']);docs=[];inventory=[];seen={};errors=[]
 for path in sorted({p for pattern in cfg['include']for p in root.glob(pattern)if p.is_file()}):
  try:
   doc=load_document(path,root)
   if not doc:continue
   key=digest(re.sub(r'\s+',' ',doc.content).strip())
   if key in seen:inventory.append({'source':doc.metadata['source'],'excluded_duplicate_of':seen[key]});continue
   seen[key]=doc.metadata['source'];docs.append(doc)
   inventory.append({'source':doc.metadata['source'],'document_id':doc.document_id,'language':language(doc.content),'category':doc.metadata['document'].get('category',Path(doc.metadata['source']).parts[0]),'tokens':count(doc.content),'schema_keys':sorted(doc.metadata['ingestion_metadata']),'missing_fields':[k for k in ('title','issue_date','source_org')if not doc.metadata['document'].get(k)]})
  except Exception as e:errors.append({'source':str(path.relative_to(root)),'error':str(e)})
 rows=[];scopes={}
 for doc in docs:
  result=chunk(doc,size,overlap);covered=bytearray(len(doc.content))
  for row in result:
   a,b=row['metadata']['char_start'],row['metadata']['char_end'];assert row['original_text']==doc.content[a:b];assert count(row['original_text'])<=size
   covered[a:b]=b'\1'*(b-a);rows.append(row);scopes[row['chunk_id']]=scope(doc,row,budget)
  assert all(covered[i]or c.isspace()for i,c in enumerate(doc.content))
 assert len({r['chunk_id']for r in rows})==len(rows)
 atomic_jsonl(out/'baseline.jsonl',rows);atomic_json(out/'scopes.json',scopes);atomic_json(out/'inventory.json',{'documents':inventory,'errors':errors,'superseded_directories_excluded':['dataset_backups','Monetary Policy Committee/json/out jsons']})
 lengths=[count(r['original_text'])for r in rows]
 report={'documents':len(docs),'baseline_chunks':len(rows),'corpus_tokens':sum(count(d.content)for d in docs),'tokenizer':ENC.name,'target_tokens':size,'overlap_tokens':overlap,'chunk_tokens':{'min':min(lengths),'mean':statistics.mean(lengths),'max':max(lengths)},'scope_distribution':{k:sum(s['type']==k for s in scopes.values())for k in sorted({s['type']for s in scopes.values()})},'errors':errors,'completed_contexts':0,'scope_budget_tokens':budget,'execution':'Codex in-session inference; no external API'}
 atomic_json(out/'report.json',report)
 return rows,scopes,report

def main():
 global ENC
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['discover','preprocess','chunk','validate-baseline','contextualize','validate','report']);p.add_argument('--config',type=Path,default=ROOT/'configs/experiments/codex.json');p.add_argument('--output',type=Path,default=ROOT/'runs/legacy/master_bge_v2');p.add_argument('--tokenizer',default=r'C:\external\bge-m3-tokenizer');p.add_argument('--size',type=int,default=512);p.add_argument('--overlap',type=int,default=64);p.add_argument('--scope-budget',type=int,default=12000);p.add_argument('--limit',type=int,default=50);p.add_argument('--resume',action='store_true');args=p.parse_args()
 if not 0<=args.overlap<args.size:p.error('Invalid overlap')

 class LocalBGE:
  name='bge-m3-sentencepiece-local'
  def __init__(self,path):
   model=Path(path)/'sentencepiece.bpe.model'
   if not model.is_file():raise FileNotFoundError(str(model))
   self.processor=spm.SentencePieceProcessor(model_file=str(model))
  def encode(self,text,**kwargs):return self.processor.encode(text,out_type=int,add_bos=False,add_eos=False)
 ENC=LocalBGE(args.tokenizer)
 count.cache_clear()
 cfg=json.loads(args.config.read_text(encoding='utf-8-sig'));cfg['input_dir']=str((args.config.resolve().parent/cfg['input_dir']).resolve());out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 if args.stage in ['discover','preprocess','chunk']:
  if (out/'codex_batches/experiment.json').exists():
   from finroute.chunking.codex_validation import validate
   validate(out)
   frozen=[json.loads(line) for line in (out/'baseline.jsonl').read_text(encoding='utf-8').splitlines()]
   parameters=frozen[0]['metadata']['chunking']
   if parameters['target_chunk_size']!=args.size or parameters['target_overlap']!=args.overlap:
    raise ValueError('Chunk parameters changed; use a new --output experiment directory')
   current={str(p.resolve()).casefold() for pattern in cfg['include'] for p in Path(cfg['input_dir']).glob(pattern) if p.is_file() and load_document(p,Path(cfg['input_dir'])) is not None}
   manifest=json.loads((out/'active_input_manifest.json').read_text(encoding='utf-8'))
   expected={str(resolve_source_path(Path(cfg['input_dir']),entry['source']).resolve()).casefold() for entry in manifest['included']}
   if current!=expected:raise ValueError('Active input set changed; use a new experiment directory')
   print(json.dumps({'frozen_baseline_reused':True,'documents':len(expected),'chunks':len(frozen)}));return
  _,_,report=prepare(cfg,out,args.size,args.overlap,args.scope_budget);print(json.dumps(report,indent=2));return
 rows=[json.loads(s)for s in (out/'baseline.jsonl').read_text(encoding='utf-8').splitlines()];scopes=json.loads((out/'scopes.json').read_text(encoding='utf-8'));report=json.loads((out/'report.json').read_text(encoding='utf-8'))
 if args.stage=='contextualize':
  from finroute.chunking.codex_contexts import assemble
  print(json.dumps(assemble(out),indent=2));return
 elif args.stage=='validate':
  from finroute.chunking.codex_contexts import assemble
  print(json.dumps(assemble(out),indent=2));return
 print(json.dumps(report,indent=2))

if __name__=='__main__':main()

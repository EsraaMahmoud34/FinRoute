"""Offline source-span and token validation for the frozen Codex experiment."""
import hashlib,json,collections,sys
from pathlib import Path
import sentencepiece as spm

if __package__ in (None, ""):
 sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunking.chunking import load_document,language,resolve_source_path
from chunking.contextualize import atomic_json
ROOT=Path(__file__).resolve().parent
def validate(out=ROOT/'data/master_bge_v2'):
 corpus=ROOT.parent;tokenizer=spm.SentencePieceProcessor(model_file=r'C:\external\bge-m3-tokenizer\sentencepiece.bpe.model');rows=[json.loads(s)for s in(out/'baseline.jsonl').read_text(encoding='utf-8').splitlines()];documents={};covered={};last={};overlaps=[]
 manifest=json.loads((out/'active_input_manifest.json').read_text(encoding='utf-8'))
 for entry in manifest['included']:
  path=resolve_source_path(corpus,entry['source']);assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256'],'Source modified: '+entry['source']
 for row in rows:
  key=row['document_id'];path=corpus/row['metadata']['source']
  if key not in documents:documents[key]=load_document(path,corpus);covered[key]=bytearray(len(documents[key].content))
  doc=documents[key];a,b=row['metadata']['char_start'],row['metadata']['char_end'];text=doc.content[a:b];assert text==row['original_text'];n=len(tokenizer.encode(text,add_bos=False,add_eos=False));assert n==row['metadata']['token_count']and n<=512;covered[key][a:b]=b'\1'*(b-a)
  if key in last:
   assert a>last[key][0];overlap=doc.content[a:min(b,last[key][1])]if a<last[key][1]else'';overlaps.append(len(tokenizer.encode(overlap,add_bos=False,add_eos=False)))
  last[key]=(a,b)
 for key,doc in documents.items():assert all(v or c.isspace()for v,c in zip(covered[key],doc.content))
 assert len({r['chunk_id']for r in rows})==len(rows);assert max(overlaps,default=0)<=64
 report={'documents':len(documents),'chunks':len(rows),'sources_unchanged':True,'exact_source_ranges':True,'all_nonwhitespace_source_content_covered':True,'ids_unique':True,'ordering_valid':True,'all_chunk_tokens_recomputed':True,'maximum_chunk_tokens':max(r['metadata']['token_count']for r in rows),'maximum_overlap_tokens':max(overlaps,default=0),'category_documents':dict(collections.Counter(Path(d.metadata['source']).parts[0]for d in documents.values())),'language_documents':dict(collections.Counter(language(d.content)for d in documents.values()))}
 atomic_json(out/'baseline_validation.json',report);return report
if __name__=='__main__':print(json.dumps(validate(),indent=2))

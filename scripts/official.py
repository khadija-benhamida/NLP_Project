"""Official Task 1 run. Run prepare with venv and search with dl-gpu."""
import json, sys, os, random, hashlib, platform
from time import perf_counter as clock
import _path
from dsproj.utils import ROOT, out_dir
from dsproj.data import group_dialogues
from dsproj.part_b_data import fingerprint
from dsproj.development import load_development
from dsproj.lead2 import lead2
from dsproj.search import Search, opinion, collection_summaries
from dsproj.bm25 import BM25
from dsproj.setting import classify_setting
from dsproj.hybrid_setting import hybrid, exemplars
from dsproj.semantic import Encoder, SemanticIndex
from dsproj.transformer_polarity import RobertaScorer, segments, classify

D=out_dir("part_b","official")
Q=ROOT/"scripts/official_queries.json"
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,str(ROOT/".cache/sbert-libs"))

def save(name,data):
    (D/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")

def load(name):
    return json.loads((D/name).read_text(encoding="utf8"))

def prepare():
    from dsproj.polarity import VaderPolarity
    import pyarrow as pa
    from pathlib import Path
    protocol=dict(queries=json.loads(Q.read_text()),sha256=hashlib.sha256(Q.read_bytes()).hexdigest(),
                  seed=42,method="roberta",mode="hard",k=10,missing="zero",python=platform.python_version())
    if (D/"protocol.json").exists():
        assert protocol==load("protocol.json")
    save("protocol.json",protocol)
    items=[]
    for split in ("validation","test"):
        path,=(Path.home()/".cache/huggingface/datasets/knkarthick___dialogsum").rglob("dialogsum-"+split+".arrow")
        items.extend(group_dialogues(pa.ipc.open_stream(str(path)).read_all().to_pandas()))
    assert len(items)==1000 and fingerprint(items)==json.loads((D.parent/"integrity.json").read_text())["sha256_id_dialogue"]["official"]
    data={i["id"]:i["turns"] for i in items}
    save("turns.json",data)
    save("sample.json",random.Random(42).sample(sorted(data),80))
    t=clock()
    summaries=[dict(id=i["id"],prediction=lead2(i)) for i in items]
    lead=clock()-t
    save("lead2.json",summaries)
    t=clock()
    model=VaderPolarity()
    pred={i["id"]:opinion(model.predict(i),"vader") for i in items}
    save("prepare_cost.json",dict(lead2_s=lead,vader_s=clock()-t))
    save("vader.json",pred)

def build():
    import torch, numpy as np, psutil, transformers
    from fetch_sentiment import PATH
    torch.manual_seed(42)
    items=[dict(id=k,turns=v) for k,v in load("turns.json").items()]
    costs=load("prepare_cost.json")
    costs.update(cpu=platform.processor(),gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                 torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__)
    t=clock()
    with (PATH/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()=="9efebad6b828ab4a1d1a33d55bd2b9623d1904f157b16921c0f31a41806939c8"
    m=RobertaScorer(PATH)
    costs["roberta_load_s"]=clock()-t
    t=clock()
    scores=m.score(list(dict.fromkeys(p["clause"] for i in items for p in segments(i))))
    opinions={i["id"]:opinion(classify(i,scores),"transformer") for i in items}
    costs["roberta_s"]=clock()-t
    save("roberta.json",opinions)
    del m
    t=clock()
    enc=Encoder()
    costs["encoder_load_s"]=clock()-t
    t=clock()
    idx=SemanticIndex(items,enc,ROOT/".cache/official")
    costs.update(sbert_index_s=clock()-t,cache_hit=idx.hit,coverage=idx.stats)
    t=clock()
    bm=BM25(items)
    costs["bm25_index_s"]=clock()-t
    t=clock()
    dev=SemanticIndex(load_development(),enc,ROOT/".cache/part_b")
    bank=exemplars(dev.ids,dev.matrix,list(map(json.loads,(D.parent/"setting_dev.jsonl").read_text().splitlines())))
    lexical=[classify_setting(i) for i in items]
    settings=hybrid(lexical,idx.matrix,bank)
    for r,l in zip(settings,lexical):
        if r["source"]=="lexical":
            r["cues"]=l["evidence"][r["setting"]]
    costs["settings_with_anchor_load_s"]=clock()-t
    save("settings.json",settings)
    summaries=collection_summaries(ROOT/"outputs/predictions",idx.ids)
    engine=Search(items,dict(bm25=bm,sbert=idx),dict(roberta=opinions,vader=load("vader.json")),
                  {r["id"]:r for r in settings},summaries)
    return engine,costs

def benchmark():
    import numpy as np,torch,psutil
    engine,costs=build()
    queries=load("protocol.json")["queries"]
    runs=[]
    for method in ("bm25","sbert"):
        times=[]
        for rep in range(6):
            for j,(q,p,s,_) in enumerate(queries,1):
                t=clock()
                result=engine.search(q,method=method,polarity_method="roberta",polarity=p,setting=s)
                if rep:
                    times.append(1000*(clock()-t))
                else:
                    runs.append(dict(qid=j,**result))
        costs[method+"_ms"]=dict(n=len(times),median=np.median(times),p95=np.percentile(times,95))
    costs.update(peak_gpu=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                 peak_process=psutil.Process().memory_info()._asdict().get("peak_wset"))
    save("costs_cached.json" if costs["cache_hit"] else "costs.json",costs)
    pool=sorted({(r["qid"],h["id"]) for r in runs for h in r["results"]})
    random.Random(42).shuffle(pool)
    if (D/"ranked.json").exists():
        def ranking(rows):
            return [(r["qid"],r["method"],[h["id"] for h in r["results"]]) for r in rows]
        if ranking(runs)!=ranking(load("ranked.json")):
            raise ValueError("Ranking changed. Preserve the original evaluation and review separately.")
    else:
        save("ranked.json",runs)
    save("ranked_t5base_final.json",runs)
    if not (D/"pool.json").exists():
        save("pool.json",pool)

if __name__=="__main__":
    {"prepare":prepare,"search":benchmark}[sys.argv[1]]()

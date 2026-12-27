"""Search the frozen official collection without modifying the experiment."""
import argparse
from official import D, ROOT, load, Search, BM25, Encoder, SemanticIndex, json
from dsproj.search import collection_summaries
from dsproj.synthesis import synthesize
from dsproj.semantic_reasons import extractor, load_candidates
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--method",choices=["bm25","sbert"],default="bm25")
    parser.add_argument("--polarity-method",choices=["vader","roberta"],default="roberta")
    parser.add_argument("--setting")
    parser.add_argument("--polarity")
    parser.add_argument("--mode",choices=["hard","soft"],default="hard")
    parser.add_argument("--reasons",choices=["lexical","clause_only","semantic","hybrid"],
                        default="hybrid",help="Reason extraction after ranking (default: hybrid)")
    parser.add_argument("--limit",type=int,default=10)
    parser.add_argument("--summaries",type=Path,help="Override both Part A files with one complete JSON array")
    args=vars(parser.parse_args())
    data=load("turns.json")
    items=[dict(id=k,turns=v) for k,v in data.items()]
    override=args.pop("summaries")
    reasons=args.pop("reasons")
    summaries=collection_summaries(ROOT/"outputs/predictions",data,override)
    method=args["method"]
    polarity=args["polarity_method"]
    index=BM25(items) if method=="bm25" else SemanticIndex(items,Encoder(),ROOT/".cache/official")
    engine=Search(items,{method:index},{polarity:load(polarity+".json")},
                  {x["id"]:x for x in load("settings.json")},summaries)
    result=engine.search(**args)
    result["summary_source"]=override.name if override else "t5base_final"
    result["reason_method"]=reasons
    candidates={}
    if reasons!="lexical" and result["results"]:
        try:
            candidates=load_candidates(D.parent/"reasons",data)["candidates"]
        except (FileNotFoundError,ValueError) as error:
            parser.error(f"{error}. Rebuild with scripts/reason_experiment.py --official or use --reasons lexical.")
    result["synthesis"]=synthesize(result["results"],data,reason_extractor=extractor(reasons,candidates))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()

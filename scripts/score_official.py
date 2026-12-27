"""Score immutable ranked runs against AI or independently reviewed references."""
import json, re, sys, hashlib
from pathlib import Path
from statistics import mean
from collections import Counter
import openpyxl as xl
from openpyxl.styles import Alignment, PatternFill, Font
from openpyxl.worksheet.datavalidation import DataValidation

D = Path(__file__).resolve().parents[1]/"outputs/part_b/official"
L = ["positive","negative","neutral","mixed"]
def read(name):
    return json.loads((D/(name+".json")).read_text(encoding="utf8"))

def save(name,obj):
    (D/(name+".json")).write_text(json.dumps(obj,indent=2),encoding="utf8")

def metrics(y,p):
    assert len(y)==len(p)>0 and set(y+p)<=set(L)
    m=[[sum(a==i and b==j for a,b in zip(y,p)) for j in L] for i in L]
    rows={}
    for i,c in enumerate(L):
        a,b=sum(m[i]),sum(r[i] for r in m)
        t=m[i][i]
        rows[c]=dict(support=a,precision=t/(b or 1),recall=t/(a or 1),f1=2*t/(a+b or 1))
    return dict(accuracy=sum(m[i][i] for i in range(4))/len(y),
                macro_f1=mean(r["f1"] for r in rows.values()),classes=rows,matrix=m)

def agreement(a,b):
    observed=metrics(a,b)["accuracy"]
    expected=sum(a.count(c)*b.count(c) for c in L)/len(a)**2
    return dict(n=len(a),observed=observed,kappa=(observed-expected)/(1-expected) if expected<1 else None)

def style(s,widths):
    s.freeze_panes="C2"
    s.auto_filter.ref=s.dimensions
    for i,w in enumerate(widths,1):
        s.column_dimensions[xl.utils.get_column_letter(i)].width=w
    for row in s:
        for cell in row:
            cell.alignment=Alignment(wrap_text=True,vertical="center")
            if cell.row==1:
                cell.fill=PatternFill("solid",fgColor="123656")
                cell.font=Font(color="FFFFFF",bold=True)
            elif cell.column in (3,4,5,6):
                cell.fill=PatternFill("solid",fgColor="E1F4F2")

def workbook(name,groups):
    w=xl.Workbook()
    t=w.active
    t.title="Dialogues"
    t.append(["ID","Turn","Speaker","Original text"])
    links={}
    for kind,rows in groups:
        s=w.create_sheet(kind,0)
        s.append(["ID","Query ID","Label","Evidence (turns)","Uncertain","Notes / target","Original evidence for initial decision","Query and scope"])
        for i,q,label,refs,flag,note in rows:
            if i not in links:
                links[i]=t.max_row+1
                for j,(speaker,x) in enumerate(turns[i],1):
                    t.append([i,j,speaker,x])
                    t.row_dimensions[t.max_row].height=20*(2+len(x)//80)
            quotes=[]
            for ref in refs.split():
                j=int(ref.rstrip("+-="))
                assert 1<=j<=len(turns[i]),(i,ref)
                speaker,x=turns[i][j-1]
                quotes.append(f"{ref} {speaker} {x}")
            s.append([i,q,label,refs,flag,note,"\n".join(quotes)," | ".join(filter(None,queries[q-1])) if q else ""])
            k=s.max_row
            s[f"A{k}"].hyperlink=f"#Dialogues!A{links[i]}"
            s[f"A{k}"].style="Hyperlink"
            s.row_dimensions[k].height=min(400,105+sum(len(x)//65*16 for x in quotes))
        for col,options in [("C",L if kind=="Polarity" else ["0","1"]),("E",["yes","no"])]:
            v=DataValidation(type="list",formula1='"'+','.join(options)+'"',showErrorMessage=True)
            s.add_data_validation(v)
            v.add(f"{col}2:{col}{s.max_row}")
        style(s,[18,12,16,16,14,44,80,48])
    style(t,[18,10,19,100])
    w.active=0
    w.properties.title=name
    if not (D/name).exists():
        w.save(D/name)

def make():
    for key,h in zip(("sample","pool"),("143eeb84aa1438d9a5869b0b6cdb25dc29aec461c90d705dfb3cb625bbcc1e95","227209230a8695c51f10303702cea3747421fe79c4f6415b88524a4bf55c68d1")):
        assert hashlib.sha256((D/(key+".json")).read_bytes()).hexdigest()==h
    a,b=[],[]
    def lines(k):
        return (D/("ai_"+k+".txt")).read_text().splitlines()
    for i,line in zip(sample,lines("polarity"),strict=True):
        code,rest=line.split(" ",1)
        refs=re.match(r"(?:\d+[+=-] )+",rest)[0]
        a.append([i,None,dict(zip("pgnm",L))[code[0]],refs.strip(),"yes" if "?" in code else "no",rest[len(refs):]])
    for (q,i),line in zip(pool,lines("relevance"),strict=True):
        label,refs,note=line.split(" ",2)
        b.append([i,q,int(label),refs.replace(","," "),"",note])
    workbook("AI_preliminary.xlsx",[("Relevance",b),("Polarity",a)])
    for name,rows in [("A",a),("B",a[:30]),("relevance",b)]:
        workbook("blind_"+name+".xlsx",[("Relevance" if rows is b else "Polarity",[r[:2]+[""]*4 for r in rows])])
    return [r[2] for r in a],{(r[1],r[0]):r[2] for r in b}

def labels(path,kind,keys):
    s=xl.load_workbook(path,read_only=True)[kind]
    d={}
    for i,q,v,*rest in list(s.values)[1:]:
        assert (q,i) not in d and str(v) in (L if kind=="Polarity" else ["0","1"]),(i,v)
        d[q,i]=v
    assert set(d)==set(keys)
    return [d[k] for k in keys]

def score(y,rel,origin):
    out={"reference":origin,"order":L}
    preds=[[read_map[i]["polarity"] for i in sample] for read_map in map(read,["vader","roberta"])]
    for name,p in zip(["vader","roberta"],preds):
        out[name]=metrics(y,p)
    out["model_agreement"]=agreement(*preds)
    out["audit"]=[dict(id=i,reference=r,vader=v,roberta=t,turns=len(turns[i]))
                  for i,r,v,t in zip(sample,y,*preds)]
    runs=read("ranked")
    assert len(runs)==12 and {(r["qid"],h["id"]) for r in runs for h in r["results"]}==set(rel)
    for method in ["bm25","sbert"]:
        rows=[]
        for r in runs:
            if r["method"]!=method:
                continue
            q=r["qid"]
            hits=[int(rel[q,h["id"]]) for h in r["results"]]
            assert len(hits)==r["returned"]<=10 and r["mode"]=="hard" and r["polarity_method"]=="roberta"
            rows.append(dict(q=q,hits=hits,p5=sum(hits[:5])/5,p10=sum(hits)/10))
        assert [x["q"] for x in rows]==list(range(1,7))
        out[method]=dict(rows=rows,**{k:mean(r[k] for r in rows) for k in ("p5","p10")})
    return out

turns,sample,pool,queries=map(read,["turns","sample","pool","protocol"])
queries=queries["queries"]
keys=[(None,i) for i in sample]
if __name__=="__main__":
    args=sys.argv[1:]
    if not args:
        save("AI_metrics",score(*make(),"AI only, preliminary"))
    elif args[0]=="agreement":
        a=labels(args[1],"Polarity",keys)[:30]
        b=labels(args[2],"Polarity",keys[:30])
        conflicts=[[i,x,z] for i,x,z in zip(sample,a,b) if x!=z]
        save("agreement",dict(**agreement(a,b),conflicts=conflicts))
        log=D/"adjudication.xlsx"
        if not log.exists():
            w=xl.Workbook()
            s=w.active
            s.append(["ID","A","B","Final","Reviewer","Reason and evidence"])
            for row in conflicts:
                s.append(row+[None]*3)
            style(s,[16,14,14,16,24,80])
            w.save(log)
    else:
        p=labels(args[0],"Polarity",keys)
        pairs=list(map(tuple,pool))
        r=labels(args[-1],"Relevance",pairs)
        save("reviewed_metrics",score(p,dict(zip(pairs,r)),args))

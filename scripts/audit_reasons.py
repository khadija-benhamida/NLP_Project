"""AI-assisted review of the frozen exploratory outputs. No decisions feed inference."""
from collections import Counter
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

OUT = Path(__file__).resolve().parents[1]/"outputs/part_b/reasons"

# Keyed by the cited turn and exact reason family. No default acceptance of new outputs.
REVIEW = {
    ("test_298",10,"style"): ("yes","The speaker calls the view beautiful. The target is scenery."),
    ("test_3",7,"style"): ("unclear","The speaker hopes the necklace and dress look good. The clearer compliment comes in the next turn."),
    ("dev_479",2,"food"): ("yes","Explicit praise of the meal. This dialogue closely resembles test_480."),
    ("test_480",2,"food"): ("yes","Explicit praise of the meal. Retain the ID but check distinct text support."),
    ("test_294",4,"food"): ("yes","The speaker calls the meal great despite the separate illness report."),
    ("test_294",5,"food"): ("yes","The listener positively evaluates the meal just described."),
    ("test_298",4,"enjoyment"): ("yes","The participant says they had a great time."),
    ("test_166",9,"enjoyment"): ("unclear","A prediction of someone else's future enjoyment. No personal experience is stated."),
    ("test_3",2,"enjoyment"): ("unclear","A host anticipates a guest's enjoyment. This is a welcome."),
    ("dev_457",5,"food"): ("yes","The server promotes fresh seafood and recommends shrimp. This is the server's view."),
    ("test_330",9,"food"): ("yes","The server praises the duck. This is a recommendation."),
    ("test_330",1,"food"): ("no","Tasty is part of the restaurant's name. Praise elsewhere cannot validate this citation."),
    ("dev_157",5,"style"): ("no","A generalization about women and a store preference do not praise a particular item's appearance."),
    ("dev_409",1,"style"): ("no","The speaker attributes popularity to fame, without praising appearance."),
    ("test_342",6,"style"): ("yes","The speaker praises the skirt's color and appearance."),
    ("dev_380",9,"style"): ("yes","The speaker evaluates how the shoes look."),
    ("dev_185",16,"style"): ("yes","The previous speaker proposes a tie. The reply praises its appearance but objects to cost."),
    ("test_181",5,"cost"): ("no","A problem using the payment method does not imply a high price."),
    ("test_268",18,"cost"): ("no","The shopper questions authenticity after hearing a lower price. A separate turn mentions US prices."),
    ("test_342",8,"cost"): ("yes","The rejection immediately follows the quoted skirt price of 400 dollars."),
    ("dev_185",8,"cost"): ("yes","The customer explicitly asks for a cheaper wallet."),
}


def family(aspect):
    return {"appealing appearance":"style","appealing style or appearance":"style",
            "food or taste":"food","enjoyment or excitement":"enjoyment",
            "enjoyable experiences":"enjoyment","high cost":"cost"}[aspect]


def write_sheet(sheet, widths):
    sheet.freeze_panes="C2"
    sheet.auto_filter.ref=sheet.dimensions
    for i,width in enumerate(widths,1):
        sheet.column_dimensions[sheet.cell(1,i).column_letter].width=width
    for row in sheet:
        h=row[0].row
        sheet.row_dimensions[h].height=36 if h==1 else max(58, max(
            16*(2+len(str(c.value))//max(1,int(w*.85))) for c,w in zip(row,widths)))
        for c in row:
            c.alignment=Alignment(wrap_text=True,vertical="center")
            bg="123656" if h==1 else ("E9F3F3" if h%2==0 else "FFFFFF")
            if c.value in ("yes","no","unclear"):
                bg={"yes":"CCF5DC","no":"FED8CF","unclear":"FFE8BE"}[c.value]
            c.fill=PatternFill("solid",fgColor=bg)
            if h==1:
                c.font=Font(color="FFFFFF",bold=True)


def main():
    comparison=json.loads((OUT/"official_comparison.json").read_text(encoding="utf8"))
    turns=json.loads((OUT.parent/"official/turns.json").read_text(encoding="utf8"))
    w=Workbook()
    overview=w.active
    overview.title="Exploratory comparison"
    overview.append(["Reason method","Rankings","With a candidate","With supported recurrence",
                     "Candidate groups","Supported groups","Exact counts after review","Citations","Supported citations"])
    runs=w.create_sheet("Syntheses")
    runs.append(["Reason method","Ranking","Q","Request","Automatic text","Groups supported / proposed"])
    log=w.create_sheet("Citation review")
    log.append(["Reason method","Ranking","Q","Sign","Group","ID","Turn","Speaker","Cue","Preceding turn used",
                "Original turn","Cosine","Margin","Nearest training ID","AI support","Assessment","Optional reviewer decision"])
    result={"source":"AI-assisted exploratory review of frozen outputs",
            "rubric":"Require the stated sign and specific target in context. Exclude unclear. A recurring claim needs two distinct supported texts. No exhaustive recall labels.",
            "methods":{},"review":[]}
    seen=set()
    for method,stats in comparison.items():
        n=Counter()
        for r in stats["runs"]:
            supported=total=0
            for sign,claims in r["reasons"].items():
                for c in claims:
                    total+=1
                    valid=set()
                    docs=set()
                    for e in c["evidence"]:
                        key=e["id"],e["turn"],family(c["name"])
                        verdict,note=REVIEW[key]
                        seen.add(key)
                        n[verdict]+=1
                        if verdict=="yes":
                            valid.add(e["id"])
                            docs.add(" ".join(" ".join(x.split()).casefold() for _,x in turns[e["id"]]))
                        log.append([method,r["method"],r["qid"],sign,c["name"],e["id"],e["turn"],e["speaker"],e["cue"],
                                    e.get("previous",{}).get("text"),e["text"],
                                    round(e["cosine"],3) if "cosine" in e else None,
                                    round(e["margin"],3) if "margin" in e else None,e.get("anchor_id"),verdict,note,None])
                    supported += int(len(docs)>=2)
                    n["exact"]+=int(len(docs)>=2 and len(valid)==c["count"])
                    result["review"].append(dict(extractor=method,ranking=r["method"],qid=r["qid"],
                        sign=sign,reason=c["name"],automatic=c["count"],supported_ids=sorted(valid),
                        recurring=len(docs)>=2))
            n["supported_groups"]+=supported
            n["supported_runs"]+=int(supported>0)
            runs.append([method,r["method"],r["qid"],r["query"],r["text"],f"{supported} / {total}"])
        assert n["yes"]+n["no"]+n["unclear"]==stats["citations"]
        result["methods"][method]={**{k:v for k,v in stats.items() if k!="runs"},**n}
        overview.append([method,stats["total"],stats["with_reason"],n["supported_runs"],stats["groups"],
                         n["supported_groups"],n["exact"],stats["citations"],n["yes"]])
    assert set(REVIEW)==seen
    write_sheet(overview,[19,13,18,19,17,17,17,14,16])
    write_sheet(runs,[18,13,6,32,78,18])
    write_sheet(log,[17,12,5,12,25,14,8,15,27,36,64,10,10,16,13,52,15])
    validation=DataValidation(type="list",formula1='"yes,no,unclear"',showErrorMessage=True)
    log.add_data_validation(validation)
    validation.add(f"Q2:Q{log.max_row}")
    file=OUT/"reason_audit.xlsx"
    if not file.exists():
        w.save(file)
    (OUT/"reason_audit.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    for row in overview.values:
        print(*row)


if __name__=="__main__":
    main()

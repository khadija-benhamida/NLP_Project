"""Reproduce the fixed training-only qualitative review sample."""
import json
import random
from collections import Counter

import _path
from dsproj.utils import out_dir

# AI judgments on proposed settings, not independent gold annotations.
REVIEWS = {
    "accepted": """7836 ? Library reservation, academic purpose unspecified
1051 + Choosing a birthday dress in a store
287 ? Exercise is only part of a broader diet and activity survey
9271 + Serving drinks with a meal
3323 + Seller offers shirts to a reluctant buyer
2910 + Guest requests a room for tonight and accepts the rate
2668 + Customer asks about loan interest rates
1504 - Oversleeping and a lift to work, no educational interaction
9171 + Hotel room booking
968 - Inquiry about a house sale, office only a meeting location
8302 + Returning a defective sweater
11379 + Customer chooses perfume
6566 - Household grocery list, no restaurant service
880 + Weekend hunting invitation
7264 + Interview for a sales position
5134 + Flight tickets to Canada""",
    "relaxed_only": """426 + Evening hobbies
402 + Choir participation
1352 + Restaurant leftovers and tea request
2913 + Late arrival to class
3050 - Looking for an apartment, not booking transport
6553 ? Medical observation after a fire but also family concern
8416 - Grilling for guests, no commercial service
392 - Parent and child negotiating dessert
7265 ? Parking near home, no clear travel transaction
2674 ? Countryside outing competes with a missed study session
9915 + Temporary office assignment
9065 - Cooking at home
9747 + Dental treatment and insurance
7145 - Choosing drinks for a private party
5580 ? Social recognition through a professional connection
2958 + Resolving a class schedule conflict""",
}


def main():
    out = out_dir("part_b")
    rows = list(map(json.loads,(out/"hybrid_setting_dev.jsonl").read_text().splitlines()))
    rng = random.Random(42)
    audit = {}
    for group, notes in REVIEWS.items():
        candidates = [r for r in rows if (r["source"]=="semantic" if group=="accepted" else
            r["source"]=="weak" and r["cosine"]>=.55 and r["margin"]>=.08)]
        reviewed = []
        for r,line in zip(rng.sample(candidates,16),notes.splitlines(),strict=True):
            num,verdict,reason = line.split(" ",2)
            assert r["id"]=="train_"+num
            reviewed.append(dict(**r,verdict=verdict,note=reason))
        audit[group]=dict(counts=Counter(r["verdict"] for r in reviewed),reviews=reviewed)
    print([a["counts"] for a in audit.values()])
    (out/"hybrid_setting_review.json").write_text(json.dumps(dict(
        origin="AI qualitative training review, seed 42. + supported, - mismatch, ? ambiguous",
        groups=audit),indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

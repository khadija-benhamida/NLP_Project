"""Interpretable English interaction settings. Scores count distinct cue groups."""
import re

# The first group identifies distinctive phrases. Each later group adds one vote.
PATTERNS = {
    "personal": [
        r"girlfriend|boyfriend|wedding|marry|married|marriage|divorce|break up|dating|happy birthday|anniversary|fianc[e\u00e9]e?|housework|house cleaning",
        r"husband|wife|darling|honey|sweetie|mom|dad|mother|father",
        r"son|daughter|sister|brother|kids|children|parents",
        r"family|home|house|apartment|chores|cleaning",
        r"love|relationship|lonely|friends|miss you"],
    "banking": [
        r"bank account|open an account|checking account|savings account|bank teller|atm|exchange rate|withdraw\w*|deposit|mortgage|bank loan|wire transfer",
        r"bank|banking|account",
        r"balance|interest|cash|currency|loan|credit|debit",
        r"transfer|exchange|money|dollars|yuan",
        r"card|check|cheque|payment|identification"],

    "restaurant": [
        r"restaurant|waiter|waitress|menu|main course|take your order|order now|table for|appetizers?|wine list|food order|order (?:a |some )?food|what would you like today|ready to order",
        r"dessert|soup|salad|steak|pizza|hamburger|sandwich",
        r"order|bill|check please|serve|served|tip",
        r"drink|coffee|juice|wine|beer|soda",
        r"i'd like|can i get|would you like|anything else|let me get"],
    "healthcare": [
        r"doctor|dentist|hospital|clinic|pharmacy|prescri\w+|surgery|medical|nurse|patient|ambulance",
        r"fever|cough|headache|toothache|pain|hurts?|symptoms?|sick|sore",
        r"medicine|pills?|tablets?|antibiotics?|treatment|doses?",
        r"blood|temperature|throat|tooth|stomach|teeth",
        r"appointment|examine|checkup|x-ray|twice a day"],
    "workplace": [
        r"job interview|interview for|apply for (?:the |this |a )?(?:position|job)|at work|office hours at work|paycheck|business meeting|salary|employer|employee\w*|colleague\w*|co-workers?|boss|overtime|promotion|resign\w*|hiring|job offer|resume|vacancy|pay raise",
        r"company|department|corporate|business",
        r"job|position|career|work experience|qualifications",
        r"manager|director|staff|secretary|team|office",
        r"project|meeting|deadline|report|presentation|client|contract|interview"],
    "shopping": [
        r"auction|bidding|ebay|resell|re-sell|refund|cashier|on sale|shopping|shop assistant|receipt|fitting room|price tag|try (?:it |them |this )?on|store|supermarket|credit card|discount",
        r"buy|sell|re-sell|purchase|exchange|return|ordering",
        r"price|expensive|cheap|costs?|how much|pay|dollars|yuan",
        r"bidding|size|color|brand|model|pair|shirt|shoes|dress|item|product",
        r"how much is|i'll take|can i help you|anything else|in stock|warranty"],
    "leisure": [
        r"dance with|have this dance|playing the|music do you like|music festival|picnic|hiking|camping|skating|concert|cinema|movie\w*|hobby|hobbies|festival|basketball|football|play tennis|swimming|golf|fishing|skiing",
        r"weekend|free time|spare time|holiday|vacation",
        r"tennis|music|piano|violin|guitar|game|sports?|film|dance|party|race",
        r"beach|park|mountains?|seashore|lake",
        r"join|fun|enjoy|play|tickets?|invited"],
    "travel": [
        r"room service|visa office|the fare|railway station|airport|airline\w*|boarding pass|flight|hotel|check-in|check-out|passport|taxi|train station|bus stop|round trip|luggage|baggage",
        r"train|bus|plane|subway|railway|car rental",
        r"reservation|book a room|single room|double room|room number|front desk",
        r"destination|arrive|departure|depart|platform|gate|fare",
        r"trip|travel|tour|tourist|ticket|suitcase"],
    "education": [
        r"university|professor|campus|classroom|homework|textbook|school|college|lecture|tuition|semester|dormitory",
        r"students?|teacher|classmates?",
        r"study|studies|graduate|graduation|major",
        r"course|exam|grades?|assignment|lesson|class|test",
        r"library|scholarship|syllabus|academic|essay|thesis"],
}
RULES = {label: [re.compile(r"\b(?:" + pat + r")\b") for pat in patterns]
         for label, patterns in PATTERNS.items()}


def classify_setting(item):
    turns = [re.sub(r"\s*['’]\s*", "'", text.casefold()) for _, text in item["turns"]]
    hits = {}
    for label, rules in RULES.items():
        evidence = []
        for j, rule in enumerate(rules):
            for turn, text in enumerate(turns, 1):
                match = rule.search(text)
                if match:
                    evidence.append(dict(turn=turn, cue=match.group(), weight=3 if j == 0 else 1))
                    break
        if evidence:
            hits[label] = evidence
    scores = {label:sum(e["weight"] for e in ev) for label, ev in hits.items()}
    best = max(scores.values(), default=0)
    winners = [k for k,v in scores.items() if v == best]
    setting = winners[0] if best >= 3 and len(winners)==1 else "other"
    return dict(id=item["id"], setting=setting, scores=scores, evidence=hits,
                reason="insufficient" if best < 3 else "tie" if len(winners)>1 else "matched")


def filter_setting(rows, setting=None):
    if setting is not None and setting not in {*RULES, "other"}:
        raise ValueError("Unknown setting")
    return [row for row in rows if setting is None or row["setting"] == setting]

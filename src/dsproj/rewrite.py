"""Rule-based dialogue -> third-person rewriting (classical system). Hand-written rules only, no model, no download.

  "Could you please open the window?"      -> #Person1# asks #Person2# to open the window.
  "Do you like jazz?"                      -> #Person1# asks #Person2# if #Person2# likes jazz.
  "What are you doing tonight?"            -> #Person1# asks #Person2# what #Person2# is doing tonight.
  "Let's go shopping."                     -> #Person1# suggests going shopping.
  "I'd like to book a room."               -> #Person1# wants to book a room.
  "It's too expensive."                    -> #Person1# says it's too expensive. / #Person1# tells #Person2# it's ...

`realize` returns every wording the rules allow, as (text, act); the supervised ranker chooses between them.
Main entry points: normalize, split_sentences, clauses, realize.
"""
import re

# ---------------------------------------------------------------- text clean-up and segmentation
ABBR = r"(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bMrs\.)(?<!\b[A-HJ-Z]\.)"
SENT_SPLIT = re.compile(ABBR + r"(?<=[.!?])\s+(?=[A-Z0-9\"'#])")


def normalize(text):
    """Undo tokenisation artefacts of the dataset ("I ' m", "pro - duction", "don ' t", curly quotes)."""
    t = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"(\w)\s+'\s*(m|s|re|ve|ll|d|t)\b", lambda m: f"{m[1]}'{m[2].lower()}", t, flags=re.I)
    t = re.sub(r"(\w)'\s*(m|re|ve|ll|t)\b", lambda m: f"{m[1]}'{m[2].lower()}", t, flags=re.I)
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = re.sub(r"([a-z]),([a-zA-Z])", r"\1, \2", t)
    t = re.sub(r"([a-z][.!?])([A-Z])", r"\1 \2", t)
    return " ".join(t.split())


def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(normalize(text)) if re.search(r"[A-Za-z]{2}", s)]


OPENERS = re.compile(
    r"^(?:(?:believe it or not|let me see|let's see|ha|hi|hello|hey|well|oh|ah|ooh|wow|ok|okay|yes|yeah|yep|no|nope|sure|so|um|uh|er|hmm|right|alright|all right|"
    r"excuse me|pardon me|sorry|i'm sorry|thanks(?: a lot)?|thank you(?: very much| so much)?|please|now|then|"
    r"and|but|actually|really|of course|certainly|besides|indeed|great|good|fine|i see|you know|you see|by the way|anyway|"
    r"good (?:morning|afternoon|evening)|to be honest|in fact|look|listen)(?:[,.!?;:]+\s*|\s+(?!that you|that i|that we)(?=(?:i|we|you|let|let's|shall|can|could|would|"
    r"do|did|are|is|what|where|when|how|why|who|it|that|there|the|my|he|she|they)\b)))+", re.I)
VOC_START = re.compile(r"^(?:(?:(?:Mr|Mrs|Ms|Miss|Dr)\.? )?[A-Z][a-z]+|sir|madam|honey|dear), (?=(?:but|I|you|we|do|did|are|"
                       r"can|could|would|will|what|where|when|how|why|let's|it|is|this|that)\b)|"
                       r"^(?!(?:What|Where|When|Why|How|Who|Which|Whom|If|And|But|So|Then)\b)[A-Z][a-z]+ (?=(?:are|do|did|have|can|could|would|will) you\b)")
VOC_END = re.compile(r",\s*(?:(?:Mr|Mrs|Ms|Miss|Dr)\.? [A-Z][a-z]+|[A-Z][a-z]+|sir|madam|ma'am|honey|dear|please|then|"
                     r"right|ok|okay|though)(?=[.!?]*$)")


def strip_openers(s):
    """Remove greetings, fillers and vocatives around the content ("Well, Tom, I'm tired" -> "I'm tired")."""
    for _ in range(3):
        n = VOC_START.sub("", OPENERS.sub("", s, count=1).strip(), count=1).strip()
        if n == s:
            break
        s = n
    return VOC_END.sub("", s).strip()


SPLIT_AT = re.compile(
    r"(?:,\s*|\s+)(?=(?:but|because|so|although|though|which|while|unless|otherwise|since)\s)|"
    r"(?:,\s*|\s+)(?=(?:and|or)\s+(?:i|you|we|he|she|it|they|then|there|i'm|i'll|it's|we'll|you'll|that's)\b)|"
    r"(?:;|:|--|\.\.\.)\s*|"
    r",\s*(?=(?:i|you|we|he|she|it|they|there|i'm|i'll|i've|it's|we'll|you'll|that's|if|when|how|what|can|could|do|"
    r"would)\b)", re.I)
LEAD_CONJ = re.compile(r"^(?:and|but|so|or|then|because|which|although|though|while|since|otherwise)\s+(?:then\s+)?", re.I)


def clauses(sentence, min_words=3):
    """Shorter candidates from one sentence: its first clause(s) and its last clause, cut only at clause boundaries."""
    parts, last = [], 0
    for m in SPLIT_AT.finditer(sentence):
        if len(sentence[last:m.start()].split()) >= min_words and len(sentence[m.end():].split()) >= min_words:
            parts.append(sentence[last:m.start()].strip(" ,;:"))
            last = m.end()
    if not parts:
        return []
    parts.append(sentence[last:].strip())
    end = sentence.strip()[-1] if sentence.strip()[-1] in ".!?" else "."
    out = [parts[0] + ("." if end == "?" and len(parts) > 1 and not _is_question(parts[0]) else end)]
    out += [LEAD_CONJ.sub("", p).rstrip(".!?") + ("?" if end == "?" and k == len(parts) - 1 else ".")
            for k, p in enumerate(parts) if k > 0 and not re.match(r"(?i)(?:which|because|if|when|since|while)\b", p)]
    return [c for c in out if len(c.split()) >= min_words]


# ---------------------------------------------------------------- morphology
MODAL = set("can could will would shall should may might must can't cannot couldn't won't wouldn't shouldn't mustn't "
            "ought".split())
IRREG_PAST = {
    "be": "was", "have": "had", "do": "did", "go": "went", "get": "got", "take": "took", "make": "made", "see": "saw",
    "come": "came", "know": "knew", "think": "thought", "say": "said", "tell": "told", "give": "gave", "find": "found",
    "buy": "bought", "bring": "brought", "leave": "left", "feel": "felt", "hear": "heard", "meet": "met",
    "lose": "lost", "pay": "paid", "sell": "sold", "send": "sent", "spend": "spent", "eat": "ate", "drink": "drank",
    "write": "wrote", "drive": "drove", "forget": "forgot", "begin": "began", "break": "broke", "choose": "chose",
    "sleep": "slept", "speak": "spoke", "stand": "stood", "teach": "taught", "understand": "understood", "wear": "wore",
    "win": "won", "keep": "kept", "hold": "held", "run": "ran", "sit": "sat", "fall": "fell", "fly": "flew",
    "grow": "grew", "catch": "caught", "build": "built", "become": "became", "mean": "meant", "read": "read",
    "put": "put", "cut": "cut", "let": "let", "cost": "cost", "hurt": "hurt", "hit": "hit", "quit": "quit",
}
PAST_FORMS = set(IRREG_PAST.values()) - {"read", "put", "cut", "let", "cost", "hurt", "hit", "quit"}
ADVERBS = set("really just also always never usually often sometimes still already only actually probably definitely "
              "certainly truly simply even ever hardly finally totally completely especially recently both kind".split())
NOT_VERB = set("and or but if so because that which who what where when why how for to of in on at with from by about "
               "as than then too either neither not a an the my your his her our their this these those it he she "
               "they we you i me here there now yes no".split())
VOWELS = "aeiou"


def third(v):
    lo = v.lower()
    irr = {"am": "is", "are": "is", "have": "has", "do": "does", "don't": "doesn't", "haven't": "hasn't",
           "aren't": "isn't", "were": "was", "weren't": "wasn't", "go": "goes"}
    if lo in irr:
        return irr[lo]
    if lo in MODAL or lo in PAST_FORMS or lo in {"is", "was", "has", "does", "had", "did", "didn't", "hadn't", "isn't",
                                                 "wasn't", "gotta"} or lo.endswith("ed") and lo not in {"need", "feed", "speed"}:
        return v
    if re.search(r"(?:s|x|z|ch|sh|o)$", lo):
        return v + "es"
    if lo.endswith("y") and lo[-2:-1] not in VOWELS:
        return v[:-1] + "ies"
    return v + "s"


def past(v):
    lo = v.lower()
    if lo in IRREG_PAST:
        return IRREG_PAST[lo]
    if lo.endswith("e"):
        return v + "d"
    if lo.endswith("y") and lo[-2:-1] not in VOWELS:
        return v[:-1] + "ied"
    if lo in {"stop", "plan", "shop", "drop", "chat", "prefer", "hug"}:
        return v + v[-1] + "ed"
    return v + "ed"


def gerund(v):
    lo = v.lower()
    if lo == "be":
        return "being"
    if lo.endswith("ie"):
        return v[:-2] + "ying"
    if lo.endswith("e") and not lo.endswith(("ee", "ye", "oe")):
        return v[:-1] + "ing"
    if lo in {"get", "put", "sit", "stop", "shop", "plan", "run", "cut", "swim", "let", "begin", "chat", "hit", "set",
              "drop", "forget", "quit", "win"}:
        return v + v[-1] + "ing"
    return v + "ing"


# ---------------------------------------------------------------- pronouns and agreement
EXPAND = [(r"\bi'm\b", "I am"), (r"\bi've\b", "I have"), (r"\bi'll\b", "I will"), (r"\bi'd better\b", "I should"),
          (r"\bi'd\b", "I would"), (r"\byou're\b", "you are"), (r"\byou've\b", "you have"), (r"\byou'll\b", "you will"),
          (r"\byou'd better\b", "you should"), (r"\byou'd\b", "you would"), (r"\bwe're\b", "we are"),
          (r"\bwe've\b", "we have"), (r"\bwe'll\b", "we will"), (r"\bwe'd\b", "we would"), (r"\blet us\b", "let's"),
          (r"\bgonna\b", "going to"), (r"\bwanna\b", "want to"), (r"\bgotta\b", "have to"),
          (r"\b(what|where|who|how|when)'s\b", r"\1 is"), (r"\b(what|where|who|how|when)'re\b", r"\1 are")]
YOU_SUBJ_AFTER = set("if that when because but so think thinks know knows hope hopes what where how why who whether as "
                     "before after until while than sure guess believe say says said see and since unless though "
                     "suggest suggests , ; :".split())
LEX = re.compile(r"#Person\d+#(?:'s)?|[A-Za-z]+(?:'[A-Za-z]+)?(?:-[A-Za-z]+)*|\d[\d,.:]*\d|\d|[^\sA-Za-z\d]")


def expand(s):
    for pat, rep in EXPAND:
        s = re.sub(pat, rep, s, flags=re.I)
    return s


def to_third(s, spk, oth):
    """I/you/we -> speaker tags or they, with subject-verb agreement on the next verb."""
    toks = expand(s).split()
    out, agree = [], False
    for k, raw in enumerate(toks):
        m = re.match(r"^([^\w#]*)(.*?)([^\w#]*)$", raw)
        pre, w, post = m.groups()
        lo = w.lower()
        prev = re.sub(r"[^\w,;:']", "", toks[k - 1]).lower() if k else ""
        prev_end = toks[k - 1][-1] if k else ","
        start = k == 0 or prev_end in ",;:.!?\"" or prev in YOU_SUBJ_AFTER
        nxt = re.sub(r"[^\w']", "", toks[k + 1]).lower() if k + 1 < len(toks) else ""
        new, nagree = w, False
        if lo == "i":
            new, nagree = spk, not post
        elif lo == "you":
            new = oth
            nagree = not post and (start or nxt in {"are", "have", "were", "aren't", "don't"})
        elif lo == "we":
            new = f"{spk} and {oth}" if not any(t in ("they", f"{oth}") for t in out) and k == 0 else "they"
        elif lo in {"me", "myself"}:
            new = spk
        elif lo in {"yourself", "yourselves"}:
            new = oth
        elif lo in {"us", "ourselves"}:
            new = "them"
        elif lo in {"my", "mine"}:
            new = f"{spk}'s"
        elif lo in {"your", "yours"}:
            new = f"{oth}'s"
        elif lo in {"our", "ours"}:
            new = "their"
        elif agree and lo:
            if lo in ADVERBS:
                nagree = True
            elif lo not in NOT_VERB and re.match(r"[a-z]", lo):
                new = third(w)
        agree = nagree
        out.append(pre + new + post)
    return " ".join(out)


# ---------------------------------------------------------------- questions
AUX = "am|is|are|was|were|do|does|did|have|has|had|can|could|will|would|shall|should|may|might|must"
SUBJ = (r"(?:you guys|you|i|we|they|he|she|it|there|this|that|these|those|anyone|anybody|someone|everything|"
        r"(?:the|your|my|our|his|her|their|this|that|a|an)\s+[\w'-]+)")
YESNO = re.compile(rf"^({AUX}|don't|didn't|isn't|aren't|can't|haven't|won't|doesn't)\s+({SUBJ})\b\s*(.*)$", re.I)
WH = re.compile(rf"^((?:what|which|who|whom|whose|where|when|why|how)(?:\s+(?!(?:{AUX})\b)[\w'-]+){{0,5}}?)\s+({AUX})\s+"
                rf"({SUBJ})\b\s*(.*)$", re.I)


def _is_question(s):
    return bool(YESNO.match(s) or re.match(r"(?i)(?:what|which|who|whose|where|when|why|how)\b", s))


def uninvert(aux, subj, rest):
    """(did, you, go home) -> 'you went home'; (are, you, tired) -> 'you are tired'."""
    aux_l, neg = aux.lower(), ""
    if aux_l.endswith("n't"):
        aux_l, neg = {"can't": "can", "won't": "will"}.get(aux_l, aux_l[:-3]), " not"
    words = rest.split()
    if aux_l in {"do", "does", "did"} and not neg and words:
        k = 1 if words[0].lower() in ADVERBS and len(words) > 1 else 0
        core = re.match(r"^([A-Za-z]+)(.*)$", words[k])
        if core:
            v, tail = core.groups()
            plural = subj.lower() in {"you", "i", "we", "they", "you guys", "these", "those"}
            words[k] = (past(v) if aux_l == "did" else (v if plural else third(v))) + tail
        return f"{subj} {' '.join(words)}"
    return f"{subj} {aux_l}{neg} {rest}".strip()


def _low(t):
    """Lowercase the first letter unless it is a name-like token, 'I' or a tag."""
    w = t.split()[0] if t.split() else ""
    if w in {"I"} or w.startswith("#") or len(w) > 1 and w.isupper():
        return t
    return t[:1].lower() + t[1:]


COMMON_START = set("""so people according the a an it this that these those there he she they we you i my your our his her their its what
where when why how who which if when because after before in on at for from with about to of as all some any many most
more much no not nothing something everything someone everyone one two three yes just only maybe perhaps then now today
tomorrow yesterday here every each also usually sometimes well sorry both another other such our""".split())
IMPERATIVE = set("""tell give take come go try look wait call make be don't let show check bring put keep turn follow sit
stay remember forget ask help write send sign fill get open close hold leave stop start read listen drive walk eat drink
use press enter speak talk don't never add wash cut choose pick buy think relax enjoy hurry calm cheer have see""".split())


TAG_Q = re.compile(r",\s*(?:is|are|was|were|do|does|did|have|has|can|could|will|would|should)(?:n't)?\s+"
                   r"(?:it|you|he|she|they|we|i|there|that)\s*\?$", re.I)


def _end(t):
    t = t.strip().rstrip(".!?,;: ")
    return t + "." if t else ""


VERBS = set(AUX.split("|")) | MODAL | IMPERATIVE | set(IRREG_PAST) | set(IRREG_PAST.values())
VERBS |= {third(v) for v in VERBS} | {"been", "need", "want", "like", "love", "live", "work", "seem", "sound", "hope",
                                      "needs", "wants", "likes", "loves", "lives", "works", "seems", "sounds", "hopes"}


def has_verb(s):
    """False for elliptical answers ("Usually, but not in bad weather"), which mean nothing without their question."""
    return bool(re.search(r"(?i)\b(?:i|you|we|he|she|it|they|who|there)\s+[a-z]|n't\b|'(?:s|re|ll|ve|d|m)\s", s)
                or any(w in VERBS or len(w) > 4 and w.endswith("ed") for w in re.findall(r"[a-z]+", s.lower())))


STATEMENT = re.compile(r"^#Person\d# (?:tells #Person\d#|says|thinks) (?!to |not to )(.*)$")


def is_fragment(text):
    """A reported statement without a verb: "#Person1# tells #Person2# usually, but not in bad weather."."""
    m = STATEMENT.match(text)
    return bool(m) and not has_verb(re.sub(r"#Person\d#(?:'s)?", "he", m[1]))


def is_vague(text):
    """A reported statement whose subject is a pronoun without antecedent ("... tells ... it's expensive")."""
    m = STATEMENT.match(text)
    return bool(m and re.match(r"(?i)(?:it|that|this|these|those|he|she|they)\b", m[1]))


SAME_START = [re.compile(p) for p in (r"^(#Person\d# (?:asks|advises|tells) #Person\d# to )(.*)$",
                                      r"^(#Person\d# tells #Person\d# )(?!to |not to )(.*)$",
                                      r"^(#Person\d# asks #Person\d# )(?!to )(.*)$",
                                      r"^(#Person\d# thinks )(.*)$", r"^(#Person\d# wants to )(.*)$")]


def join_sentences(texts):
    """Join two sentences that start the same way ("A asks B to x. A asks B to y." -> "A asks B to x and to y.")."""
    if len(texts) == 2:
        for p in SAME_START:
            a, b = p.match(texts[0]), p.match(texts[1])
            if a and b and a[1] == b[1]:
                return texts[0].rstrip(".") + " and " + ("to " if a[1].endswith(" to ") else "") + b[2]
    return " ".join(texts)


def staff_we(own):
    """Does this speaker's "we" leave the listener out? Yes when the speaker serves a customer ("Can I help you, sir?"
    ... "We have one single room"). `own` = everything the speaker says in the dialogue."""
    return bool(re.search(r"(?i)\b(?:can|may|could) i (?:help|take your)\b|what can i do for you|\b(?:sir|madam|ma'am)\b", own))


def realize(spk, oth, sentence, exclusive=False):
    """All allowed third-person wordings of one utterance: [(text, act)]. Empty if nothing is left to say.
    exclusive=True: "we" is the speaker's side only (see staff_we)."""
    s = expand(strip_openers(normalize(sentence)))
    s = TAG_Q.sub(".", s)  # "It's hot, isn't it?" is a statement
    s = re.sub(r"(?i)^(?:and|but|so)\s+(?!that\b|far\b|many\b|much\b)", "", s)
    q = s.endswith("?")
    if exclusive and not re.match(r"(?i)(?:shall|why don't|could|should|can) we\b|we (?:should|could)\b|let's\b", s) or (
            not q and re.match(r"(?i)we\b(?!.*\b(?:if|when|unless)\b).*\byou(?:r|rs)?\b", s)):
        # "We will miss you": a "we" that addresses "you" excludes the listener -> the speaker alone
        for a, b in [(r"\bwe are\b", "I am"), (r"\bare we\b", "am I"), (r"\bwe\b", "I"), (r"\bus\b", "me"), (r"\bours?\b", "my")]:
            s = re.sub(a, b, s, flags=re.I)
    s = re.sub(r"(?i)^just (?=(?:%s)\b)" % "|".join(sorted(IMPERATIVE - {"don't"})), "", s)
    s = s.rstrip(".!?,;: ").strip()
    if len(re.findall(r"[A-Za-z]+", s)) < 2:
        return []
    if re.match(r"(?i)how (?:are you|do you do|have you been)\b(?! \w+ing)|(?:i am )?sorry (?:to|for)\b|nice to (?:meet|see)\b", s):
        return []  # politeness
    T = lambda x: to_third(x, spk, oth)  # noqa: E731
    out = []

    def add(text, act):
        t = _end(text)
        if t:
            out.append((" ".join(t.split()), act))

    # --- requests, offers, suggestions
    m = re.match(r"(?i)^would you like (.+)$", s) or re.match(r"(?i)^do you want (.+)$", s)
    if m:
        add(f"{spk} asks {oth} if {oth} wants {T(m.group(1))}", "offer")
        return out
    m = re.match(r"(?i)^(?:can|could|would|will) you (?:please |just |possibly |kindly )*(?!be able)(.+)$", s)
    if m and q:
        add(f"{spk} asks {oth} to {T(m.group(1))}", "request")
        return out
    m = re.match(r"(?i)^(?:let's|shall we|why don't we|why not|we could|we should|maybe we (?:can|could|should))\s+"
                 r"(not )?([a-z]+)\b\s*(.*)$", s)
    if m and m.group(2).lower() not in ADVERBS | NOT_VERB | {"be", "have"}:
        rest = T("x " + m.group(3))[2:] if m.group(3) else ""
        add(f"{spk} suggests {m.group(1) or ''}{gerund(m.group(2).lower())} {rest}", "suggest")
        return out
    m = re.match(r"(?i)^(?:how|what) about (.+)$", s)
    if m:
        add(f"{spk} suggests {T(m.group(1))}", "suggest")
        return out
    m = re.match(r"(?i)^(?:why don't you|you should|you had better|you need to|you have to|you must|you ought to)\s+(.+)$", s)
    if m and not re.match(r"(?i)(?:not|have|be)\b", m.group(1)):
        add(f"{spk} advises {oth} to {T(m.group(1))}", "advise")
        add(f"{spk} suggests {oth} {T(m.group(1))}", "advise")
        return out
    m = re.match(r"(?i)^i (?:was|am) (?:just )?wondering (if|whether|what|how|when|where) (.+)$", s)
    if m:
        add(f"{spk} asks {oth} {m.group(1).lower()} {T(m.group(2))}", "ask")
        return out

    # --- questions
    if q:
        m = YESNO.match(s)
        if m:
            aux = {"can't": "can", "won't": "will"}.get(m[1].lower(), re.sub("n't$", "", m[1]))  # "Isn't it...?" asks if it is
            add(f"{spk} asks {oth} if {T(uninvert(aux, m[2], m[3]))}", "ask_if")
            return out
        m = WH.match(s)
        if m:
            wh, aux, subj, rest = m.groups()
            add(f"{spk} asks {oth} {wh.lower()} {T(uninvert(aux, subj, rest))}", "ask_wh")
            return out
        if re.match(r"(?i)(?:what|which|who|whose|where|when|why|how)\b", s):
            add(f"{spk} asks {oth} {T(_low(s))}", "ask_wh")
            return out
        add(f"{spk} asks {oth} about {T(_low(s))}" if len(s.split()) <= 5 else f"{spk} asks {oth} if {T(_low(s))}",
            "ask_other")
        return out

    # --- statements
    first = re.match(r"[A-Za-z']+", s)
    lead = first.group(0).lower().split("'")[0] if first else ""  # "it's" -> "it"
    m = re.match(r"(?i)^please (?:do )?(.+)$", s)
    if m or (lead in IMPERATIVE or s.lower().startswith("don't ")) and not re.match(r"(?i)(?:(?:have|get|see|look|come|let) (?:a |you|to )|(?:look|sound|seem)s? like)", s) and lead != "let":
        body = m.group(1) if m else s
        neg = re.match(r"(?i)^(?:don't|never) (.+)$", body)
        add(f"{spk} tells {oth} not to {T(_low(neg.group(1)))}" if neg else f"{spk} tells {oth} to {T(_low(body))}", "tell_to")
        return out
    m = re.match(r"(?i)^(?:i (?:would|will) (?:really )?(?:like|love) (?!you )|i want |i am looking to )(.+)$", s)
    if m:
        add(f"{spk} wants {T(m.group(1))}", "want")
        add(f"{spk} tells {oth} {spk} wants {T(m.group(1))}", "tell")
        return out
    m = re.match(r"(?i)^(?:i (?:really )?(?:think|believe|guess|suppose|feel)|in my opinion,?)\s+(?:that )?(.+)$", s)
    if m and not re.match(r"(?i)(?:so|not|about|of)\b", m.group(1)):
        add(f"{spk} thinks {T(_low(m.group(1)))}", "think")
        return out
    m = re.match(r"(?i)^i am (?:afraid|sorry)(?: that| but|,)?\s+(.+)$", s)
    if m and re.match(r"(?i)(?:i|you|we|he|she|it|they|there|the|this|that)\b", m.group(1)):
        s = m.group(1)
        lead = s.split()[0].lower()
    body = T(s if lead == "i" else (_low(s) if lead in COMMON_START else s))
    if lead in {"i", "we"}:
        add(body[0].upper() + body[1:] if not body.startswith("#") else body, "state_self")
        add(f"{spk} tells {oth} {body}", "tell")
    else:
        add(f"{spk} tells {oth} {body}", "tell")
        add(f"{spk} says {body}", "say")
    return out

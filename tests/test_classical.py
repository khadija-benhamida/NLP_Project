"""Offline tests of the classical system (rules, metric, end-to-end on toy data).  python tests/test_classical.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsproj.classical import (ClassicalSummarizer, WordStats, candidates, is_backchannel, mean_rouge, rouge_l,  # noqa: E402
                              rouge_n, toks)
from dsproj.rewrite import (clauses, is_fragment, is_vague, join_sentences, normalize, past, realize,  # noqa: E402
                             split_sentences, staff_we, third)  # noqa: E402

P1, P2 = "#Person1#", "#Person2#"


def check(got, want, msg=""):
    if got != want:
        raise AssertionError(f"{msg}\n  got  {got!r}\n  want {want!r}")


# ---- rewriting: first wording of each utterance
CASES = {
    "Could you please open the window?": f"{P1} asks {P2} to open the window.",
    "Do you like jazz?": f"{P1} asks {P2} if {P2} likes jazz.",
    "Did you buy the tickets yesterday?": f"{P1} asks {P2} if {P2} bought the tickets yesterday.",
    "What are you doing tonight?": f"{P1} asks {P2} what {P2} is doing tonight.",
    "How much does it cost?": f"{P1} asks {P2} how much it costs.",
    "Let's go shopping.": f"{P1} suggests going shopping.",
    "I'd like to book a room.": f"{P1} wants to book a room.",
    "You should see a doctor.": f"{P1} advises {P2} to see a doctor.",
    "Don't worry about it.": f"{P1} tells {P2} not to worry about it.",
    "It's too expensive.": f"{P1} tells {P2} it's too expensive.",
    "Well, Tom, I ' m really tired of my job.": f"{P1} is really tired of {P1}'s job.",
    "I don't know what you mean.": f"{P1} doesn't know what {P2} means.",
    "I'll help you find it.": f"{P1} will help {P2} find it.",
    "I think you're right.": f"{P1} thinks {P2} is right.",
    "It's hot today, isn't it?": f"{P1} tells {P2} it's hot today.",
    "Just follow your dream.": f"{P1} tells {P2} to follow {P2}'s dream.",
    "Then shall we go home?": f"{P1} suggests going home.",
    "We will miss you.": f"{P1} will miss {P2}.",
    "We are going home.": f"{P1} and {P2} are going home.",
    "But Tom can do it.": f"{P1} tells {P2} Tom can do it.",
    "Sara are you finished packing yet?": f"{P1} asks {P2} if {P2} is finished packing yet.",
    "What other kind of music do you listen to?": f"{P1} asks {P2} what other kind of music {P2} listens to.",
    "Let me see, I need a visa.": f"{P1} needs a visa.",
    "Don't you drive to work?": f"{P1} asks {P2} if {P2} drives to work.",
    "I always study at the library.": f"{P1} always studies at the library.",
}
for src, want in CASES.items():
    check(realize(P1, P2, src)[0][0], want, src)
for polite in ["How are you, Mrs. Brandon?", "Sorry to keep you waiting.", "Thank you very much.", "Hello!", "Ok."]:
    check(realize(P1, P2, polite), [], polite)
check(realize(P2, P1, "I need you.")[0][0], f"{P2} needs {P1}.", "speaker and addressee swap")


# ---- "we" said by staff, fragments, vague statements, joining
assert staff_we("Good evening, sir. We have one single room.") and not staff_we("We are late for the party.")
check(realize(P1, P2, "We have one single room.", True)[0][0], f"{P1} has one single room.")
check(realize(P1, P2, "Let's go home.", True)[0][0], f"{P1} suggests going home.")
assert is_fragment(f"{P1} tells {P2} usually, but not in bad weather.") and not is_fragment(f"{P1} tells {P2} the bus is late.")
assert not is_fragment(f"{P1} tells {P2} to hurry.") and is_vague(f"{P1} says it's far.") and not is_vague(f"{P1} says Tom left.")
check(join_sentences([f"{P1} asks {P2} to sit.", f"{P1} asks {P2} to wait."]), f"{P1} asks {P2} to sit and to wait.")
check(join_sentences([f"{P1} is ill.", f"{P2} is sorry."]), f"{P1} is ill. {P2} is sorry.")

# ---- text units and morphology
check(normalize("I ' Ve seen it . You don ' t"), "I've seen it. You don't")
check(split_sentences("I'm Dr. Smith. How are you?"), ["I'm Dr. Smith.", "How are you?"])
check(clauses("We are going to Paris, but I haven't packed yet."), ["We are going to Paris.", "I haven't packed yet."])
check([third(v) for v in ["go", "try", "play", "watch", "can", "went", "have"]],
      ["goes", "tries", "plays", "watches", "can", "went", "has"])
check([past(v) for v in ["go", "stop", "like", "try"]], ["went", "stopped", "liked", "tried"])
check((is_backchannel("Oh, okay."), is_backchannel("I lost my passport at the airport")), (True, False))

# ---- fast ROUGE used for training must agree with the official package used for evaluation
from rouge_score import rouge_scorer  # noqa: E402

sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
for a, b in [(f"{P1} asks {P2} to open the windows.", f"{P1} wants {P2} opening the window because it is hot."),
             ("It's 3:30, he goes home", "He went home at 3:30"), ("completely different", "nothing shared here")]:
    ref, x, y = sc.score(b, a), toks(a), toks(b)
    for got, m in [(rouge_n(x, y, 1), "rouge1"), (rouge_n(x, y, 2), "rouge2"), (rouge_l(x, y), "rougeL")]:
        assert abs(got - ref[m].fmeasure) < 1e-9, (m, got, ref[m].fmeasure)
assert mean_rouge(toks("a b c d"), toks("a b c d")) == 1.0

# ---- end to end on toy data: trains, is deterministic, never invents a word, handles degenerate input
things = ["a room", "a table", "two tickets", "a car", "a new phone", "some flowers"]
toy = []
for k in range(120):
    x = things[k % 6]
    turns = [(P1, "Hello, can I help you?"), (P2, f"Yes, I'd like to book {x} for tomorrow, please."),
             (P1, "Let me check. It is very cold today."), (P2, "Thank you."), (P1, f"That will be {20 + k} dollars.")]
    toy.append({"id": f"t{k}", "turns": turns, "dialogue": "\n".join(f"{s}: {t}" for s, t in turns),
                "refs": [f"{P2} wants to book {x} for tomorrow."]})
m = ClassicalSummarizer().fit(toy, log=lambda *_: None)
s = m.summarize(toy[0])
assert "wants to book a room" in s, s
check(ClassicalSummarizer().fit(toy, log=lambda *_: None).summarize(toy[0]), s, "same seed, same summary")
for opts in ({"select": "mmr", "k": 1}, {"select": "mmr", "k": 2, "max_words": 25}):
    assert m.summarize(toy[1], **opts)
greet = {"id": "g", "turns": [(P1, "Hi!"), (P2, "Hello.")], "dialogue": "", "refs": [""]}
assert m.summarize(greet).endswith("."), "greetings only"
three = {"id": "x", "turns": [(P1, "Do you like it?"), ("#Person3#", "I love this place.")]}
assert all("#Person2#" not in c["text"] for c in candidates(three, WordStats().fit(toy))), "addressee = the other speaker"
print("CLASSICAL ALL OK")

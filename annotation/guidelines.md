# Annotation guidelines (Part B)

Status: **draft, to be agreed by both students before labelling.** Change the rules only after the first 10 dev
dialogues, write every change in "Decisions" below, and do not change them once the evaluation sheets are started.

## 1. Opinion polarity of a conversation

**Unit:** one whole dialogue. Read it to the end before choosing.

**What counts as an opinion:** a speaker's evaluation of something: liking or disliking, satisfaction or complaint,
approval or criticism, praise or blame. Facts, requests, plans and questions are not opinions on their own.

**Whose opinion:** any speaker's own opinion. Not the annotator's opinion, and not an opinion that is only reported
("my boss says the plan is bad" counts only if the speaker shows they share it).

**About what:** the subject of the conversation and the things in it: a product, a service, a place, a person, a
plan, a situation, an experience. An evaluation of a minor side detail does not decide the label if the main
subject gets a clear opinion.

| Label | When |
|---|---|
| **positive** | At least one clear positive opinion, and no clear negative one. |
| **negative** | At least one clear negative opinion (complaint, dissatisfaction, criticism, worry about something bad that happened), and no clear positive one. |
| **mixed** | Clear positive AND clear negative opinions, by the same speaker (pros and cons) or by different speakers (they disagree). |
| **neutral** | No clear opinion: transactional or informational exchanges (booking, asking the way, ordering, scheduling). |

**Rules:**
1. **Politeness is not an opinion.** "Thank you", "please", "sorry", "you're welcome", greetings, "have a nice day"
   alone never make a dialogue positive or negative. "Thank you, the room is lovely" is positive because of
   "the room is lovely".
2. **Negation and irony:** label what the speaker means. "It's not bad at all" is positive; "Great, the train is
   late again" is negative.
3. **A conversation that starts badly and ends well** (a complaint that is fixed): if the speaker also expresses
   a clear positive evaluation at the end ("Perfect, that's much better"), label **mixed**; if the problem is only
   fixed and thanked for, label **negative** (the complaint is the opinion; the thanks is politeness).
4. **Requests and offers** accepted or refused are not opinions unless a reason is evaluative ("No, that hotel was
   awful last time" is negative).
5. **Feelings about events** count when evaluative: "I'm so happy I got the job" is positive, "I'm worried
   about the exam" is negative.
6. **Doubt between neutral and another label:** choose the other label only if you can point to the sentence that
   carries the opinion; write that sentence (short) in `notes`.
7. **Doubt between mixed and one polarity:** mixed only if both sides are clear, not for one small hedge
   ("it's nice, a bit expensive maybe" is positive).

**Procedure:**
- Open only your own sheet. Do not look at the other student's labels or at any model output before you finish.
- `label` = positive / negative / neutral / mixed. `notes` = the deciding sentence for hard cases.
- First label `polarity_dev.csv` (train, used only to tune the method thresholds), then your evaluation sheet.
- Disagreements on the 30 double-labelled dialogues are discussed with these guidelines open; the agreed label
  goes in `polarity_disagreements.csv` (`final_label`, and one line in `how_resolved`). Kappa is computed on the
  labels **before** discussion.

## 2. Search relevance

A result is **relevant (1)** only if it satisfies **all** criteria of the request: its content matches the
free-text request, and, when given, its polarity (by section 1) and its setting (section 3) are the requested
ones. Otherwise **0**. Judge from the dialogue, not from the summary. Each (request, dialogue) pair appears once
in `relevance_judgments.csv`, shuffled and without the method's name, so that no method is favoured.

## 3. Setting (third criterion)

Where or in what situation the conversation takes place: `job_interview`, `restaurant`, `hotel`, `medical`,
`shopping`, `bank_finance`, `travel_transport` (taxi, bus, plane, directions, trips), `housing` (renting, moving,
neighbours), `education`, `workplace`, `social_leisure` (friends, family, parties, dates, hobbies), `other`.
The first setting in this list that applies wins (a job interview at an office is `job_interview`).

## 4. Synthesis check

For each statement of a synthesis: `supported` = y if the returned conversations confirm it (read them), n
otherwise; `counts_correct` = y if every number in the statement is right **according to the true labels**
(a count of predicted labels that is wrong because a label is wrong counts as an error; say which in `notes`).

## Decisions (add id + decision while labelling)

- 

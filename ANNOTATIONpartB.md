# Conversation polarity annotation guide — Part B, version 1

## Scope and evidence

Read the entire conversation in order. Judge the opinions expressed by participants about any substantive topic in the conversation. Record one label per dialogue. Do not infer the mood of the reader or use external knowledge. Do not consult summaries, topics, other annotators or predictions.

1. For each clear evaluation, record the speaker, one-based turn number, exact evidence, target and sign. A target can be a person, product, service, proposal, situation or aspect. Resolve references from surrounding turns where justified. Mark unclear targets as unresolved.
2. Count a speaker's own evaluation or an opinion they explicitly endorse. Reported views alone do not count. A factual disagreement or bare refusal alone provides no sentiment.
3. Read negation in context. "I don't like it" is negative. "Not bad" can be mild approval. Questions seeking preferences, greetings, thanks, routine apologies and polite requests alone are neutral. "Thanks, the meal was excellent" expresses approval of the meal.
4. Distinguish an adverse fact from an evaluation. "The train left at six" is factual. "The delay was unbearable" is negative. A clear complaint can be implicit. Record the supporting context. Avoid guessing sarcasm without textual evidence.
5. Keep all substantive judgments across turns, including earlier genuine views later reversed. Ignore an immediate correction of a speech error. A positive view of cost and a negative view of quality both count even if expressed by one speaker. Mark uncertain cases for review after independent labeling.

| Evidence across the full conversation | Label |
|---|---|
| Only favorable opinions | positive |
| Only unfavorable opinions | negative |
| No clear favorable or unfavorable opinion | neutral |
| At least one of each sign, including different speakers, targets or times | mixed |

Do not choose mixed just because speakers disagree or the meaning is uncertain. Do not choose neutral by averaging opposite opinions. For neutral, record a short rationale instead of inventing an evidence span.

## Independent evaluation protocol

**Recorded evaluation.** The project author confirmed that two people labeled the assigned conversations independently. A labeled 80 dialogues and B labeled the first 30 in sample order. Agreement was measured on the two unedited submissions. The team delegated resolution of the three disagreements to Codex. The [decision log](outputs/part_b/official/adjudication.json) records both labels, each selected label, direct quotations and the reasoning. These decisions are AI-assisted. The agreement statistic uses only the initial human labels.

Freeze all classification rules and thresholds first. Sort the official 1,000 IDs and sample 80 without replacement with Python random.Random(42). Save the ordered sample and software version. The fixed sample is in outputs/part_b/official/sample.json. Assign all 80 to annotator A and at least the first 30 in randomized sample order to annotator B. Give each a separate blank sheet and the original dialogues. Keep annotation files independent and hidden from each other.

The workbook name identifies the annotator. For each dialogue, fill Label, Evidence (turns), Uncertain and Notes / target. Link the turn numbers to the speaker, target and exact text in Dialogues. Preserve both original files. Verify a single valid label per assigned ID. Compute unweighted Cohen's kappa on the common IDs before discussion, recording overlap size, raw agreement and any undefined kappa. Resolve differences using the dialogue and these rules. Record the reviewer or method and explain the decision separately. Retain the single independent label on non-overlap IDs and flag its provenance.

Use the same frozen reference file for both methods. Report accuracy, macro F1 across the four labels and confusion matrices with true labels on rows and predictions on columns. Keep this sample out of tuning, including after errors are inspected.

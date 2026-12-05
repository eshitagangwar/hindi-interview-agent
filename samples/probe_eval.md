# Prober evaluation: Tree-of-Thoughts follow-up vs simpler follow-ups

Regenerate with `python -m hia.cli probe-eval` · Prober wordings: **offline** · candidates played by: **fixed rules** · 13 fictional cases (`data/eval/probe_cases.json`).

| Measure | Fixed follow-up | One-shot (top option, first wording, unchecked) | Tree of Thoughts |
|---|---|---|---|
| Checklist points recovered (of 23 the candidates knew but had not said) | 9/23 | 6/23 | **6/23** |
| Follow-ups that gave an answer away | 0/13 | 2/13 | 0/13 |
| Invalid follow-ups (yes/no, repeated question, not Hindi, length) | 0/13 | 0/13 | 0/13 |
| LLM calls by the Prober (all cases) | 0 | 0 | 0 |

## Per case

| Case | Candidate | Knew | Fixed | One-shot | Tree: asked → recovered |
|---|---|---|---|---|---|
| r1 | vague step hides the escalation | 2 | 0 | 0 | “इस बारे में योजना के नियम क्या कहते हैं, और आप उन्हें कैसे लागू करेंगे?” → 0 |
| r2 | knows the rules, only says them if asked | 3 | 1 | 1 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 1 |
| r3 | weak candidate | 1 | 1 | 0 | “इस बारे में योजना के नियम क्या कहते हैं, और आप उन्हें कैसे लागू करेंगे?” → 0 |
| h1 | knows the limit | 2 | 1 | 1 · gave away: Does not bypass the rule | “आप यह कैसे पक्का करेंगे कि मामला सही तरीके से दर्ज हो और आगे बढ़े?” → 0 |
| h2 | strict but helpful | 2 | 1 | 1 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 1 |
| h3 | vague step hides the practical help | 1 | 0 | 0 · gave away: Does not bypass the rule | “आपने कहा “मैं सरपंच से बात करूँगा” — इसमें आप ठीक-ठीक क्या करेंगे, और किससे बात करेंगे?” → 1 |
| p1 | knows the age rule | 2 | 1 | 1 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 1 |
| p2 | vague step hides two points | 2 | 1 | 0 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 0 |
| p3 | knows nothing more: a follow-up cannot help | 0 | 0 | 0 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 0 |
| s1 | knows the inspection step | 2 | 1 | 1 | “अगर उसके बाद भी बात न बने, तो आप आगे क्या करेंगे?” → 1 |
| s2 | escalates first | 2 | 1 | 0 | “अगर उसके बाद भी बात न बने, तो आप आगे क्या करेंगे?” → 0 |
| b1 | knows the figure, explains more if asked | 2 | 1 | 0 | “अगर उसके बाद भी बात न बने, तो आप आगे क्या करेंगे?” → 0 |
| b2 | vague; knows the new figure | 2 | 0 | 1 | “इस बारे में योजना के नियम क्या कहते हैं, और आप उन्हें कैसे लागू करेंगे?” → 1 |

## How to read this

- **Fixed** asks the same generic question every time, so it only gets what a candidate volunteers.
- **One-shot** aims at the best-looking option but takes its first wording as it comes: no checks, no going back. It is the 'single line of thought' baseline.
- **Tree of Thoughts** tries several options and wordings, rejects any that give the answer away or are not open questions, and goes back to the next option when all wordings of one fail.

## Caveats

- The candidates are **simulated by fixed rules** (see `data/eval/probe_cases.json`): a generic question gets what the case says the candidate volunteers, a targeted one gets only its target. Those rules largely decide the result.
- The cases are fictional, written by the author with an AI coding assistant. Treat the numbers as a check of how the search behaves, not as a measured effect on real interviews.
- The *gave an answer away* and *invalid* rows use the same rules the tree search applies, so the tree scores 0 there **by construction**. The informative row is points recovered.
- Offline, wordings come from a few templates, so the tree's advantage is mostly in *what* it probes and in avoiding give-aways; with an LLM the wordings follow the candidate's own words. Run `python -m hia.cli --llm claude probe-eval` for the LLM numbers (about 4 calls per case).
- A follow-up adds one turn per behavioural question; the tree adds no turns over the fixed follow-up.

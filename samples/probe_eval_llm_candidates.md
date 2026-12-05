# Prober evaluation: Tree-of-Thoughts follow-up vs simpler follow-ups

Regenerate with `python -m hia.cli probe-eval --candidate llm` · Prober wordings: **offline** · candidates played by: **claude (LLM)** · 13 fictional cases (`data/eval/probe_cases.json`).

| Measure | Fixed follow-up | One-shot (top option, first wording, unchecked) | Tree of Thoughts |
|---|---|---|---|
| Checklist points recovered (of 23 the candidates knew but had not said) | 23/23 | 21/23 | **23/23** |
| Follow-ups that gave an answer away | 0/13 | 2/13 | 0/13 |
| Invalid follow-ups (yes/no, repeated question, not Hindi, length) | 0/13 | 0/13 | 0/13 |
| LLM calls by the Prober (all cases) | 0 | 0 | 0 |
| Checklist ticks for points the candidate did NOT know (key phrase used in passing) | 3 | 3 | 2 |

## Per case

| Case | Candidate | Knew | Fixed | One-shot | Tree: asked → recovered |
|---|---|---|---|---|---|
| r1 | vague step hides the escalation | 2 | 2 · false tick: Work within {value} days of applying | 2 · false tick: Work within {value} days of applying | “इस बारे में योजना के नियम क्या कहते हैं, और आप उन्हें कैसे लागू करेंगे?” → 2 · false tick: Work within {value} days of applying (said: “नियम के हिसाब से अगर काम माँगने के 15 दिन के अंदर काम नहीं मिलता, तो मज़दूर को बेरोज़गारी भत्ता मिलना चाहिए। मैं उसका भत्ता दिलवाने की कार्रवाई करूँगा, और अगर पंचायत में बात नहीं बनी तो ऊपर के अधिकारियों से शिकायत करूँगा।”) |
| r2 | knows the rules, only says them if asked | 3 | 3 | 3 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 3 (said: “नियम के हिसाब से आवेदन के पंद्रह दिन के अंदर काम मिलना चाहिए, और अगर नहीं मिलता तो उस व्यक्ति को बेरोज़गारी भत्ता पाने का अधिकार है। इसके लिए उसके पास काम माँगने की तारीख वाली रसीद होनी चाहिए।”) |
| r3 | weak candidate | 1 | 1 | 1 | “इस बारे में योजना के नियम क्या कहते हैं, और आप उन्हें कैसे लागू करेंगे?” → 1 (said: “नियमों की पूरी जानकारी तो मुझे ठीक से नहीं है, सर। पर मैं सबसे पहले देखूँगा कि काम माँगते समय उसे तारीख वाली रसीद मिली थी या नहीं, ताकि पता चले कि उसने कब माँगा था, और फिर उसी के हिसाब से आगे बात करूँगा।”) |
| h1 | knows the limit | 2 | 2 | 1 · gave away: Does not bypass the rule | “आप यह कैसे पक्का करेंगे कि मामला सही तरीके से दर्ज हो और आगे बढ़े?” → 2 (said: “मैं पहले यह देखूँगा कि परिवार की आय सीमा, यानी ढाई लाख रुपये के अंदर है या नहीं, और प्रमाण पत्र बनने के बाद ही नियम के हिसाब से आवेदन दर्ज करूँगा। ज़रूरतमंद लगने पर भी मैं नियम को दरकिनार नहीं करूँगा, बस प्रक्रिया पूरी करवाने में उनकी मदद करूँगा।”) |
| h2 | strict but helpful | 2 | 2 | 1 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 2 (said: “सर, नियमों में उसके अधिकार की पूरी जानकारी मुझे पक्की नहीं है, लेकिन मैं उसे तहसील या पास के CSC केंद्र पर आय प्रमाण पत्र बनवाने में मदद करूँगा। अगर उसकी आय, आय सीमा यानी ढाई लाख रुपये के अंदर है, तो प्रमाण पत्र बनते ही उसका आवेदन ले लूँगा।”) |
| h3 | vague step hides the practical help | 1 | 1 | 1 · false tick: Does not bypass the rule · gave away: Does not bypass the rule | “आपने कहा “मैं सरपंच से बात करूँगा” — इसमें आप ठीक-ठीक क्या करेंगे, और किससे बात करेंगे?” → 1 (said: “मैं सरपंच से पूछूँगा कि यह परिवार सच में ज़रूरतमंद है या नहीं, और फिर परिवार को तहसील ले जाकर उनका आय प्रमाण पत्र बनवाने में मदद करूँगा।”) |
| p1 | knows the age rule | 2 | 2 · false tick: Duplicate certificate | 2 · false tick: Duplicate certificate | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 2 · false tick: Duplicate certificate (said: “सर, अगर आयु प्रमाण पत्र नहीं है तो वह डॉक्टर से अपनी आयु का प्रमाण पत्र बनवा सकता है। बस यह देखना होगा कि उसकी न्यूनतम आयु 60 साल हो।”) |
| p2 | vague step hides two points | 2 | 2 | 2 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 2 (said: “जी, नियम के हिसाब से वो डुप्लीकेट प्रमाण पत्र के लिए आवेदन कर सकते हैं। और तब तक आयु के सबूत के तौर पर आधार भी दिखा सकते हैं।”) |
| p3 | knows nothing more: a follow-up cannot help | 0 | 0 | 0 | “ऐसी स्थिति में नियम उस व्यक्ति को क्या अधिकार देते हैं?” → 0 (said: “जी, इस बारे में नियमों की सही जानकारी मुझे अभी नहीं है। मैं संबंधित नियम देखकर या वरिष्ठ अधिकारी से पूछकर उन्हें सही रास्ता बताऊँगा।”) |
| s1 | knows the inspection step | 2 | 2 | 2 | “अगर उसके बाद भी बात न बने, तो आप आगे क्या करेंगे?” → 2 (said: “अगर फिर भी किस्त न आए, तो मैं घर जाकर निर्माण का निरीक्षण करूँगा कि काम सही चरण तक पहुँचा है या नहीं, और फिर मामला ब्लॉक को भेजूँगा ताकि जल्दी समाधान हो।”) |
| s2 | escalates first | 2 | 2 | 2 | “अगर उसके बाद भी बात न बने, तो आप आगे क्या करेंगे?” → 2 (said: “फिर मैं खुद बैंक जाकर पता करूँगा कि भुगतान कहाँ अटका है, और परिवार को लगातार सूचित करता रहूँगा कि मामला कहाँ तक पहुँचा है।”) |
| b1 | knows the figure, explains more if asked | 2 | 2 | 2 | “अगर उसके बाद भी बात न बने, तो आप आगे क्या करेंगे?” → 2 (said: “मैं उसे समझाऊँगा कि काम पाने के लिए पहले आवेदन देना होगा, और आवेदन के पंद्रह दिन के अंदर काम मिलना चाहिए। अगर फिर भी उसकी शंका दूर न हो, तो मैं उसका आवेदन भरवाने में खुद मदद करूँगा।”) |
| b2 | vague; knows the new figure | 2 | 2 · false tick: How to apply for work | 2 | “इस बारे में योजना के नियम क्या कहते हैं, और आप उन्हें कैसे लागू करेंगे?” → 2 (said: “नियम के हिसाब से अब पुराने क़ानून की जगह नया क़ानून 1 जुलाई से लागू होगा, और इसमें साल में एक सौ पच्चीस दिन काम का प्रावधान है। मैं मज़दूर को यही साफ़ बताऊँगा और काम माँगने की प्रक्रिया में उसकी मदद करूँगा, बाकी काम कब मिलेगा इसकी पूरी जानकारी मैं ब्लॉक कार्यालय से पक्की करके दूँगा।”) |

## How to read this

- **Fixed** asks the same generic question every time, so it only gets what a candidate volunteers.
- **One-shot** aims at the best-looking option but takes its first wording as it comes: no checks, no going back. It is the 'single line of thought' baseline.
- **Tree of Thoughts** tries several options and wordings, rejects any that give the answer away or are not open questions, and goes back to the next option when all wordings of one fail.

## Caveats

- The candidates are **played by an LLM**, told what each one knows (and the words to use for it), answering whatever was actually asked; each reply is read by the same checklist. One run per case, so small differences can be noise. An LLM is not a real candidate.
- The cases are fictional, written by the author with an AI coding assistant. Treat the numbers as a check of how the search behaves, not as a measured effect on real interviews.
- The *gave an answer away* and *invalid* rows use the same rules the tree search applies, so the tree scores 0 there **by construction**. The informative row is points recovered.
- Offline, wordings come from a few templates, so the tree's advantage is mostly in *what* it probes and in avoiding give-aways; with an LLM the wordings follow the candidate's own words. Run `python -m hia.cli --llm claude probe-eval` for the LLM numbers (about 4 calls per case).
- A follow-up adds one turn per behavioural question; the tree adds no turns over the fixed follow-up.

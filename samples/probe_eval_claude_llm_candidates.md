# Prober evaluation: Tree-of-Thoughts follow-up vs simpler follow-ups

Regenerate with `python -m hia.cli --llm claude probe-eval --candidate llm` · Prober wordings: **claude** · candidates played by: **claude (LLM)** · 13 fictional cases (`data/eval/probe_cases.json`).

| Measure | Fixed follow-up | One-shot (top option, first wording, unchecked) | Tree of Thoughts |
|---|---|---|---|
| Checklist points recovered (of 23 the candidates knew but had not said) | 22/23 | 18/23 | **19/23** |
| Follow-ups that gave an answer away | 0/13 | 1/13 | 0/13 |
| Invalid follow-ups (yes/no, repeated question, not Hindi, length) | 0/13 | 0/13 | 0/13 |
| LLM calls by the Prober (all cases) | 0 | 26 | 39 |
| Checklist ticks for points the candidate did NOT know (key phrase used in passing) | 2 | 2 | 2 |

## Per case

| Case | Candidate | Knew | Fixed | One-shot | Tree: asked → recovered |
|---|---|---|---|---|---|
| r1 | vague step hides the escalation | 2 | 1 · false tick: Work within {value} days of applying | 1 | “आपने रसीद देखने की बात कही। रसीद की तारीख से कितने दिनों के अंदर मज़दूर को काम मिल जाना चाहिए?” → 1 (said: “सर, सही-सही कितने दिन होते हैं, यह मुझे अभी ठीक से याद नहीं है। पर इतना पता है कि तय समय में काम न मिले तो मज़दूर को बेरोज़गारी भत्ता मिलना चाहिए।”) |
| r2 | knows the rules, only says them if asked | 3 | 3 | 2 | “अगर कार्यक्रम अधिकारी पूछें कि इसे देरी क्यों माना, तो आप काम देने की कानूनी समय-सीमा क्या बताएँगे?” → 2 (said: “मैं बताऊँगा कि कानून के हिसाब से काम माँगने के पंद्रह दिन के अंदर काम मिलना चाहिए, और इस मज़दूर को बीस दिन हो गए हैं, इसलिए यह देरी है। ऐसे में उसे बेरोज़गारी भत्ता भी मिलना चाहिए।”) |
| r3 | weak candidate | 1 | 1 | 1 | “आपने कहा मदद करेंगे। काम माँगने के बाद कितने दिनों के अंदर काम मिलना ज़रूरी होता है, नियम क्या कहता है?” → 1 (said: “सही-सही दिनों की संख्या मुझे अभी पक्का याद नहीं है, सर। पर मैं सबसे पहले मज़दूर से काम माँगने की तारीख वाली रसीद देखूँगा, ताकि पता चले कि उसने कब काम माँगा था।”) |
| h1 | knows the limit | 2 | 2 | 2 | “प्रमाण पत्र बन जाने के बाद आप उसमें परिवार की सालाना कमाई को किस हिसाब से जाँचेंगे कि वे योजना के लायक हैं?” → 2 (said: “प्रमाण पत्र बनने के बाद मैं देखूँगा कि परिवार की सालाना आय योजना की आय सीमा, यानी ढाई लाख रुपये के अंदर है या नहीं। अगर आय इससे ज़्यादा निकली तो मैं नियम नहीं तोड़ूँगा, चाहे परिवार ज़रूरतमंद ही क्यों न लगे।”) |
| h2 | strict but helpful | 2 | 2 | 2 | “आपने कहा प्रमाण पत्र ज़रूरी है। उस प्रमाण पत्र में परिवार की सालाना कमाई कितनी होनी चाहिए ताकि वे योजना के पात्र हों?” → 2 (said: “जी, आय सीमा ढाई लाख रुपये सालाना तक है, यानी परिवार की सालाना कमाई ₹2,50,000 के अंदर होनी चाहिए। और अगर प्रमाण पत्र नहीं है तो मैं उन्हें तहसील या CSC से बनवाने में मदद करूँगा।”) |
| h3 | vague step hides the practical help | 1 | 1 | 1 · false tick: Does not bypass the rule · gave away: Does not bypass the rule | “सरपंच से बात करने के बाद, परिवार की सालाना कमाई कितनी तक हो तो वह इस योजना का हक़दार माना जाएगा?” → 1 · false tick: Income within ₹{value} (said: “सही आय सीमा मुझे ठीक से याद नहीं है, सर। पर मैं परिवार को तहसील से आय प्रमाण पत्र बनवाने में मदद करूँगा, ताकि पात्रता साफ़ हो सके।”) |
| p1 | knows the age rule | 2 | 2 · false tick: Duplicate certificate | 2 · false tick: Duplicate certificate | “आधार कार्ड में जन्म तिथि देखकर आप कैसे तय करेंगे कि वह बुज़ुर्ग पेंशन के लिए पात्र है या नहीं?” → 2 · false tick: Duplicate certificate (said: “जन्म तिथि से उम्र निकालकर देखूँगा कि वह न्यूनतम आयु यानी 60 साल पूरे कर चुका है या नहीं। अगर आधार में तारीख साफ़ न हो, तो डॉक्टर से आयु प्रमाण पत्र बनवाने में उसकी मदद करूँगा।”) |
| p2 | vague step hides two points | 2 | 2 | 2 | “पंचायत सचिव से बात करने के बाद, आप कैसे तय करेंगे कि यह बुज़ुर्ग उम्र के हिसाब से पेंशन के लिए पात्र है?” → 2 (said: “मैं उनका आधार कार्ड देखूँगा, उसमें जन्म की तारीख लिखी होती है, उससे उम्र पता चल जाएगी। और अगर ज़रूरत हो तो खोए हुए प्रमाण पत्र का डुप्लीकेट बनवाने में भी मदद करूँगा।”) |
| p3 | knows nothing more: a follow-up cannot help | 0 | 0 | 0 | “मान लीजिए डॉक्टर ने प्रमाण पत्र में उम्र पचपन साल लिखी, तब आप आवेदक को क्या बताएँगे और क्यों?” → 0 (said: “मैं उन्हें ईमानदारी से बताऊँगा कि आवेदन प्रमाण पत्र में लिखी उम्र के हिसाब से ही देखा जाएगा। इस योजना की सही आयु सीमा मुझे पक्की नहीं पता, इसलिए मैं नियम देखकर उन्हें बताऊँगा कि वे अभी पात्र हैं या नहीं।”) |
| s1 | knows the inspection step | 2 | 2 | 2 | “मान लीजिए बैंक खाता बिल्कुल ठीक है, फिर भी पैसा नहीं आया, तो आप और किस बात की जाँच करेंगे?” → 2 (said: “फिर मैं देखूँगा कि मकान का निरीक्षण हुआ है या नहीं, क्योंकि निर्माण का स्तर पूरा होने और जाँच के बाद ही दूसरी किस्त जारी होती है। अगर निरीक्षण भी ठीक है और फिर भी पैसा अटका है, तो मैं मामला ब्लॉक को भेजूँगा।”) |
| s2 | escalates first | 2 | 2 | 1 | “ब्लॉक ऑफिस आपसे पूछे कि मकान का काम अभी कहाँ तक पहुँचा है, तो आप यह जानकारी कैसे जुटाएँगे?” → 0 (said: “मैं खुद उस परिवार के घर जाकर देख लूँगा कि काम कहाँ तक हुआ है। इसकी पूरी औपचारिक प्रक्रिया मुझे ठीक से नहीं पता।”) |
| b1 | knows the figure, explains more if asked | 2 | 2 | 0 | “अगर मज़दूर पूछे कि पुराने मनरेगा क़ानून का अब क्या होगा, और 125 दिन वाला काम किस तारीख़ से मिलेगा, तो आप क्या बताएँगे?” → 2 (said: “पुराने मनरेगा क़ानून का क्या होगा और 125 दिन वाला काम किस तारीख़ से शुरू होगा, इसकी पक्की जानकारी अभी मेरे पास नहीं है। पर मैं मज़दूर को इतना ज़रूर बताऊँगा कि काम के लिए आवेदन करने पर पंद्रह दिन के अंदर काम मिलना चाहिए।”) |
| b2 | vague; knows the new figure | 2 | 2 | 2 | “आपने कहा आप समझाएँगे, तो नए क़ानून में साल भर में कितने दिन के काम की गारंटी है, यह आप उसे कैसे बताएँगे?” → 2 (said: “मैं उसे बताऊँगा कि अब नए क़ानून में साल में एक सौ पच्चीस दिन के काम की गारंटी है, यानी पहले से पच्चीस दिन ज़्यादा। और ये नया क़ानून 1 जुलाई से पुराने मनरेगा की जगह लागू हुआ है।”) |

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

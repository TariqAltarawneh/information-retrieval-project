# Demo video script (about 6 minutes)

Before recording: start the app, press "Clear session", and leave both checkboxes off.

**0:00 to 0:40, intro.** Show the terminal with `docker compose up --build`, then the GUI.
Say: "Phase 1 fused BM25 and LSA with a fixed formula. Phase 2 learns the ranking from 20 judged queries over 454 papers."

**0:40 to 1:30, the toggle.** Pick **K1** (low resource machine translation) with *Phase 1 fusion ranking*. Point at "Relevant papers in the top 10: 7". Click *Learned ranking*: it becomes 10. Point at the arrows that show how far each paper moved.

**1:30 to 3:00, strong result.** Pick **T3** (lagre langauge modles for transaltion promting). Phase 1 has 5 relevant papers, learned has 8.
Open "Why is it ranked here?" on *Decomposed Prompting for Machine Translation...* (rank 6, it was 117).
Say: "Phase 1 leaves 'langauge' as it is, because the same typo is in our corpus. The char_ngram feature compares groups of letters, so it still matches."

**3:00 to 4:30, failure case.** Pick **T4** (evalutaion of chatbot respones qualty) with *Learned ranking*.
Open the explanation of *Towards Joint Modeling of Dialogue Response and Speech Synthesis...* (rank 4, it was 50, not relevant).
Say: "The same feature that helped before is wrong here. The title contains 'dialogue response', so the letters match, but the paper is not about evaluation."
Then pick **N2** and say: "No feature understands 'other than English', so papers with 'question answering' in the title win. This is the only query where MAP gets worse."

**4:30 to 5:30, evaluation.** Show page 1 of the report.
Say: "MAP goes from 0.498 to 0.588, always tested on a query the model has not seen. But averaging the same features without training already gives 0.576. So most of the gain comes from the features, not from the learned weights."

**5:30 to 6:15, extras.** Press "Clear session". Search `opinion mining of customer reviews`, then `SA`, and turn on *Personalize*. Then search `الترجمة الآلية للغات قليلة الموارد`.

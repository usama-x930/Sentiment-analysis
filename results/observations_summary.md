* **Variant I (no augmentation):** our TF-IDF models reach accuracy SVM 0.783, LR 0.780, RF 0.768, MNB 0.705 versus the paper's SVM 0.720, LR 0.730, RF 0.730, MNB 0.670.
* **RF, Variant III:** paper 0.850; ours with the paper protocol (SMOTE before split) 0.881; ours leak-free 0.756.
* **BERT:** paper I/II/III = 0.850 / 0.910 / 0.920; ours leak-free = 0.816 / 0.838 / 0.823; ours with over-sampling before the split (II/III) = 0.950 / 0.954.
* **Emoji strategy alone** (no SMOTE, EMOJIXT-lite vs. removal) changes accuracy by SVM +0.000, LR -0.005, RF -0.003, MNB +0.004.
* **SMOTE before vs. after the split** (Variant III, same features and classifier) changes accuracy by SVM +0.111, LR +0.063, RF +0.124, MNB +0.059.
* **Leak-free SMOTE** (vs. no SMOTE, emojis removed) changes macro-F1 by SVM -0.013, LR +0.015, RF +0.006, MNB +0.177.
* On the **176 test tweets that contain emojis**, accuracy for RF is remove 0.722, tag 0.699, emojixt 0.676.
* **Best leak-free classical model:** Variant III | LR | tfidf | emojixt | smote_train (accuracy 0.775, macro-F1 0.708).
* **5 of 45** F1 values in the paper's Table 2 are inconsistent with its own precision and recall.
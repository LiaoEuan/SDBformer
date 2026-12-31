# Evaluation protocols

The S01 example uses four evaluation settings. Each setting changes the unit that is kept together during splitting, so the resulting accuracies answer different questions.

## 01 · Leave-One-Subject-Out

- **Question:** Can the model decode a participant that was absent from training?
- **Split unit:** Subject.
- **Model:** Disentangled SDBformer.
- **Data:** Train on DTU subjects S02–S18 and test on S01.

## 02 · Trial-Wise 5-Fold

- **Question:** Can the model decode new trials from the same participant?
- **Split unit:** Complete trial.
- **Procedure:** Shuffle the 60 trials with stratification, assign trials to five folds, and keep all 50 windows from each trial together.
- **Model:** SDBformer-DE.
- **Test size:** 12 trials, or 600 windows, per fold.

This is the repository's **Cross-Trial Evaluation**. A test trial is not used for training through another window from the same trial.

## 03 · Window-Wise 5-Fold

- **Question:** What is the performance when individual windows are randomly mixed?
- **Split unit:** One 1 s DE window.
- **Procedure:** Shuffle the 3,000 windows with stratification and split them into five folds.
- **Model:** SDBformer-DE.
- **Test size:** 600 windows per fold.

Windows from one trial can appear in both training and test sets in this protocol. The result therefore measures randomized window-level decoding and is not the same as cross-trial generalization.

## 04 · Learning Curve

- **Question:** How does accuracy change when the training budget increases?
- **Split unit:** Complete trial.
- **Procedure:** Keep the test trials fixed within each fold and increase the training set to 50%, 60%, 70%, 80%, and 90% of the available training trials.
- **Model:** SDBformer-DE.

The learning-curve table associated with Figure 5d belongs to this training-budget experiment. Earlier shortened descriptions could make the table look like a strict cross-trial result. The update clarifies the experiment name and table mapping. Reported values are unchanged.

## Shared settings

- Participant: DTU S01.
- Feature input: 66 channels × 5 DE bands for the within-subject model.
- Window duration: 1 s.
- Trial duration represented in the split index: 50 windows.
- Split seed: `random_state=42`.
- Learning-curve levels: 50%, 60%, 70%, 80%, 90%.

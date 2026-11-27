# TrashNet error analysis for augmentation

Evaluation split trashnet_test contains 384 images. The selected CNN misclassified 127 images (33.1%).

## Most frequent directional errors

- metal predicted as glass in 19 images.
- plastic predicted as paper in 18 images.
- plastic predicted as metal in 10 images.
- metal predicted as paper in 10 images.
- trash predicted as glass in 9 images.

## Training imbalance and per-class performance

| Class | Training support | Evaluation support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cardboard | 282 | 60 | 0.831 | 0.817 | 0.824 |
| glass | 342 | 81 | 0.606 | 0.815 | 0.695 |
| metal | 286 | 62 | 0.527 | 0.468 | 0.496 |
| paper | 419 | 88 | 0.655 | 0.841 | 0.736 |
| plastic | 336 | 73 | 0.795 | 0.479 | 0.598 |
| trash | 96 | 20 | 1.000 | 0.200 | 0.333 |

The training set has 4.36 times as many paper images as trash images. The table shows the observed performance by class. Class frequency is an observed characteristic. The data are insufficient to estimate its causal effect.

## Scope and hypotheses

TrashNet uses a limited collection of photographed objects. Performance on mixed waste, dirt, occlusion, outdoor backgrounds, and different cameras is unmeasured. The 'trash' label groups a range of objects. Reflections, transparency, and overlapping packaging shapes are hypotheses for individual errors and would require additional evidence. The duplicate heuristic addresses visually close copies and can miss the same object photographed from a different angle. Object identifiers are unavailable in the distribution.

See predictions.csv, misclassified_predictions.csv, misclassified_examples.png, confusion_matrix.csv, and classification_report.csv alongside this file.

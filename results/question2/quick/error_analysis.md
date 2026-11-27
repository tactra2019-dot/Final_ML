# TrashNet error analysis for basic

Evaluation split development_quick_holdout contains 267 images. The selected CNN misclassified 190 images (71.2%).

## Most frequent directional errors

- plastic predicted as paper in 45 images.
- cardboard predicted as paper in 41 images.
- glass predicted as paper in 39 images.
- metal predicted as paper in 34 images.
- trash predicted as paper in 13 images.

## Training imbalance and per-class performance

| Class | Training support | Evaluation support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cardboard | 58 | 42 | 0.000 | 0.000 | 0.000 |
| glass | 71 | 51 | 0.423 | 0.216 | 0.286 |
| metal | 60 | 43 | 0.500 | 0.070 | 0.122 |
| paper | 84 | 67 | 0.268 | 0.940 | 0.417 |
| plastic | 71 | 50 | 0.000 | 0.000 | 0.000 |
| trash | 20 | 14 | 0.000 | 0.000 | 0.000 |

The training set has 4.20 times as many paper images as trash images. The table shows the observed performance by class. Class frequency is an observed characteristic. The data are insufficient to estimate its causal effect.

## Scope and hypotheses

TrashNet uses a limited collection of photographed objects. Performance on mixed waste, dirt, occlusion, outdoor backgrounds, and different cameras is unmeasured. The 'trash' label groups a range of objects. Reflections, transparency, and overlapping packaging shapes are hypotheses for individual errors and would require additional evidence. The duplicate heuristic addresses visually close copies and can miss the same object photographed from a different angle. Object identifiers are unavailable in the distribution.

See predictions.csv, misclassified_predictions.csv, misclassified_examples.png, confusion_matrix.csv, and classification_report.csv alongside this file.

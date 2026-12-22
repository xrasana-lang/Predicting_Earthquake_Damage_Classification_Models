# Model card: severe building-damage classifier

## Model purpose

The model estimates whether a surveyed building belongs to the severe-damage class, defined as damage Grade 4 or Grade 5 in the Nepal earthquake assessment data.

## Intended use

- Retrospective analysis of structural and geographic correlates of observed damage.
- Reproducible demonstration of data engineering and classification workflows.
- Educational exploration of model trade-offs such as recall versus false positives.

## Out-of-scope use

Do not use this model for life-safety certification, early warning, insurance decisions, individual aid eligibility, or demographic targeting. It was trained on retrospective survey data from one earthquake and is not validated for future events or other countries.

## Features

The baseline uses building age, plinth area, pre-earthquake height, foundation type, ground-floor type, and district identifier. Raw damage grade is removed before training to prevent target leakage.

## Evaluation

The project reports accuracy, precision, recall, ROC AUC, and a confusion matrix. Results should always be interpreted alongside class balance and the cost of false negatives and false positives. The README records the current notebook benchmark; the CLI produces run-specific JSON metrics.

## Known limitations

- Geographic identifiers can act as proxies for unobserved exposure and construction practices.
- The survey is retrospective and may not generalise to another event.
- Household and demographic fields may contain post-event information or reporting bias.
- A random split can overstate performance when nearby buildings share local conditions; group-aware validation by municipality is a recommended next step.

## Governance

Any operational extension should include stakeholder review, subgroup performance checks, probability calibration, external validation, an audit trail, and a documented policy for human review. Model outputs must not replace qualified structural assessment.

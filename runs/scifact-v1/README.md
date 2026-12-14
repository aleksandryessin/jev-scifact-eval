# SciFact verification results

Complete comparison

Jev tuning 45/45 · Jev evaluation 90/90 · Baseline evaluation 90/90

| Model | Correct | Accuracy | Macro F1 | p50 | p95 | USD per 1,000 checks |
|---|---:|---:|---:|---:|---:|---:|
| jev-1.14.0 | 79/90 | 87.8% | 0.8768 | 406 ms | 720 ms | $0.031740 |
| gemma4:12b | 81/90 | 90.0% | 0.9000 | 1470 ms | 4729 ms | $0 API fee, compute unmeasured |

## Jev review policy

At a frozen threshold of 0.66, Jev accepted 84/90 checks (93.3%) and routed 6 to review.
Of the accepted checks, 76 were correct (90.5%). This met the 90% target on held-out data.
Precision on 28 automatic SUPPORTS predictions was 85.7%.

## Errors by reference label

| Model | Reference | SUPPORTS | REFUTES | NEI | Invalid |
|---|---|---:|---:|---:|---:|
| jev-1.14.0 | SUPPORTS | 25 | 1 | 4 | 0 |
| jev-1.14.0 | REFUTES | 1 | 29 | 0 | 0 |
| jev-1.14.0 | NEI | 3 | 2 | 25 | 0 |
| gemma4:12b | SUPPORTS | 25 | 1 | 4 | 0 |
| gemma4:12b | REFUTES | 1 | 28 | 1 | 0 |
| gemma4:12b | NEI | 2 | 0 | 28 | 0 |

Rows show the reference label. Columns show the predicted label.

See the [protocol](protocol.json), [sample](manifest.json) and [full metrics](report.json).

## Selected disagreements

- **Jev · claim 527, document 3863543.** The claim specifies a particular gene deletion. The abstract describes broader cellular changes and oxidative stress. Jev chose REFUTES at 0.73, which passed the threshold. Gemma matched the NEI reference.
- **Baseline · claim 100, document 4381486.** The abstract explicitly states that all HSCs segregate their chromosomes randomly. Jev matched SUPPORTS at 0.99. Gemma returned REFUTES.
- **Both · claim 1221, document 19736671.** The evidence distinguishes shared mutations from non-shared mutations with different signatures. Both models accepted a broad claim of similarity. Jev scored it 0.78. The reference label is REFUTES.
- **Both · claim 514, document 16256507.** The claim specifies a vitamin D level above 75 nmol/L. The study grouped participants at different cutoffs. Both models returned SUPPORTS, with Jev at 0.84. The reference is NEI.
- **Both · claim 597, document 12779444.** The annotated passage describes falling mortality. The claim refers to incidence. Both models returned NEI, and Jev routed this pair to review at 0.51. The difference between the two outcomes makes the SUPPORTS label worth reviewing.
- **Both · claim 385, document 9767444.** The abstract describes epigenetic drugs changing the tumor immune microenvironment in mice. It has no evidence entry for this claim, which yields NEI under this protocol. Both models predicted SUPPORTS, with Jev at 1.00. This pair may reflect an annotation gap.

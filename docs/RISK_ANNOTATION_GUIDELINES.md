# ClauseGuard AI — Risk Annotation Guidelines

## 1. Purpose

CUAD provides clause-level annotations but does not directly provide
LOW/MEDIUM/HIGH contractual risk labels.

ClauseGuard AI therefore uses a separate risk annotation layer to create
risk-severity labels for supervised machine learning.

## 2. Risk Perspective

Risk represents the potential contractual exposure, restriction, obligation,
or unfavorable condition created by a clause for a contracting party.

Risk severity is determined primarily from the actual wording of the clause,
not only from its clause category.

## 3. Risk Labels

### LOW

A clause is labeled LOW when it appears relatively standard and does not
create substantial contractual exposure or restriction.

Examples may include:

- Standard governing-law provisions
- Basic agreement dates
- Routine administrative provisions
- Narrow survival provisions

### MEDIUM

A clause is labeled MEDIUM when it creates a potentially unfavorable
obligation, restriction, condition, or contractual dependency that deserves
review but does not clearly represent severe exposure.

Examples may include:

- Moderate non-compete restrictions
- Auto-renewal provisions
- Assignment restrictions
- Notice requirements
- Certain audit obligations
- Limited termination rights

### HIGH

A clause is labeled HIGH when it may create substantial contractual exposure,
significant restriction, broad transfer of rights, or major unilateral
obligations.

Examples may include:

- Unlimited liability
- Very broad indemnification
- Perpetual or irrevocable rights
- Broad intellectual-property assignment
- Severe restrictive covenants
- Major unilateral termination rights
- Extremely broad licensing rights

## 4. Annotation Rules

1. Read the complete available clause text before assigning a label.
2. Do not assign a label solely from the clause category.
3. Consider scope, duration, obligations, restrictions, and potential exposure.
4. Use LOW, MEDIUM, or HIGH only.
5. Do not use legal conclusions that are not supported by the clause text.
6. When uncertain between two levels, select the lower level unless the
   wording provides clear evidence for the higher level.
7. Record a short reason for every manually reviewed label.
8. Risk labels represent research annotations and are not legal advice.

## 5. Annotation Sample

A stratified sample was created from the answered CUAD annotations.

- Total answered CUAD annotations: 6,702
- Risk annotation sample: 613
- CUAD clause categories represented: 41
- Maximum target samples per category: 15

The sampling was performed with a fixed random seed for reproducibility.

## 6. Quality Principle

The risk labels are intended to form a human-reviewed annotation layer.
Automated model predictions must not be treated as ground-truth labels.

Future experiments may evaluate inter-annotator agreement on a subset of
the annotations.
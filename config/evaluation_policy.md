# SkillAudit AI — Centralized Evaluation Policy

- **Policy Version:** `1.0.0`
- **Status:** Frozen Baseline

## 1. Classification Categories

Every canonical skill for a given job description (and any distinct out-of-vocabulary model prediction) must belong to exactly one of four categories:

| | Relevant to JD | Not Relevant to JD |
|---|---|---|
| **Predicted by Model** | **TP** (True Positive — Correct) | **FP** (False Positive — Wrong) |
| **Not Predicted by Model** | **FN** (False Negative — Missing) | **TN** (True Negative — Not Relevant) |

## 2. Evaluation Rules

1. Include skills explicitly required by the job description.
2. Include skills that are clearly established by the actual responsibilities.
3. Include explicitly preferred, optional, bonus, and nice-to-have skills.
4. Classify relevant skills separately as `REQUIRED` or `PREFERRED`.
5. Accept unambiguous synonyms and abbreviations (e.g., `JS` → `JavaScript`, `Node` → `Node.js` in technical context, `ML` → `Machine Learning`, `Excel` → `Microsoft Excel`, `Postgres` → `PostgreSQL`).
6. Normalize capitalization, whitespace, and documented spelling variations (e.g., `Financial Modeling` → `Financial Modelling`).
7. Do not treat semantically related but distinct skills as equivalent (e.g., `Java` ≠ `JavaScript`; `API` is not automatically equivalent to `REST APIs`).
8. Do not infer skills solely from a job title, company name, or industry (e.g., do not infer `Blockchain` from "Fintech" or `Kubernetes` from "Cloud" without JD evidence).
9. Exclude skills explicitly stated as unnecessary or irrelevant (e.g., `"Python is not required or expected"`).
10. Distinguish optional skills (`"Python is a plus, not a must"` → `PREFERRED`) from explicitly excluded skills.
11. Count duplicate canonical predictions only once per JD.
12. Preserve unsupported and out-of-vocabulary (OOV) model predictions as distinct False Positives (`FP`).
13. Flag genuinely ambiguous skill mentions (e.g., `API`, `Social Media`) for review rather than forcing equivalence.
14. Require exact supporting textual evidence from the JD for every relevant skill extracted by the AI.

## 3. Version History

- `1.0.0` — Initial frozen baseline policy and synonym dictionary aligned with `skill-list.csv`.

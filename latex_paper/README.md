# LaTeX IEEE Paper — Beyond Zestimate

## How to Use on Overleaf

1. Go to the IEEE template: https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn
2. Click **Open as Template** — this creates a new Overleaf project with `IEEEtran.cls` already included
3. In the Overleaf editor, click on `main.tex` in the file tree
4. Select all (Ctrl+A / Cmd+A) and delete the existing content
5. Paste the entire contents of `main.tex` from this folder
6. Click **Recompile** — the PDF should build cleanly

## What Is Complete (Midway Progress Report)

- [x] Title, authors, abstract
- [x] Introduction (full) — dataset, challenges, 4 contributions listed
- [x] Literature Review (full) — 5 papers reviewed with project connections
- [x] References — 7 entries in IEEE format
- [x] Contribution list — one entry per team member

## What Is a Placeholder (Final Report)

- [ ] Section 3: Methodology — fill in after Week 2-3
- [ ] Section 4: Experiments and Results — fill in after Week 4-5
- [ ] Section 5: Conclusion — fill in at end

## The 5 Papers Used

| # | Paper | Why It's Relevant |
|---|---|---|
| 1 | Friedman (2001) — Gradient Boosting Machine | Foundational theory behind all our models |
| 2 | Chen & Guestrin (2016) — XGBoost | Second model in our benchmark |
| 3 | Ke et al. (2017) — LightGBM | Primary model; used in our baseline |
| 4 | Prokhorenkova et al. (2018) — CatBoost | Third model; native categorical handling |
| 5 | Lundberg & Lee (2017) — SHAP | Our novel explainability contribution |

## Notes

- Update email addresses in the `\author{}` block before submitting
- Update the Contribution List if roles change as the project progresses
- Do NOT upload `IEEEtran.cls` — Overleaf provides it automatically via the template

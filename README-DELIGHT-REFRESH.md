# AgriScan AI — Delightful Welcome Refresh

This update refreshes the first-screen experience with a warmer, more welcoming botanical visual design.

## Included
- A new welcome hero with a custom inline botanical illustration.
- Warm garden-inspired colors, soft sunlit gradients, small decorative accents and floating information chips.
- Clear primary action: **Start a leaf scan** (scrolls to the existing uploader).
- Secondary action: **Visit my garden** (opens the existing garden section).
- A compact three-step explanation of the screening workflow.
- A more friendly empty report state with practical photo tips.
- Responsive layouts for desktop, tablet and mobile.

## Safe update

1. Extract this ZIP.
2. In `pujarganesh16-sketch/agriscan-ai-vercel`, replace only the root-level `index.html` with the included `index.html`.
3. Commit the replacement to `main`.
4. Let Vercel deploy the new commit.

Do not replace `app.py`, `pyproject.toml`, `vercel.json`, `agriscan_model.keras`, or `class_labels.json`.

## Compatibility notes

- Existing navigation IDs and views are preserved.
- Existing FastAPI endpoint references and the scanner/report JavaScript are preserved.
- No model, class labels, prediction logic, or backend route was changed.
- The two new hero buttons use the existing scanner and garden view.

## Checks performed
- HTML parser check passed.
- Inline JavaScript syntax check passed with Node.js.
- Duplicate HTML IDs check passed.
- Existing API route and new hero-action references checked.

This is a frontend-only experience refresh. It does not change diagnostic accuracy or model behavior.

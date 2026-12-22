# AgriScan AI — Garden Studio visual release

This is a **frontend-only** visual refresh for the existing AgriScan FastAPI/Vercel project.

## What changes
- Dark botanical-green navigation with a warm daylight canvas.
- More prominent welcome hero with an inline botanical illustration.
- New visible `GARDEN STUDIO` edition chip so the deployed release is easy to identify.
- Refined cards, spacing, image upload zone, buttons, and focus/hover interactions.
- Responsive layout for desktop, tablet, and mobile.

## What does not change
- `app.py`, model weights, the 38 class labels, `pyproject.toml`, `vercel.json`, API endpoints, and environment variables are unchanged.
- No new model or diagnostic claim is added.

## Deploy
1. Extract `AgriScan_AI_Garden_Studio_Release.zip`.
2. In `pujarganesh16-sketch/agriscan-ai-vercel`, open the repository-root `index.html`.
3. Replace it with the `index.html` from this package and commit to `main`.
4. Wait for Vercel to deploy that commit.
5. Open the production domain `https://agriscan-ai-vercel.vercel.app/` and hard-refresh (Ctrl+Shift+R).
6. Confirm that the top bar includes the `GARDEN STUDIO` chip and the hero reads **“A little more care. A lot more growing.”**

If those two visible markers are not present, the browser is still showing an older deployment or a different Vercel project/alias.

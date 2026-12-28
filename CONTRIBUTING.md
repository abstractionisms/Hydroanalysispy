# Working on HydroPlot

Read `docs/architecture.md` first. Its rules and Definition of Done apply to every change.

## The loop

1. Take one item from `docs/roadmap.md` or the request. Record it and what "done" means:
   `python -m scripts.loop --start "the task" --done "what must be true"`.
2. Write a test that fails. Its expected value comes from outside the code: a published table, SciPy, or the agency's own file.
3. Make the smallest change that passes it.
4. Run `python -m scripts.loop`. It runs every check and ends in one state:
   - **accepted:** ready for a person to review.
   - **repair:** the defects it lists are the work order. Fix those, not the checks.
   - **blocked:** the network, a limit, or missing access. Report it; do not guess around it.
   - **exhausted:** three attempts used, or nothing changed. **Stop**, and hand back what failed and what was tried.
5. When a defect comes back a second time, change the approach, not the wording of the same fix.

Pick up where the last session stopped by reading `runs/loop.json`, not the conversation.
Change one thing at a time, so that a result can be traced to its cause.

## Checks

```
python -m pytest tests                 # every change
python -m scripts.check_stations       # data loading or a calculation changed
python -m scripts.check_app            # a page changed
python -m scripts.check_sense          # any result changed: looks for numbers that cannot be right
python -m scripts.check_ratings        # the Rating view changed; --every 1 for every gage
```

`python -m scripts.loop --only tests` runs one of them as an attempt.
The first runs on every pull request. All five run weekly.

A pass counts only for the code it ran on. `python -m scripts.loop --status` says whether
`docs/validation/last-check.json` is for this version.

## Limits

- Work on a branch. Never push to `main`, merge, or deploy. A person does that.
- Never commit a key. `API_USGS_PAT` lives in secrets.
- Do not loosen a check to make it pass. An accepted exception goes in `KNOWN_LIMITS` with its reason.
- List every published number that moves in the pull request, with the old and new value. A person reviews those.
- Be polite to the agencies: large, few requests, saved locally. One at a time for Ecology.
- The one who wrote a change does not approve it. Leave review to the pull request review or a person.

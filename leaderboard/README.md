# Leaderboards

`baselines.json` holds the reference results: a method, an alternative and a
control for each evaluation. `submissions/` holds one JSON file for each result
that a contributor adds. `python synrxn/access/leaderboard.py build` merges them
into `synrxn/access/static/leaderboard.json`, which the explorer shows.

Submit a result by adding a file such as `submissions/my-method.json`:

```json
{
  "evaluation": "7-condition_recovery/Condition micro F1",
  "method": "Name of your method",
  "score": 61.2,
  "submitter": "Your name",
  "code": "https://github.com/you/your-method",
  "paper": "https://doi.org/",
  "date": "2027-01-31"
}
```

`python synrxn/access/leaderboard.py validate` checks the files. The workflow in
`.github/workflows/leaderboard.yml` runs the same check on every pull request and
rebuilds the leaderboards after a merge. It does not recompute scores, so a
submitted result is listed as submitted until a maintainer reruns it.
`baselines.json` is regenerated from the S3 results table with
`python synrxn/access/leaderboard.py baselines dashboard/s3/all-results.csv`.

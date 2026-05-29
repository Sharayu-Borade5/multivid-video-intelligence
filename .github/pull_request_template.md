## Summary

<!-- One paragraph: what does this PR do and why? -->

## Type of Change

- [ ] Bug fix (non-breaking change)
- [ ] New feature (non-breaking change)
- [ ] Breaking change (fix or feature with backward-incompatible API change)
- [ ] Performance improvement
- [ ] Documentation update
- [ ] Refactor (no functional change)

## Changes

<!-- Bullet list of concrete changes. Be specific about files/functions modified. -->

- 
- 

## Testing

<!-- How was this tested? Which tests were added? -->

- [ ] Added unit tests (`tests/unit/`)
- [ ] Added integration tests (`tests/integration/`)
- [ ] Ran benchmark: `make benchmark` — no regression in latency or throughput
- [ ] Tested on GPU: results match FP32 baseline within tolerance

**Test results:**
```
pytest tests/ -v
# paste summary here
```

## Performance Impact

<!-- Fill if this touches inference/training code -->

| Metric         | Before | After | Change |
|----------------|--------|-------|--------|
| P50 latency    |        |       |        |
| Throughput     |        |       |        |
| Memory (GB)    |        |       |        |

## Breaking Changes

<!-- List any API changes. How should users migrate? -->

None / Description of breaking change + migration guide.

## Checklist

- [ ] Code follows project style (`make format-check` passes)
- [ ] `make lint` passes (ruff + mypy)
- [ ] Tests pass locally (`make test`)
- [ ] Documentation updated (docstrings, README, CHANGELOG)
- [ ] PR is < 500 LOC (split if larger)
- [ ] Self-reviewed the diff

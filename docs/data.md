# Data reference

This page gives the columns and the units of the main readers of artistools, and the mistakes that are easy to make
with them. The text comes from the `artis-data` skill for a large language model (LLM) agent (see "Use with an LLM
agent" on the home page). The instructions address the agent.

The test `test_artis_data_skill_examples_run_on_the_test_model` uses `tests/data/test-classicmode_3d`.
The [plot examples](examples.md) use `tests/data/testmodel`, which covers 250 to 350 days.

Most columns use cgs units. Some columns give their unit at the end of the name, e.g. `_Lsun` or `_kmps`. Each section
below gives the unit of each column, e.g. `f_lambda` is per Å and not per cm.

```{include} ../artistools/data/skills/artis-data/SKILL.md
---
start-after: '<!-- The page docs/data.md shows the text from this line to the heading "Report". -->'
end-before: "## Report"
---
```

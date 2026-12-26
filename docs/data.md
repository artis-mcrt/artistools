# Data reference

This page gives the columns and the units of the main readers of artistools, and the mistakes that are easy to make
with them. The [Python reference](api.md) gives the arguments of each reader.

```{note}
This text is a part of the `artis-data` skill, which tells a large language model (LLM) agent how to read the data of
a model (see [Use with an LLM agent](agent.md)). Thus some sentences are instructions for the
agent, e.g. "Give this warning with the answer". For a person, such a sentence gives a point to check before a result goes into a paper or a talk.

The text names the files of the skill. On this site, they are these pages:

- `SKILL.md` is the [Data reference](data.md);
- `quantities.md` is [The files of a model](quantities.md);
- `recipes.md` is [Recipes](recipes.md);
- `physics.md` is [The physics of ARTIS](physics.md).
```

The test `test_artis_data_skill_examples_run_on_the_test_model` runs each Python example of the skill, thus each
example of this page, on the test model `tests/data/test-classicmode_3d`. That model covers 3 to 8 days, thus the test
replaces the times of the examples with times from 5 to 6 days. For a different model, use times in the range that
`artistools timesteps` gives.

```{include} ../artistools/data/skills/artis-data/SKILL.md
---
start-after: '<!-- The page docs/data.md shows the text from this line to the heading "Report". -->'
end-before: "## Report"
---
```

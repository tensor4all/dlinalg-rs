# Project guidance

Read [REPOSITORY_RULES.md](REPOSITORY_RULES.md); it adapts the tensor4all shared
agent rules, which apply for anything it does not cover.

Fetch the rules index with exactly:

```sh
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

Read that index first and load only the files relevant to the task; do not
vendor the rules in this repository. Offline fallback only: a checkout at
`../tensor4all-agent-rules/rules/index.md`. If the command fails, stop and say
so — do not carry on from memory and do not look for the rules anywhere else.

Every AI-written issue, issue comment and pull request discloses the model that
wrote it (rules/common/provenance.md).

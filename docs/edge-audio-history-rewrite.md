# edge-audio: the recorded pin under its rewritten hash

On 2026-11-11 the history of `jasoneplumb/edge-audio` was rewritten to replace a personal
address with the project address in every commit. Each commit kept its content, message and
dates and received a new hash, and the remote now holds only the rewritten commits. The hash
this repository pinned and recorded before that date therefore names a commit that can no
longer be fetched.

| Cited as | Where | Rewritten hash |
|---|---|---|
| `23b64fff2dbfac08a77179514b8b5a5d349eb5c4` | the submodule pin; the pre-registrations, results documents and changelog up to 2026-11-11 | `ecfb45a6d2f234d38b4c05969c6c81eac993550f` |

The superproject pins the rewritten hash. The documents that cite the original hash are not
edited: they keep the hash they were written with, and this table is how it is read.

## What was checked, 2026-11-17

On a checkout that still held both commits:

- the rewritten commit is on the remote and is an ancestor of its `main`;
- `git diff 23b64ff ecfb45a -- . ':(exclude)*.md'` is empty: no source, build or test file
  differs;
- three Markdown files differ, only in abbreviated commit hashes that were replaced by their
  rewritten equivalents.

So a build against the rewritten pin compiles the same source as one against the cited pin.

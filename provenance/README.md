# Provenance of the tagged versions

The project was developed in a private repository with more than 1,200 commits. This public
repository keeps one commit per milestone. Each milestone commit holds exactly the tree of the
development commit it stands for, so its commit hash differs from the development one and its tree
hash is the same. The content of a version is therefore checked by the tree hash.

## Tags

| Tag | What it is | Date | Development commit | Tree |
|---|---|---|---|---|
| `campaign-it1` | Perception campaign, iteration 1 (second deliverable) | 20 Oct 2026 | `6254a9d5e0e59f8a33e6b7378c1cec75a9e910d1` | `9b9052255b0ef4ee51f7a2b2f48f7a278e891bb7` |
| `campaign-it2` | Perception campaign, iteration 2 | 21 Oct 2026 | `5257bbdfc8029871b1da4d021334aa359e3f8ea1` | `5bb54c93040be1537f34eb543164262ba80c07db` |
| `campaign-it3` | Perception campaign, iteration 3 | 21 Oct 2026 | `a27a5441d2398b122f1e30a9028b5ee925a2c539` | `d4acca958f10aa7f2e7f8cb2580f4ba3b35c140d` |
| `campaign-it4` | Perception campaign, iteration 4 | 21 Oct 2026 | `93563765382adfe797936ba873e76d8591bb53a7` | `dd7323b7758f01cda31b3bc57d0dfa224f06455a` |
| `final-freeze` | Frozen code of the second deliverable | 21 Oct 2026 | `0641659e61d12b1a63d4c57cf5a391a2081d9757` | `5c4dd5e06fdd8be397ddabbfe32fe9c0dbe103db` |
| `v3-freeze` = `final-test-results` | Frozen code of the first run of the final test (third deliverable) | 16 Nov 2026 | `3a17075e96598c6d87f92ec2745699b0999f5fda` | `d73c215b511bfbdf6c2f18e695c1cd542326f0fd` |
| `preference-study` | Code of the preference study (third hypothesis), with the stop rule that ran | 17 Nov 2026 | `5065e5ccded5500a09b877af48aa8cf0325156fc` | `fbe149d702b48df569889a686236be2ff8963e44` |
| `demo-run` | Code that ran the demo in the `demo` release | 18 Nov 2026 | `aef220542dd1bee0eae755dab911f54a71a49013` | `894fa0e06602c2e427c68a97b9bb085955d0fff4` |
| `v4-freeze` = `second-run-results` | Frozen code of the second run of the final test | 30 Nov 2026 | `70c6f3a752d861d32a6175b1eaff9167242bdc87` | `48db2efc792f842d60426270d9fecfcd840f59a5` |
| `main` | Final version: the code of the second run with comments, docstrings and the README edited | Dec 2026 | | |

The `demo` tag only anchors the release with the demo videos. It points at the final version, not
at the code that generated them, which is `demo-run`.

## Which hash each output records

- `freeze.json` in the `final-test-results` release records `commit`
  `3a17075e96598c6d87f92ec2745699b0999f5fda` and `configs_tree`
  `5e0263f67891b0ebe280f117430d148387ffa45d`.
- `freeze.json` in the `second-run-results` release records `commit`
  `70c6f3a752d861d32a6175b1eaff9167242bdc87` and `configs_tree`
  `d897485ca59d851e7b5d81868e0342cf137e9155`.
- The two reports in the `demo` release record commit `aef220542dd1bee0eae755dab911f54a71a49013`.
- `h3dom-chain4/state.env` in the `h3-and-posthoc-results` release records commit
  `5065e5ccded5500a09b877af48aa8cf0325156fc` for the preference study. The two later analyses in
  that release ran on the frozen code of the first run.

Those commit hashes are not in this repository. The steps below link each of them to a tag.

## How to check a version

1. The tree of the tag is the tree in the table:

   ```bash
   git rev-parse 'v3-freeze^{tree}'   # d73c215b511bfbdf6c2f18e695c1cd542326f0fd
   git rev-parse 'v4-freeze^{tree}'   # 48db2efc792f842d60426270d9fecfcd840f59a5
   git rev-parse 'demo-run^{tree}'    # 894fa0e06602c2e427c68a97b9bb085955d0fff4
   git rev-parse 'preference-study^{tree}'   # fbe149d702b48df569889a686236be2ff8963e44
   ```

2. The `configs/` tree of the tag is the `configs_tree` of the run's `freeze.json`:

   ```bash
   git rev-parse v3-freeze:configs    # 5e0263f67891b0ebe280f117430d148387ffa45d
   git rev-parse v4-freeze:configs    # d897485ca59d851e7b5d81868e0342cf137e9155
   ```

3. The development commit recorded in the output has that tree. The `.commit` files in this
   directory are the raw commit objects of the five development commits that the outputs and the
   deliverables cite. Git computes a commit hash from exactly that text, and its first line names
   the tree:

   ```bash
   git hash-object -t commit provenance/3a17075e96598c6d87f92ec2745699b0999f5fda.commit
   # 3a17075e96598c6d87f92ec2745699b0999f5fda
   head -1 provenance/3a17075e96598c6d87f92ec2745699b0999f5fda.commit
   # tree d73c215b511bfbdf6c2f18e695c1cd542326f0fd
   ```

   The same holds for `0641659e…` (`final-freeze`), `5065e5cc…` (`preference-study`),
   `aef22054…` (`demo-run`) and `70c6f3a7…` (`v4-freeze`).

So the hash in `freeze.json` fixes a tree, and the tag holds that same tree.

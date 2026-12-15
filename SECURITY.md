# Security policy

## Supported versions

Security fixes are made in the latest version only. Please update before you
report a problem:

```sh
cargo update -p ml-regression
```

## Report a problem

Please do not open a public issue, because everybody could read it before there
is a fix.

Use the private form instead:
[report a vulnerability](https://github.com/ApplexX7/ml-regression/security/advisories/new).
Only you and the maintainer can see it. Please include:

- the version of `ml-regression`
- the steps to reproduce the problem, with a small example if possible
- what an attacker could do with it

The fix is published as a new version, with an advisory on GitHub. You are
mentioned in it, unless you prefer not to be.

## What the project does with your data

- The library, the app and the example do not use the network. Your data stays
  on your computer.
- The library reads and writes only the files that your code gives it.
- The app reads the files you open, lists the folders you browse, and writes
  `theta.csv` and `plot.svg` in the folder where it was started.
- The code of this project contains no `unsafe` blocks. Its dependencies can
  contain some.

## Known limits

- Files are read completely into memory. A very large file can use all of it, so
  limit the size of files that come from people you do not trust.
- Training time grows with the number of rows and iterations. If others can
  choose them, set a maximum.

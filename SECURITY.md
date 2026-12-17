# Security policy

## Supported versions

Security fixes are made in the latest version only. Please update before you
report a problem:

- **The library**: run `cargo update -p ml-regression`.
- **The app**: [install](README.md#install-the-app) the new version.

## Report a problem

Please do not open a public issue, because everybody could read it before there
is a fix.

Use the private form instead:
[report a vulnerability](https://github.com/ApplexX7/ml-regression/security/advisories/new).
Only you and the maintainer can see it. Please include:

- the version of the library, or of the app, which is at the end of its Help window
- the steps to reproduce the problem, with a small example if possible
- what an attacker could do with it

The fix is published as a new version, with an advisory on GitHub. You are
mentioned in it, unless you prefer not to be.

## What the project does with your data

- The library, the app and the example do not use the network. Your data stays
  on your computer.
- The library reads and writes only the files that your code gives it.
- The app reads the files you open and lists the folders you browse. It saves
  models, graphs and pictures only when you press the button for it.
- The app keeps its settings, with the name you can type there, the addresses of your
  last five files and the last data you pasted in
  [one folder](app/README.md#what-the-app-remembers) of your computer. You can turn off the list of files and delete everything.
- The installation script uses the network, to download the app from the releases
  of this repository. It compares the file with the published checksum before it
  installs it.
- The code of this project contains no `unsafe` blocks. Its dependencies can
  contain some.

## Known limits

- Files are read completely into memory. A very large file can use all of it, so
  limit the size of files that come from people you do not trust.
- The app is not signed with a paid certificate, so Windows and macOS can show a
  warning. Download it only from the
  [releases](https://github.com/ApplexX7/ml-regression/releases) of this repository.
- Training time grows with the number of rows and iterations. If others can
  choose them, set a maximum.

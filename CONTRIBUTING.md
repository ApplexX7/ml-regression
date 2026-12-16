# Contributing

Thank you for your interest in this project. Bug reports, ideas, documentation
and code are all welcome.

## Report a bug or suggest an idea

Open an [issue](https://github.com/ApplexX7/ml-regression/issues). For a bug, please include:

- what you did, with a small example of the data if possible
- what you expected, and what happened instead
- the version of `ml-regression`, and your operating system

For a security problem, do not open an issue. Follow the
[security policy](SECURITY.md) instead.

## Change the code

1. For a large change, open an issue first, so we can agree on it before you
   spend time on it.
2. Fork the repository and create a branch.
3. Make your change, with tests.
4. Run the checks below.
5. Open a pull request that explains what you changed and why.

The [to-do list](README.md#to-do) in the README has ideas to start with.

### The project

| Path | Content |
| --- | --- |
| [`src`](src) | The library, published on crates.io |
| [`app`](app/README.md) | The window, for people who do not write code |
| [`car-price`](car-price/README.md) | A complete example of how to use the library |
| [`install.sh`](install.sh) | Installs the app on Linux and macOS with one command |

### Checks

You need Rust 1.95 or newer. All of these must pass:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo test -p ml-regression
```

The last one tests the library without its optional features.

GitHub runs the same checks on Linux, Windows and macOS for every pull request. If
the app changed, it also builds the installers, then installs and opens the app on
each system. A change is merged only if everything passes.

### Releases

The installers are built by GitHub, never by hand:

1. Set the version in [`Cargo.toml`](Cargo.toml), then push a tag with the same
   number, such as `v1.4.3`.
2. GitHub runs all the tests and builds the installers. If one system fails,
   nothing is published.
3. The installers, their checksums and the file for Homebrew are added to a draft
   of the release. Write the notes and publish it.
4. Copy `ml-regression.rb` from the release to the folder `Casks` of the
   [Homebrew repository](https://github.com/ApplexX7/homebrew-tap).

### Guidelines

- The library works with any data. Nothing in it should be specific to one
  subject, such as cars.
- The library has no dependencies by default. A new dependency must be optional.
- The regression is written in this project. Please do not replace it with
  another library.
- Every public function needs documentation.
- Make one commit per change. Start with a short title, then explain what you
  did and why.

## License

By contributing, you agree that your work is published under the
[MIT license](LICENSE).

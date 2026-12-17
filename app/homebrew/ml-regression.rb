# Installs the app on macOS with Homebrew. This file is a model: for each release,
# GitHub fills in VERSION and SHA256, and adds the result to the release. That
# one goes to the folder Casks of the repository homebrew-tap.
cask "ml-regression" do
  version "VERSION"
  sha256 "SHA256"

  url "https://github.com/ApplexX7/ml-regression/releases/download/app-v#{version}/ML-Regression-macos.dmg"
  name "ML Regression"
  desc "Learn from data and make predictions, without writing code"
  homepage "https://github.com/ApplexX7/ml-regression"

  depends_on macos: :big_sur

  app "ML Regression.app"

  zap trash: "~/Library/Application Support/ml-regression"
end

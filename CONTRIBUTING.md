# Contributing

This document is for anyone considering opening a discussion, issue, or pull request, whether you're a first-time user reporting something broken or an experienced developer submitting code.

## Table of Contents
- [Contributing](#contributing)
  - [Table of Contents](#table-of-contents)
  - [How we work](#how-we-work)
  - [Quick guide](#quick-guide)
    - [Something isn't working](#something-isnt-working)
    - [I need help to set up the package](#i-need-help-to-set-up-the-package)
    - [I have an idea for a new feature](#i-have-an-idea-for-a-new-feature)
    - [I'd like to contribute code](#id-like-to-contribute-code)
  - [Policies and Conventions](#policies-and-conventions)
    - [Working in the codebase](#working-in-the-codebase)
    - [AI usage](#ai-usage)


## How we work
We use GitHub for issue tracking and pull requests. Our working group discusses a lot of the internal details of the project within the DESI collaboration dedicated slack channel (`#gqc-acm-dev`), feel free to join us if you have access.

If you are an external contributor, feel free to open issues and pull requests, but please be aware that we may not be able to provide the same level of support as we do for internal contributors.

## Quick guide
### Something isn't working
Search [closed issues](https://github.com/epaillas/acm/issues?q=is%3Aissue+state%3Aclosed) first. Your issue may already have been reported or fixed.

> [!NOTE]
> If an open discussion already covers your problem, please don't add a "me too" comment. Use the upvote button on the discussion or an emoji reaction on the relevant post instead. This shows your support without notifying every participant by email.

If it hasn't been reported, open a [Bug Report Issue](https://github.com/epaillas/acm/issues/new?assignees=&labels=bug&template=bug_report.md) and fill in the template completely. The information it asks for is what contributors need to investigate. Skipping fields slows things down for everyone.

### I need help to set up the package
Open an [Issue](https://github.com/epaillas/acm/issues/new), or ask on the DESI collaboration dedicated slack channel (`#gqc-acm-dev`) if you have access.

### I have an idea for a new feature
Search first, as someone may have already suggested it. If not, open a [Feature Request Issue](https://github.com/epaillas/acm/issues/new?assignees=&labels=enhancement&template=feature_request.md).

### I'd like to contribute code
If you want to contribute code, please follow the steps below:
1. Fork the repository.
2. Create a new branch.
3. Make your changes.
4. Submit a pull request.

See [DEVELOPMENT.md](DEVELOPMENT.md) for information on the technical side: environment setup, code quality, testing, and conventions.

> [!TIP]
> Members of the Alternative Clustering Methods working group have read/write access to the repository and can create branches directly within the main repository.

## Policies and Conventions

### Working in the codebase
The technical side of development (environment setup, build commands, testing, branch naming, and commit conventions) lives in [DEVELOPMENT.md](DEVELOPMENT.md). That's the right starting point once you have an issue to work on.

### AI usage
You must understand what you're contributing. Whether that's a bug report, an idea, or a pull request, it should reflect your own thinking and not unreviewed output from a tool.

This project has clear rules for AI usage. Please read the [AI Usage Policy](AI_POLICY.md) before contributing. **This matters.**

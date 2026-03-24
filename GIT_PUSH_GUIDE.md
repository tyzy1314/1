# Git Push Guide

## Expected Branch Name

The current expected primary branch is:

- `main`

## Check Local Branch Status

```bash
git status --short --branch
git branch -vv
```

## Check Remote Configuration

```bash
git remote -v
```

To inspect the configured repository address for `origin` directly:

```bash
git remote get-url origin
```

## Add `origin`

If no remote is configured yet:

```bash
git remote add origin <url>
```

## Change `origin`

If `origin` exists but points to the wrong place:

```bash
git remote set-url origin <url>
```

## Push The Repository

```bash
git push -u origin main
```

## Git LFS Note For Checkpoints

Checkpoint files such as `*.pth` should not be pushed as normal Git blobs.

- Configure Git LFS before tracking checkpoints
- Re-add checkpoint files intentionally after LFS is configured
- Do not remove the ignore rules for `*.pth` unless you are deliberately switching to LFS-managed checkpoint tracking

Typical setup:

```bash
git lfs install
git lfs track "*.pth"
```

Then adjust `.gitignore` and re-add only the checkpoint files you intentionally want to version.

## Troubleshooting: No Remote Configured

If `git remote -v` prints nothing, the repository has no configured remote yet.

Use:

```bash
git remote add origin <url>
git push -u origin main
```

If you do not know the correct remote URL, stop there and obtain the repository address first instead of guessing.

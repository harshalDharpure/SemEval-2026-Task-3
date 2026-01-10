# How to Push to GitHub

Your code has been committed locally. To push to GitHub, you need to authenticate.

## Option 1: Using Personal Access Token (Recommended)

1. **Create a Personal Access Token:**
   - Go to: https://github.com/settings/tokens
   - Click "Generate new token" → "Generate new token (classic)"
   - Give it a name (e.g., "SemEval-2026")
   - Select scope: `repo` (full control of private repositories)
   - Click "Generate token"
   - **Copy the token** (you won't see it again!)

2. **Push using the token:**
   ```bash
   cd /home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026/starter_kit/task2task3/pipeline-based\ method
   git push -u origin main
   ```
   When prompted:
   - Username: `harshalDharpure`
   - Password: Paste your personal access token (not your GitHub password)

## Option 2: Using GitHub CLI

If you have GitHub CLI installed:
```bash
gh auth login
git push -u origin main
```

## Option 3: Configure Git Credential Helper

To avoid entering credentials every time:

```bash
# Configure credential helper to store credentials for 1 hour
git config --global credential.helper 'cache --timeout=3600'

# Then push
git push -u origin main
# Enter username and token when prompted
```

## Option 4: Use SSH (If you have SSH keys set up)

```bash
# Change remote to SSH
git remote set-url origin git@github.com:harshalDharpure/SemEval-2026-Task-3.git

# Push
git push -u origin main
```

If SSH keys aren't set up, you can create them:
```bash
ssh-keygen -t ed25519 -C "your_email@example.com"
# Then add ~/.ssh/id_ed25519.pub to GitHub: https://github.com/settings/keys
```

## Current Status

✅ **Files committed locally** (17 files)
- Commit hash: `f89c039`
- Branch: `main`
- Remote: `https://github.com/harshalDharpure/SemEval-2026-Task-3.git`

❌ **Need authentication to push**

## Quick Push Command

Once you have a personal access token:

```bash
cd /home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026/starter_kit/task2task3/pipeline-based\ method
git push -u origin main
```

Then enter:
- Username: `harshalDharpure`
- Password: `<your-personal-access-token>`

## Verify Push

After pushing, verify at:
https://github.com/harshalDharpure/SemEval-2026-Task-3

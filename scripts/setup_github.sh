#!/bin/bash
# Run this from the minirag/ directory to initialize Git and push to GitHub.
# You need the GitHub CLI installed: https://cli.github.com/
# Or follow the manual steps below.

echo "=== MiniRAG GitHub Setup ==="
echo ""

# 1. Init git
git init
git add .
git commit -m "Initial commit: MiniRAG pipeline"

echo ""
echo "Git repo initialized. Now choose one of:"
echo ""
echo "--- Option A: GitHub CLI (easiest) ---"
echo "  gh auth login"
echo "  gh repo create minirag --public --source=. --remote=origin --push"
echo ""
echo "--- Option B: Manual ---"
echo "  1. Go to https://github.com/new"
echo "  2. Create a new repo called 'minirag' (leave it empty)"
echo "  3. Run:"
echo "     git remote add origin https://github.com/YOUR_USERNAME/minirag.git"
echo "     git branch -M main"
echo "     git push -u origin main"
echo ""
echo "Done!"
